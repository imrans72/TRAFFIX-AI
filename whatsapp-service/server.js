"use strict";

/**
 * TRAFFIX AI — Local WhatsApp Notification Service (Node.js + whatsapp-web.js + Express)
 *
 * - Authenticates once via terminal QR code using LocalAuth (persistent session in .wwebjs_auth/).
 * - Never exposes session tokens, LocalAuth files, or QR secrets over HTTP.
 * - Secures all HTTP endpoints with timing-safe X-API-Key authentication.
 * - Uses a sequential send queue with controlled inter-message delay to avoid flooding WhatsApp.
 * - Tracks real WhatsApp message_ack events to distinguish submission from confirmed delivery.
 */

const crypto = require("crypto");
const fs = require("fs");
const path = require("path");
const express = require("express");
const qrcode = require("qrcode-terminal");
const { Client, LocalAuth } = require("whatsapp-web.js");

try {
  require("dotenv").config({ path: path.join(__dirname, ".env") });
} catch (_) {
  // dotenv optional if env vars are supplied directly
}

const HOST = process.env.WHATSAPP_SERVICE_HOST || "127.0.0.1";
const PORT = parseInt(process.env.WHATSAPP_SERVICE_PORT || "3001", 10);
const AUTH_DATA_PATH = path.resolve(__dirname, process.env.WHATSAPP_AUTH_DATA_PATH || ".wwebjs_auth");
const SEND_DELAY_MS = Math.max(500, parseInt(process.env.WHATSAPP_SEND_DELAY_MS || "1500", 10));
const MAX_RECONNECT_ATTEMPTS = 8;
const SECRET_FILE = path.resolve(__dirname, "..", "instance", "whatsapp_api.secret");

function loadApiKey() {
  const envKey = (process.env.WHATSAPP_API_KEY || "").trim();
  if (envKey) {
    return envKey;
  }
  const instDir = path.dirname(SECRET_FILE);
  fs.mkdirSync(instDir, { recursive: true });
  if (fs.existsSync(SECRET_FILE)) {
    const existing = fs.readFileSync(SECRET_FILE, "utf8").trim();
    if (existing) return existing;
  }
  const generated = crypto.randomBytes(32).toString("hex");
  fs.writeFileSync(SECRET_FILE, generated, { encoding: "utf8", mode: 0o600 });
  return generated;
}

const API_KEY = loadApiKey();

function detectBrowserExecutable() {
  const custom = (process.env.WHATSAPP_PUPPETEER_EXECUTABLE_PATH || "").trim();
  if (custom && fs.existsSync(custom)) return custom;
  if (process.platform === "win32") {
    const candidates = [
      "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
      "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
      "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
      "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
    ];
    for (const c of candidates) {
      if (fs.existsSync(c)) return c;
    }
  }
  return undefined;
}

// Connection state (never stores or returns session tokens)
const state = {
  status: "INITIALIZING", // CONNECTED | DISCONNECTED | INITIALIZING
  qrPending: false,
  lastError: null,
  connectedSince: null,
  disconnectedAt: null,
  reconnectAttempts: 0,
  startedAt: new Date().toISOString(),
};

// Bounded map of messageId -> { ack, deliveryState, updatedAt }
const messageAckStore = new Map();
const MAX_ACK_STORE = 1000;

function recordAck(messageId, ackCode) {
  if (!messageId) return;
  let deliveryState = "SUBMITTED";
  if (ackCode >= 3) deliveryState = "READ";
  else if (ackCode === 2) deliveryState = "DELIVERED";
  else if (ackCode === 1) deliveryState = "SUBMITTED";
  else if (ackCode < 0) deliveryState = "FAILED";

  messageAckStore.set(messageId, {
    ack: ackCode,
    deliveryState,
    updatedAt: new Date().toISOString(),
  });
  if (messageAckStore.size > MAX_ACK_STORE) {
    const oldestKey = messageAckStore.keys().next().value;
    messageAckStore.delete(oldestKey);
  }
}

let client = null;
let reconnectTimer = null;
let isReinitializing = false;

function buildClient() {
  const execPath = detectBrowserExecutable();
  const puppeteerOpts = {
    headless: true,
    args: [
      "--no-sandbox",
      "--disable-setuid-sandbox",
      "--disable-dev-shm-usage",
      "--disable-accelerated-2d-canvas",
      "--no-first-run",
      "--disable-gpu",
    ],
  };
  if (execPath) {
    puppeteerOpts.executablePath = execPath;
  }

  const c = new Client({
    authStrategy: new LocalAuth({
      clientId: "traffix-ai",
      dataPath: AUTH_DATA_PATH,
    }),
    puppeteer: puppeteerOpts,
  });

  c.on("qr", (qr) => {
    state.status = "DISCONNECTED";
    state.qrPending = true;
    state.lastError = "WhatsApp QR authentication required. Scan QR code in the Node.js terminal.";
    console.log("\n======================================================================");
    console.log("TRAFFIX AI — WHATSAPP AUTHENTICATION REQUIRED");
    console.log("Open WhatsApp on phone -> Linked Devices -> Link a Device -> Scan QR:");
    console.log("======================================================================");
    qrcode.generate(qr, { small: true });
  });

  c.on("loading_screen", (percent) => {
    if (state.status !== "CONNECTED") {
      state.status = "INITIALIZING";
    }
    if (Number(percent) === 0 || Number(percent) === 100) {
      console.log(`[WhatsApp] Loading WhatsApp Web: ${percent}%`);
    }
  });

  c.on("authenticated", () => {
    state.qrPending = false;
    state.lastError = null;
    console.log("[WhatsApp] Session authenticated and persisted via LocalAuth.");
  });

  c.on("auth_failure", (msg) => {
    state.status = "DISCONNECTED";
    state.qrPending = false;
    state.disconnectedAt = new Date().toISOString();
    state.lastError = `WhatsApp authentication failed: ${msg || "Re-scan QR code in terminal."}`;
    console.error(`[WhatsApp] ${state.lastError}`);
    scheduleReconnect("auth_failure");
  });

  c.on("ready", () => {
    state.status = "CONNECTED";
    state.qrPending = false;
    state.lastError = null;
    state.connectedSince = new Date().toISOString();
    state.reconnectAttempts = 0;
    console.log("[WhatsApp] Client CONNECTED and ready to send TRAFFIX AI traffic alerts.");
  });

  c.on("disconnected", (reason) => {
    state.status = "DISCONNECTED";
    state.disconnectedAt = new Date().toISOString();
    state.lastError = `WhatsApp disconnected (${reason || "unknown reason"}).`;
    console.warn(`[WhatsApp] ${state.lastError}`);
    scheduleReconnect(reason);
  });

  c.on("message_ack", (msg, ack) => {
    try {
      const id = msg && msg.id ? msg.id._serialized : null;
      if (id) recordAck(id, Number(ack));
    } catch (_) {
      // ignore malformed ack event
    }
  });

  return c;
}

async function initWhatsAppClient() {
  if (isReinitializing) return;
  isReinitializing = true;
  state.status = "INITIALIZING";
  try {
    if (client) {
      try {
        await client.destroy();
      } catch (_) {
        // ignore cleanup error
      }
    }
    client = buildClient();
    await client.initialize();
  } catch (err) {
    state.status = "DISCONNECTED";
    state.lastError = `WhatsApp initialization error: ${err && err.message ? err.message : String(err)}`;
    console.error(`[WhatsApp] ${state.lastError}`);
    scheduleReconnect("init_error");
  } finally {
    isReinitializing = false;
  }
}

function scheduleReconnect(reason) {
  if (reconnectTimer) return;
  if (state.reconnectAttempts >= MAX_RECONNECT_ATTEMPTS) {
    console.error("[WhatsApp] Max automatic reconnect attempts reached. Use /api/reconnect or restart service.");
    return;
  }
  state.reconnectAttempts += 1;
  const delayMs = Math.min(60000, 5000 * state.reconnectAttempts);
  console.log(
    `[WhatsApp] Scheduling reconnect attempt ${state.reconnectAttempts}/${MAX_RECONNECT_ATTEMPTS} in ${delayMs / 1000}s (reason: ${reason})`
  );
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    initWhatsAppClient();
  }, delayMs);
}

// Controlled sequential send queue to avoid burst flooding
let sendChain = Promise.resolve();
let lastSendTimestamp = 0;

function enqueueSend(taskFn) {
  const next = sendChain.then(async () => {
    const elapsed = Date.now() - lastSendTimestamp;
    if (lastSendTimestamp > 0 && elapsed < SEND_DELAY_MS) {
      await new Promise((r) => setTimeout(r, SEND_DELAY_MS - elapsed));
    }
    const result = await taskFn();
    lastSendTimestamp = Date.now();
    return result;
  });
  sendChain = next.catch(() => {});
  return next;
}

function validatePhoneE164(raw) {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim().replace(/[\s\-()]/g, "");
  if (!/^\+[1-9]\d{7,14}$/.test(trimmed)) return null;
  return trimmed.slice(1); // digits only for whatsapp-web.js
}

// Timing-safe API Key middleware
function requireApiKey(req, res, next) {
  const provided = req.get("X-API-Key") || "";
  const a = Buffer.from(provided, "utf8");
  const b = Buffer.from(API_KEY, "utf8");
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
    return res.status(401).json({ ok: false, error: "Unauthorized: invalid or missing API key." });
  }
  return next();
}

const app = express();
app.disable("x-powered-by");
app.use(express.json({ limit: "32kb" }));

app.get("/api/status", requireApiKey, (_req, res) => {
  res.json({
    ok: true,
    status: state.status,
    connected: state.status === "CONNECTED",
    qr_pending: state.qrPending,
    last_error: state.lastError,
    connected_since: state.connectedSince,
    disconnected_at: state.disconnectedAt,
    reconnect_attempts: state.reconnectAttempts,
    started_at: state.startedAt,
  });
});

app.post("/api/reconnect", requireApiKey, (_req, res) => {
  if (state.status === "CONNECTED") {
    return res.json({ ok: true, status: state.status, message: "WhatsApp is already connected." });
  }
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  state.reconnectAttempts = 0;
  initWhatsAppClient();
  return res.json({ ok: true, status: "INITIALIZING", message: "WhatsApp reconnection initiated." });
});

app.post("/api/send", requireApiKey, async (req, res) => {
  const { phone, message, alert_id } = req.body || {};
  const digits = validatePhoneE164(phone);
  if (!digits) {
    return res.status(400).json({
      ok: false,
      error: "Invalid phone number. Must use international E.164 format (e.g., +919876543210).",
    });
  }
  if (typeof message !== "string" || !message.trim() || message.length > 2500) {
    return res.status(400).json({
      ok: false,
      error: "Message must be a non-empty string under 2500 characters.",
    });
  }
  if (state.status !== "CONNECTED" || !client) {
    return res.status(503).json({
      ok: false,
      status: state.status,
      error: state.lastError || `WhatsApp client is currently ${state.status}.`,
    });
  }

  try {
    const result = await enqueueSend(async () => {
      if (state.status !== "CONNECTED" || !client) {
        const e = new Error(state.lastError || `WhatsApp client is ${state.status}.`);
        e.httpStatus = 503;
        throw e;
      }
      const numberId = await client.getNumberId(digits);
      if (!numberId || !numberId._serialized) {
        const e = new Error("Recipient phone number is not registered on WhatsApp.");
        e.httpStatus = 422;
        throw e;
      }
      const sentMsg = await client.sendMessage(numberId._serialized, message.trim());
      const msgId = sentMsg && sentMsg.id ? sentMsg.id._serialized : null;
      if (msgId) recordAck(msgId, 1);
      return {
        messageId: msgId,
        submittedAt: new Date().toISOString(),
      };
    });

    return res.json({
      ok: true,
      status: "SENT",
      delivery_state: "SUBMITTED",
      delivery_confirmed: false,
      message_id: result.messageId,
      alert_id: alert_id || null,
      submitted_at: result.submittedAt,
    });
  } catch (err) {
    const code = err && err.httpStatus ? err.httpStatus : 500;
    const msg = err && err.message ? err.message : "Failed to submit WhatsApp message.";
    console.error(`[WhatsApp] Send failed (alert=${alert_id || "manual"}): ${msg}`);
    return res.status(code).json({ ok: false, status: "FAILED", error: msg });
  }
});

app.get("/api/message-status/:messageId", requireApiKey, (req, res) => {
  const id = req.params.messageId;
  const entry = messageAckStore.get(id);
  if (!entry) {
    return res.json({ ok: true, message_id: id, delivery_state: "UNKNOWN", delivery_confirmed: false });
  }
  return res.json({
    ok: true,
    message_id: id,
    ack: entry.ack,
    delivery_state: entry.deliveryState,
    delivery_confirmed: entry.ack >= 2,
    updated_at: entry.updatedAt,
  });
});

app.use((err, _req, res, _next) => {
  console.error("[WhatsApp] HTTP error:", err && err.message ? err.message : err);
  res.status(400).json({ ok: false, error: "Invalid JSON request body." });
});

const server = app.listen(PORT, HOST, () => {
  console.log(`[WhatsApp] TRAFFIX AI WhatsApp Service listening on http://${HOST}:${PORT}`);
  console.log(`[WhatsApp] LocalAuth session directory: ${AUTH_DATA_PATH}`);
  if (process.env.WHATSAPP_SKIP_INIT !== "1") {
    initWhatsAppClient();
  }
});

async function shutdown(signal) {
  console.log(`[WhatsApp] Received ${signal}. Shutting down gracefully...`);
  if (reconnectTimer) clearTimeout(reconnectTimer);
  server.close();
  if (client) {
    try {
      await client.destroy();
    } catch (_) {
      // ignore
    }
  }
  process.exit(0);
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));
