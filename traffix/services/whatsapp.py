"""TRAFFIX AI — Automatic WhatsApp Traffic Alert Service (Flask -> Local Node.js whatsapp-web.js).

* Integrates strictly with existing traffic density classification (LOW/MEDIUM ignored; HIGH/CRITICAL alerted).
* Formats dynamic alerts from actual TrafficAlert data (never hardcoded sample values).
* Enforces road-wise cooldown, severity-escalation re-alerting, and per-alert duplicate prevention.
* Runs HTTP dispatch in a non-blocking daemon background queue with sequential delays and controlled retries.
* Never blocks YOLOv8 / OpenCV video processing and never crashes Flask if WhatsApp is disconnected.
* Distinguishes submission (SENT / SUBMITTED) from actual WhatsApp delivery confirmation (DELIVERED / READ).
"""
import atexit
import logging
import queue
import re
import threading
import time
from datetime import datetime, timedelta

import requests

from ..extensions import db
from ..models import (TrafficAlert, WhatsAppAlertLog, WhatsAppRecipient, get_setting)

log = logging.getLogger("traffix.whatsapp")

_E164_RE = re.compile(r"^\+[1-9]\d{7,14}$")
_PHONE_STRIP_RE = re.compile(r"[\s\-().\u00a0\u200b-\u200f\u2010-\u2015\u202a-\u202e\u2066-\u2069\u2212\ufeff]+")
_SEVERITY_RANK = {"HIGH": 1, "CRITICAL": 2}


def validate_international_phone(raw_phone: str) -> str:
    """Validate and normalize an international E.164 phone number (e.g., +919876543210).

    Strips spaces, dashes, parentheses, dots, and invisible Unicode direction/copy-paste characters
    commonly included when copying numbers from WhatsApp Web or Contacts.
    """
    cleaned = _PHONE_STRIP_RE.sub("", str(raw_phone or "").strip())
    if not _E164_RE.match(cleaned):
        raise ValueError(
            "Invalid WhatsApp number format. Enter a valid international E.164 number starting with '+' "
            "and country code (8 to 15 digits, e.g., +919876543210)."
        )
    return cleaned


def is_whatsapp_enabled() -> bool:
    raw = str(get_setting("whatsapp_alerts_enabled", "1")).strip().lower()
    return raw in ("1", "true", "yes", "on")


def get_whatsapp_cooldown_seconds() -> int:
    try:
        return max(15, min(3600, int(float(get_setting("whatsapp_alert_cooldown_seconds", "180")))))
    except (TypeError, ValueError):
        return 180


def get_whatsapp_max_retries() -> int:
    try:
        return max(0, min(5, int(float(get_setting("whatsapp_max_retries", "2")))))
    except (TypeError, ValueError):
        return 2


def format_traffic_alert_message(
    *,
    severity: str,
    road_name: str,
    total_vehicles: int,
    car_count: int,
    bike_count: int,
    event_dt: datetime = None,
) -> str:
    """Format exact HIGH or CRITICAL WhatsApp traffic alert using real traffic analysis values."""
    dt = event_dt or datetime.now()
    date_str = dt.strftime("%d %b %Y")
    time_str = dt.strftime("%H:%M:%S")
    sev = (severity or "HIGH").strip().upper()

    if sev == "CRITICAL":
        return (
            "🚨 TRAFFIX AI - CRITICAL TRAFFIC ALERT\n\n"
            f"Location: {road_name}\n"
            "Traffic Level: CRITICAL\n"
            f"Detected Vehicles: {int(total_vehicles or 0)}\n"
            f"Cars: {int(car_count or 0)}\n"
            f"Bikes: {int(bike_count or 0)}\n"
            f"Date: {date_str}\n"
            f"Time: {time_str}\n\n"
            "Critical traffic congestion detected. Immediate attention is recommended.\n\n"
            "Automated notification from TRAFFIX AI Traffic Monitoring System."
        )

    return (
        "🚦 TRAFFIX AI - HIGH TRAFFIC ALERT\n\n"
        f"Location: {road_name}\n"
        "Traffic Level: HIGH\n"
        f"Detected Vehicles: {int(total_vehicles or 0)}\n"
        f"Cars: {int(car_count or 0)}\n"
        f"Bikes: {int(bike_count or 0)}\n"
        f"Date: {date_str}\n"
        f"Time: {time_str}\n\n"
        "High traffic congestion detected. Please monitor the location and take necessary action."
    )


def _service_headers(app):
    return {
        "Content-Type": "application/json",
        "X-API-Key": app.config.get("WHATSAPP_API_KEY", ""),
    }


def get_whatsapp_status(app, timeout=3.0) -> dict:
    """Query the local Node.js WhatsApp service connection state safely (never exposes session data)."""
    url = f"{app.config['WHATSAPP_SERVICE_URL']}/api/status"
    try:
        resp = requests.get(url, headers=_service_headers(app), timeout=timeout)
        if resp.status_code == 401:
            return {
                "service_reachable": True,
                "status": "DISCONNECTED",
                "connected": False,
                "qr_pending": False,
                "last_error": "API authentication mismatch between Flask and Node.js WhatsApp service.",
                "connected_since": None,
            }
        data = resp.json() if resp.content else {}
        status = str(data.get("status") or "DISCONNECTED").upper()
        if status not in ("CONNECTED", "DISCONNECTED", "INITIALIZING"):
            status = "DISCONNECTED"
        return {
            "service_reachable": True,
            "status": status,
            "connected": status == "CONNECTED",
            "qr_pending": bool(data.get("qr_pending")),
            "last_error": data.get("last_error"),
            "connected_since": data.get("connected_since"),
        }
    except requests.RequestException:
        return {
            "service_reachable": False,
            "status": "DISCONNECTED",
            "connected": False,
            "qr_pending": False,
            "last_error": (
                f"WhatsApp service unreachable at {app.config['WHATSAPP_SERVICE_URL']}. "
                "Start the Node.js service with 'cd whatsapp-service && npm start'."
            ),
            "connected_since": None,
        }


def refresh_delivery_confirmations(app, logs, timeout=1.5):
    """Best-effort poll of WhatsApp Web ack status to upgrade SUBMITTED -> DELIVERED/READ if confirmed."""
    candidates = [
        lg for lg in (logs or [])
        if lg.status == "SENT" and lg.external_message_id and lg.delivery_state == "SUBMITTED"
    ][:10]
    if not candidates:
        return
    base_url = app.config["WHATSAPP_SERVICE_URL"]
    headers = _service_headers(app)
    changed = False
    for lg in candidates:
        try:
            resp = requests.get(
                f"{base_url}/api/message-status/{lg.external_message_id}",
                headers=headers,
                timeout=timeout,
            )
            if resp.status_code != 200:
                continue
            data = resp.json()
            new_state = str(data.get("delivery_state") or "").upper()
            if new_state in ("DELIVERED", "READ") and new_state != lg.delivery_state:
                lg.delivery_state = new_state
                changed = True
        except requests.RequestException:
            break
    if changed:
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()


def _submit_http_message(app, phone: str, message: str, alert_id=None):
    """Send one JSON request to Node.js /api/send. Returns (ok, retryable, data_or_error)."""
    url = f"{app.config['WHATSAPP_SERVICE_URL']}/api/send"
    timeout = float(app.config.get("WHATSAPP_TIMEOUT_SECONDS", 12.0))
    try:
        resp = requests.post(
            url,
            json={"phone": phone, "message": message, "alert_id": alert_id},
            headers=_service_headers(app),
            timeout=timeout,
        )
    except requests.Timeout:
        return False, True, "Request to WhatsApp service timed out."
    except requests.ConnectionError:
        return False, True, f"WhatsApp service unreachable at {app.config['WHATSAPP_SERVICE_URL']}."
    except requests.RequestException as exc:
        return False, True, f"HTTP communication error: {exc}"

    try:
        data = resp.json() if resp.content else {}
    except ValueError:
        data = {}

    if resp.status_code == 200 and data.get("ok"):
        return True, False, data

    err_msg = data.get("error") or f"WhatsApp service returned HTTP {resp.status_code}."
    # 503 (WhatsApp disconnected/initializing) or 5xx may recover on retry; 400/401/422 are non-retryable.
    retryable = resp.status_code in (429, 500, 502, 503, 504)
    return False, retryable, err_msg


def send_test_whatsapp_message(app, phone_number: str, recipient_name: str = "Authorized Police Contact",
                               recipient_id=None):
    """Send an on-demand test WhatsApp message from Admin Dashboard and record it in history."""
    normalized = validate_international_phone(phone_number)
    now_dt = datetime.now()
    test_msg = (
        "TRAFFIX AI — WhatsApp Connection Test\n\n"
        f"Recipient: {recipient_name}\n"
        f"Date: {now_dt.strftime('%d %b %Y')}\n"
        f"Time: {now_dt.strftime('%H:%M:%S')}\n\n"
        "This is an authorized test message from TRAFFIX AI Traffic Monitoring System."
    )
    entry = WhatsAppAlertLog(
        alert_id=None,
        alert_code="TEST",
        road_id=None,
        road_name="System Connection Test",
        severity="TEST",
        vehicle_count=0,
        recipient_id=recipient_id,
        recipient_name=recipient_name,
        recipient_phone=normalized,
        message_text=test_msg,
        status="PENDING",
        delivery_state="NOT_SUBMITTED",
        attempt_count=1,
        created_at=now_dt,
    )
    db.session.add(entry)
    db.session.flush()

    ok, _, res = _submit_http_message(app, normalized, test_msg, alert_id="TEST")
    if ok:
        entry.status = "SENT"
        entry.delivery_state = str(res.get("delivery_state") or "SUBMITTED").upper()
        entry.external_message_id = res.get("message_id")
        entry.sent_at = datetime.now()
        entry.error_details = None
        db.session.commit()
        return True, entry, "Test message submitted to WhatsApp (awaiting handset delivery confirmation)."

    entry.status = "FAILED"
    entry.delivery_state = "NOT_SUBMITTED"
    entry.error_details = str(res)[:500]
    db.session.commit()
    return False, entry, str(res)


def trigger_whatsapp_traffic_alert(alert: TrafficAlert, escalated_to_critical: bool = False):
    """Evaluate existing TrafficAlert severity & road cooldown, then enqueue WhatsApp notifications asynchronously.

    * LOW / MEDIUM traffic NEVER triggers WhatsApp alerts.
    * HIGH triggers one automatic alert; escalation to CRITICAL triggers one priority alert.
    * Duplicate alerts within cooldown for the same road/severity are strictly suppressed.
    * Never blocks live YOLOv8 processing.
    """
    if alert is None:
        return []
    if not is_whatsapp_enabled():
        return []

    # Strictly honor existing traffic density classification (only HIGH / CRITICAL qualify)
    if (alert.density_level or "").strip().lower() != "high":
        return []

    raw_priority = (alert.priority or "high").strip().lower()
    if raw_priority not in ("high", "critical"):
        return []
    severity = "CRITICAL" if (escalated_to_critical or raw_priority == "critical") else "HIGH"

    # 1. Exact duplicate prevention for the same TrafficAlert + severity
    already_for_alert = WhatsAppAlertLog.query.filter(
        WhatsAppAlertLog.alert_id == alert.id,
        WhatsAppAlertLog.severity == severity,
    ).first()
    if already_for_alert is not None:
        return []

    # 2. Road-wise cooldown & severity-escalation check
    now_dt = datetime.now()
    cooldown = get_whatsapp_cooldown_seconds()
    cutoff = now_dt - timedelta(seconds=cooldown)
    recent_road_logs = WhatsAppAlertLog.query.filter(
        WhatsAppAlertLog.road_id == alert.road_id,
        WhatsAppAlertLog.severity.in_(["HIGH", "CRITICAL"]),
        WhatsAppAlertLog.status.in_(["PENDING", "RETRYING", "SENT"]),
        WhatsAppAlertLog.created_at >= cutoff,
    ).all()
    if recent_road_logs:
        highest_recent = max(_SEVERITY_RANK.get(r.severity, 0) for r in recent_road_logs)
        if _SEVERITY_RANK.get(severity, 0) <= highest_recent:
            return []

    # 3. Fetch all active authorized police WhatsApp recipients
    recipients = WhatsAppRecipient.query.filter_by(is_active=True).order_by(WhatsAppRecipient.id.asc()).all()
    if not recipients:
        return []

    msg_text = format_traffic_alert_message(
        severity=severity,
        road_name=alert.road_name,
        total_vehicles=alert.total_vehicles or 0,
        car_count=alert.car_count or 0,
        bike_count=alert.motorcycle_count or 0,
        event_dt=now_dt,
    )

    created_ids = []
    for rec in recipients:
        try:
            phone = validate_international_phone(rec.phone_number)
        except ValueError as exc:
            db.session.add(WhatsAppAlertLog(
                alert_id=alert.id,
                alert_code=alert.alert_code,
                road_id=alert.road_id,
                road_name=alert.road_name,
                severity=severity,
                vehicle_count=alert.total_vehicles or 0,
                recipient_id=rec.id,
                recipient_name=rec.name,
                recipient_phone=rec.phone_number,
                message_text=msg_text,
                status="FAILED",
                delivery_state="NOT_SUBMITTED",
                attempt_count=0,
                error_details=f"Invalid recipient phone format: {exc}",
                created_at=now_dt,
            ))
            continue

        entry = WhatsAppAlertLog(
            alert_id=alert.id,
            alert_code=alert.alert_code,
            road_id=alert.road_id,
            road_name=alert.road_name,
            severity=severity,
            vehicle_count=alert.total_vehicles or 0,
            recipient_id=rec.id,
            recipient_name=rec.name,
            recipient_phone=phone,
            message_text=msg_text,
            status="PENDING",
            delivery_state="NOT_SUBMITTED",
            attempt_count=0,
            created_at=now_dt,
        )
        db.session.add(entry)
        db.session.flush()
        created_ids.append(entry.id)

    db.session.commit()
    for log_id in created_ids:
        whatsapp_worker.submit(log_id)
    return created_ids


class WhatsAppWorker:
    """Non-blocking daemon queue that dispatches WhatsApp alerts sequentially with controlled retries."""

    def __init__(self):
        self.app = None
        self._queue = queue.Queue(maxsize=1000)
        self._thread = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

    def init_app(self, app):
        with self._lock:
            self.app = app
            self._stop_event.clear()
        app.extensions["traffix_whatsapp_worker"] = self

    def submit(self, log_id: int) -> bool:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                if self.app is not None:
                    self._stop_event.clear()
                    self._thread = threading.Thread(
                        target=self._run, name="traffix-whatsapp-queue", daemon=True
                    )
                    self._thread.start()
        try:
            self._queue.put_nowait(int(log_id))
            return True
        except queue.Full:
            log.warning("WhatsApp notification queue full; dropping log_id=%s", log_id)
            return False

    def flush(self, timeout=10.0) -> bool:
        deadline = time.time() + timeout
        while self._queue.unfinished_tasks > 0 and time.time() < deadline:
            time.sleep(0.02)
        return self._queue.unfinished_tasks == 0

    def stop(self, timeout=2.0):
        self.flush(timeout=min(timeout, 2.0))
        self._stop_event.set()
        with self._lock:
            t = self._thread
        if t is not None and t.is_alive() and threading.current_thread() is not t:
            t.join(timeout=timeout)

    def _process_one(self, app, log_id: int):
        with app.app_context():
            entry = db.session.get(WhatsAppAlertLog, log_id)
            if entry is None or entry.status == "SENT":
                return

            max_retries = get_whatsapp_max_retries()
            delay_sec = float(app.config.get("WHATSAPP_SEND_DELAY_SECONDS", 1.5))

            for attempt in range(1, max_retries + 2):
                if self._stop_event.is_set():
                    return
                entry.attempt_count = attempt
                ok, retryable, res = _submit_http_message(
                    app, entry.recipient_phone, entry.message_text, alert_id=entry.alert_code
                )
                if ok:
                    entry.status = "SENT"
                    entry.delivery_state = str(res.get("delivery_state") or "SUBMITTED").upper()
                    entry.external_message_id = res.get("message_id")
                    entry.sent_at = datetime.now()
                    entry.error_details = None
                    db.session.commit()
                    break

                entry.error_details = str(res)[:500]
                if retryable and attempt <= max_retries:
                    entry.status = "RETRYING"
                    db.session.commit()
                    backoff = min(5.0, max(0.05, delay_sec) * attempt)
                    self._stop_event.wait(backoff)
                    continue

                entry.status = "FAILED"
                entry.delivery_state = "NOT_SUBMITTED"
                db.session.commit()
                break

            # Controlled sequential spacing between recipients
            if delay_sec > 0 and not self._stop_event.is_set():
                self._stop_event.wait(delay_sec)

    def _run(self):
        while not self._stop_event.is_set():
            try:
                log_id = self._queue.get(timeout=0.15)
            except queue.Empty:
                continue
            try:
                app = self.app
                if app is not None:
                    self._process_one(app, log_id)
            except Exception:
                log.exception("Unexpected error processing WhatsApp alert log_id=%s", log_id)
                try:
                    if self.app is not None:
                        with self.app.app_context():
                            db.session.rollback()
                except Exception:
                    pass
            finally:
                self._queue.task_done()


whatsapp_worker = WhatsAppWorker()
atexit.register(whatsapp_worker.stop)
