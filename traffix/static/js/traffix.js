/* TRAFFIX AI — Global UI & Confirmation Helpers */
(function () {
  "use strict";

  // Sidebar collapse persistence
  const body = document.body;
  const toggleBtn = document.getElementById("txSidebarToggle");
  if (localStorage.getItem("tx_sidebar_collapsed") === "1" && window.innerWidth >= 992) {
    body.classList.add("sidebar-collapsed");
  }
  if (toggleBtn) {
    toggleBtn.addEventListener("click", function () {
      if (window.innerWidth < 992) {
        body.classList.toggle("sidebar-mobile-open");
      } else {
        body.classList.toggle("sidebar-collapsed");
        localStorage.setItem("tx_sidebar_collapsed", body.classList.contains("sidebar-collapsed") ? "1" : "0");
      }
    });
  }

  // Toast helper
  window.txToast = function (message, variant) {
    variant = variant || "primary";
    const container = document.getElementById("txToastContainer");
    if (!container) return;
    const el = document.createElement("div");
    el.className = "toast align-items-center text-bg-" + variant + " border-0 show mb-2";
    el.setAttribute("role", "alert");
    el.innerHTML =
      '<div class="d-flex">' +
      '<div class="toast-body fw-medium">' + message + "</div>" +
      '<button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>' +
      "</div>";
    container.appendChild(el);
    setTimeout(function () {
      el.remove();
    }, 4500);
  };

  // Confirmation modal for forms with data-confirm
  let pendingForm = null;
  const confirmModalEl = document.getElementById("txConfirmModal");
  const confirmModal = confirmModalEl && window.bootstrap ? new bootstrap.Modal(confirmModalEl) : null;
  const confirmBody = document.getElementById("txConfirmMessage");
  const confirmAccept = document.getElementById("txConfirmAccept");

  document.addEventListener("submit", function (e) {
    const form = e.target;
    if (!form || !form.dataset || !form.dataset.confirm || form.dataset.confirmed === "1") return;
    e.preventDefault();
    if (!confirmModal) {
      if (window.confirm(form.dataset.confirm)) {
        form.dataset.confirmed = "1";
        form.submit();
      }
      return;
    }
    pendingForm = form;
    if (confirmBody) confirmBody.textContent = form.dataset.confirm;
    confirmModal.show();
  });

  if (confirmAccept) {
    confirmAccept.addEventListener("click", function () {
      if (pendingForm) {
        pendingForm.dataset.confirmed = "1";
        confirmModal.hide();
        pendingForm.submit();
      }
    });
  }

  // Real-Time Socket.IO client for instant Police & Admin traffic alerts
  if (typeof window.io === "function" && window.TX_USER_ROLE) {
    try {
      const socket = window.io({ transports: ["websocket", "polling"] });
      window.txSocket = socket;
      socket.on("new_traffic_alert", function (alert) {
        const badge = document.getElementById("txNotifBadge");
        if (badge) {
          const cur = parseInt(badge.textContent || "0", 10) || 0;
          badge.textContent = cur + 1;
          badge.classList.remove("d-none");
        }
        const navBadge = document.getElementById("navPoliceAlertBadge");
        if (navBadge) {
          const cur = parseInt(navBadge.textContent || "0", 10) || 0;
          navBadge.textContent = cur + 1;
        }
        const prio = (alert.priority || "high").toUpperCase();
        const variant = prio === "CRITICAL" ? "danger" : "warning";
        window.txToast(
          "LIVE TRAFFIC ALERT [" + prio + "]: " + (alert.road_name || "Road") +
          " (" + (alert.density_level || "High") + " Density, " + (alert.total_vehicles || 0) + " vehicles)",
          variant
        );
        window.dispatchEvent(new CustomEvent("traffix:new_alert", { detail: alert }));
      });
      socket.on("alert_updated", function (alert) {
        window.dispatchEvent(new CustomEvent("traffix:alert_updated", { detail: alert }));
      });
      socket.on("camera_telemetry", function (tel) {
        window.dispatchEvent(new CustomEvent("traffix:camera_telemetry", { detail: tel }));
      });
    } catch (e) {
      // Fallback polling remains active on live pages
    }
  }
})();
