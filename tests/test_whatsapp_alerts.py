"""Automated test suite for TRAFFIX AI Automatic WhatsApp Traffic Alerts.

Verifies:
1. Admin-only RBAC on all /admin/whatsapp/* endpoints (Police blocked with 403).
2. Authorized police WhatsApp recipient CRUD & strict E.164 international phone validation.
3. Enable/disable toggle, road-wise cooldown, and retry settings persistence.
4. Connection status check & Test WhatsApp Message logging (distinguishing SUBMITTED vs DELIVERED).
5. Traffic density trigger rules:
   - LOW and MEDIUM traffic generate ZERO WhatsApp alerts.
   - HIGH traffic generates exact HIGH message format sent to multiple active recipients.
   - Duplicate HIGH alerts within road-wise cooldown are suppressed.
   - Escalation from HIGH -> CRITICAL bypasses cooldown and sends CRITICAL priority format.
   - Uploaded-video HIGH traffic alerts also trigger WhatsApp alerts automatically.
6. Error resilience:
   - Failure for one recipient does not block delivery to other recipients.
   - Disconnected/unreachable Node.js service marks RETRYING -> FAILED with error details
     and never crashes Flask or blocks traffic alert creation.
7. Admin Dashboard and Police Dashboard render WhatsApp settings & masked alert history cleanly.
"""
from datetime import datetime
from unittest.mock import patch

import pytest
import requests

from config import TestConfig
from traffix import create_app
from traffix.extensions import db
from traffix.models import (ROLE_POLICE, Camera, LiveMonitoringSession, Road, TrafficAlert, User,
                            WhatsAppAlertLog, WhatsAppRecipient)
from traffix.services.alerts import (evaluate_live_density_and_alerts,
                                     record_uploaded_density_and_alert)
from traffix.services.whatsapp import (format_traffic_alert_message,
                                       refresh_delivery_confirmations,
                                       validate_international_phone, whatsapp_worker)


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.content = b"{}" if payload is not None else b""

    def json(self):
        return self._payload


class FakeWhatsAppService:
    """In-process simulator of the local Node.js whatsapp-web.js Express HTTP API."""

    def __init__(self, api_key):
        self.api_key = api_key
        self.status = "CONNECTED"
        self.unreachable = False
        self.fail_phones = set()
        self.sent_requests = []
        self.ack_states = {}
        self._counter = 0

    def get(self, url, headers=None, timeout=None):
        if self.unreachable:
            raise requests.ConnectionError("Connection refused (WhatsApp Node service offline)")
        if (headers or {}).get("X-API-Key") != self.api_key:
            return FakeResponse(401, {"ok": False, "error": "Unauthorized"})
        if url.endswith("/api/status"):
            return FakeResponse(200, {
                "ok": True,
                "status": self.status,
                "connected": self.status == "CONNECTED",
                "qr_pending": self.status == "INITIALIZING",
                "last_error": None if self.status == "CONNECTED" else "WhatsApp Web disconnected",
                "connected_since": "2026-11-28T10:00:00Z" if self.status == "CONNECTED" else None,
            })
        if "/api/message-status/" in url:
            msg_id = url.rsplit("/", 1)[-1]
            state = self.ack_states.get(msg_id, "SUBMITTED")
            return FakeResponse(200, {"ok": True, "message_id": msg_id, "delivery_state": state})
        return FakeResponse(404, {"ok": False, "error": "Not found"})

    def post(self, url, headers=None, json=None, timeout=None):
        if self.unreachable:
            raise requests.ConnectionError("Connection refused (WhatsApp Node service offline)")
        if (headers or {}).get("X-API-Key") != self.api_key:
            return FakeResponse(401, {"ok": False, "error": "Unauthorized"})
        if not url.endswith("/api/send"):
            return FakeResponse(404, {"ok": False, "error": "Not found"})
        if self.status != "CONNECTED":
            return FakeResponse(503, {"ok": False, "status": self.status, "error": "WhatsApp service is not connected."})
        payload = json or {}
        phone = payload.get("phone", "")
        message = payload.get("message", "")
        if phone in self.fail_phones:
            return FakeResponse(400, {"ok": False, "error": f"Phone number {phone} is not registered on WhatsApp."})
        self._counter += 1
        msg_id = f"wamid_test_{self._counter}"
        self.sent_requests.append({"phone": phone, "message": message, "message_id": msg_id})
        self.ack_states[msg_id] = "SUBMITTED"
        return FakeResponse(200, {
            "ok": True,
            "status": "SENT",
            "delivery_state": "SUBMITTED",
            "message_id": msg_id,
            "phone": phone,
        })


@pytest.fixture()
def app(tmp_path):
    class LocalTestConfig(TestConfig):
        STORAGE_DIR = str(tmp_path / "storage")
        UPLOAD_DIR = str(tmp_path / "storage" / "uploads")
        PROCESSED_DIR = str(tmp_path / "storage" / "processed")
        FRAMES_DIR = str(tmp_path / "storage" / "frames")
        REPORTS_DIR = str(tmp_path / "storage" / "reports")
        EXPORTS_DIR = str(tmp_path / "storage" / "exports")
        CAMERA_RAW_DIR = str(tmp_path / "storage" / "camera_recordings" / "raw")
        CAMERA_ANNOTATED_DIR = str(tmp_path / "storage" / "camera_recordings" / "annotated")
        WHATSAPP_API_KEY = "unit-test-whatsapp-key"
        WHATSAPP_SEND_DELAY_SECONDS = 0.0

    application = create_app(LocalTestConfig)
    with application.app_context():
        police = User(
            username="officer_wa",
            email="officer_wa@police.local",
            full_name="Inspector WA",
            role=ROLE_POLICE,
            badge_number="B-501",
            station="Traffic HQ",
        )
        police.set_password("Police@123")
        db.session.add(police)
        db.session.commit()
    yield application
    whatsapp_worker.flush(timeout=3.0)


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def fake_wa(app):
    svc = FakeWhatsAppService(app.config["WHATSAPP_API_KEY"])
    with patch("traffix.services.whatsapp.requests.get", side_effect=svc.get), \
         patch("traffix.services.whatsapp.requests.post", side_effect=svc.post):
        yield svc


def _login(client, username, password):
    return client.post("/login", data={"username": username, "password": password}, follow_redirects=True)


# ------------------------------------------------------------------ 1. Validation & Exact Templates
def test_phone_validation_and_exact_message_templates():
    assert validate_international_phone("+91 98765-43210") == "+919876543210"
    assert validate_international_phone("+1 (415) 555-0199") == "+14155550199"
    # Copy-pasted numbers from WhatsApp Web / Contacts often contain invisible Unicode direction chars
    assert validate_international_phone("\u202a+91\u00a098765\u201143210\u202c") == "+919876543210"
    assert validate_international_phone("\u200e+91.98765.43210\u200f") == "+919876543210"
    for bad in ("", "9876543210", "+012345678", "+91123", "abc", "+919876543210123456"):
        with pytest.raises(ValueError):
            validate_international_phone(bad)

    dt = datetime(2026, 11, 28, 18, 45, 12)
    high_msg = format_traffic_alert_message(
        severity="HIGH", road_name="MG Road", total_vehicles=48, car_count=26, bike_count=17, event_dt=dt
    )
    assert "🚦 TRAFFIX AI - HIGH TRAFFIC ALERT" in high_msg
    assert "Location: MG Road" in high_msg
    assert "Traffic Level: HIGH" in high_msg
    assert "Detected Vehicles: 48" in high_msg
    assert "Cars: 26" in high_msg
    assert "Bikes: 17" in high_msg
    assert "Date: 28 Nov 2026" in high_msg
    assert "Time: 18:45:12" in high_msg
    assert "High traffic congestion detected. Please monitor the location and take necessary action." in high_msg

    crit_msg = format_traffic_alert_message(
        severity="CRITICAL", road_name="Outer Ring Road", total_vehicles=95, car_count=51, bike_count=32, event_dt=dt
    )
    assert "🚨 TRAFFIX AI - CRITICAL TRAFFIC ALERT" in crit_msg
    assert "Location: Outer Ring Road" in crit_msg
    assert "Traffic Level: CRITICAL" in crit_msg
    assert "Detected Vehicles: 95" in crit_msg
    assert "Cars: 51" in crit_msg
    assert "Bikes: 32" in crit_msg
    assert "Critical traffic congestion detected. Immediate attention is recommended." in crit_msg
    assert "Automated notification from TRAFFIX AI Traffic Monitoring System." in crit_msg


# ------------------------------------------------------------------ 2. Admin RBAC, CRUD & Test Message
def test_admin_whatsapp_crud_settings_test_and_police_rbac(app, client, fake_wa):
    # Police user must be blocked from all /admin/whatsapp/* endpoints
    _login(client, "officer_wa", "Police@123")
    assert client.get("/admin/whatsapp/status").status_code == 403
    assert client.post("/admin/whatsapp/settings", data={"whatsapp_alerts_enabled": "0"}).status_code == 403
    assert client.post("/admin/whatsapp/recipients/add", data={"name": "X", "phone_number": "+919876543210"}).status_code == 403
    assert client.post("/admin/whatsapp/test-message", data={"custom_phone": "+919876543210"}).status_code == 403
    client.post("/logout", follow_redirects=True)

    # Admin login
    _login(client, "admin", "Admin@123")

    # Connection status check
    r_st = client.get("/admin/whatsapp/status")
    assert r_st.status_code == 200
    assert r_st.get_json()["status"] == "CONNECTED"

    # Reject invalid phone format — error must render inside #whatsappSettingsSection & preserve form inputs
    r_bad = client.post(
        "/admin/whatsapp/recipients/add",
        data={"name": "Bad Officer", "phone_number": "9876543210", "station": "West"},
        follow_redirects=True,
    )
    assert b"waFeedbackAlert" in r_bad.data
    assert b"valid international E.164 number" in r_bad.data
    assert b'value="Bad Officer"' in r_bad.data
    assert b'value="9876543210"' in r_bad.data

    # Add two valid police recipients (including invisible copy-paste Unicode formatting)
    r_add1 = client.post(
        "/admin/whatsapp/recipients/add",
        data={"name": "Control Room Alpha", "phone_number": "\u202a+91 98765 43210\u202c", "station": "Central HQ", "is_active": "1"},
        follow_redirects=True,
    )
    assert b"waFeedbackAlert" in r_add1.data
    assert b"Control Room Alpha" in r_add1.data
    assert b"+919*****3210" in r_add1.data

    # Duplicate phone rejection must render visible warning inside #whatsappSettingsSection
    r_dup = client.post(
        "/admin/whatsapp/recipients/add",
        data={"name": "Duplicate Entry", "phone_number": "+919876543210", "station": "HQ", "is_active": "1"},
        follow_redirects=True,
    )
    assert b"waFeedbackAlert" in r_dup.data
    assert b"already registered" in r_dup.data

    client.post(
        "/admin/whatsapp/recipients/add",
        data={"name": "Patrol Unit 2", "phone_number": "+919811122233", "station": "North Zone", "is_active": "1"},
        follow_redirects=True,
    )

    # Confirm newly registered recipients remain visible after a fresh page reload
    r_reload = client.get("/admin/dashboard")
    assert r_reload.status_code == 200
    assert b"Authorized Traffic Police WhatsApp Numbers (2)" in r_reload.data
    assert b"Control Room Alpha" in r_reload.data
    assert b"Patrol Unit 2" in r_reload.data

    with app.app_context():
        recs = WhatsAppRecipient.query.order_by(WhatsAppRecipient.id.asc()).all()
        assert len(recs) == 2
        assert recs[0].phone_number == "+919876543210"
        rec1_id = recs[0].id
        rec2_id = recs[1].id

    # Edit recipient
    client.post(
        f"/admin/whatsapp/recipients/{rec2_id}/edit",
        data={"name": "Patrol Unit Two", "phone_number": "+919811122244", "station": "North Division", "is_active": "1"},
        follow_redirects=True,
    )
    with app.app_context():
        rec2 = db.session.get(WhatsAppRecipient, rec2_id)
        assert rec2.name == "Patrol Unit Two"
        assert rec2.phone_number == "+919811122244"

    # Update settings
    client.post(
        "/admin/whatsapp/settings",
        data={"whatsapp_alerts_enabled": "1", "whatsapp_alert_cooldown_seconds": "120", "whatsapp_max_retries": "1"},
        follow_redirects=True,
    )

    # Send Test Message & verify SUBMITTED vs DELIVERED distinction
    r_test = client.post("/admin/whatsapp/test-message", data={"recipient_id": str(rec1_id)}, follow_redirects=True)
    assert r_test.status_code == 200
    assert len(fake_wa.sent_requests) == 1
    assert "WhatsApp Connection Test" in fake_wa.sent_requests[0]["message"]

    with app.app_context():
        log_row = WhatsAppAlertLog.query.order_by(WhatsAppAlertLog.id.desc()).first()
        assert log_row.severity == "TEST"
        assert log_row.status == "SENT"
        assert log_row.delivery_state == "SUBMITTED"  # Not falsely marked DELIVERED yet
        assert log_row.masked_phone == "+919*****3210"

        # Now simulate WhatsApp Web delivery ack upgrade
        fake_wa.ack_states[log_row.external_message_id] = "DELIVERED"
        refresh_delivery_confirmations(app, [log_row])
        assert db.session.get(WhatsAppAlertLog, log_row.id).delivery_state == "DELIVERED"

    # Delete recipient preserves historical logs
    client.post(f"/admin/whatsapp/recipients/{rec1_id}/delete", follow_redirects=True)
    with app.app_context():
        assert db.session.get(WhatsAppRecipient, rec1_id) is None
        assert WhatsAppAlertLog.query.count() == 1


# ------------------------------------------------------------------ 3. Density Trigger Rules, Cooldown & Escalation
def test_density_triggers_cooldown_escalation_and_multi_recipient_resilience(app, client, fake_wa):
    with app.app_context():
        road = Road(
            name="Ring Road Junction",
            location="Sector 9",
            low_threshold=10,
            high_threshold=26,
            critical_threshold=39,
        )
        db.session.add(road)
        db.session.flush()
        cam = Camera(
            camera_code="CAM-WA-01",
            name="Ring Road Cam",
            road_id=road.id,
            source_type="rtsp",
            source_url="rtsp://127.0.0.1/stream",
            location_name="Sector 9",
            latitude=18.5204,
            longitude=73.8567,
            alert_cooldown_seconds=180,
        )
        db.session.add(cam)
        db.session.flush()
        live_sess = LiveMonitoringSession(
            camera_id=cam.id,
            road_id=road.id,
            status="running",
            location_name="Sector 9",
            latitude=18.5204,
            longitude=73.8567,
        )
        db.session.add(live_sess)
        # Add 2 active recipients + 1 inactive recipient
        db.session.add_all([
            WhatsAppRecipient(name="Officer One", phone_number="+919800000001", station="HQ", is_active=True),
            WhatsAppRecipient(name="Officer Two", phone_number="+919800000002", station="Patrol", is_active=True),
            WhatsAppRecipient(name="Paused Officer", phone_number="+919800000003", station="Reserve", is_active=False),
        ])
        db.session.commit()

        # 3A. LOW traffic (flow=5) -> ZERO WhatsApp alerts
        evaluate_live_density_and_alerts(
            camera=cam, road=road, live_session_id=live_sess.id,
            flow_per_minute=5.0,
            counts={"car": 3, "motorcycle": 2, "bus": 0, "truck": 0},
            total_vehicles=5,
        )
        whatsapp_worker.flush(timeout=3.0)
        assert len(fake_wa.sent_requests) == 0
        assert WhatsAppAlertLog.query.count() == 0

        # 3B. MEDIUM traffic (flow=18) -> ZERO WhatsApp alerts
        evaluate_live_density_and_alerts(
            camera=cam, road=road, live_session_id=live_sess.id,
            flow_per_minute=18.0,
            counts={"car": 10, "motorcycle": 6, "bus": 1, "truck": 1},
            total_vehicles=18,
        )
        whatsapp_worker.flush(timeout=3.0)
        assert len(fake_wa.sent_requests) == 0
        assert WhatsAppAlertLog.query.count() == 0

        # 3C. HIGH traffic (flow=30 >= 26, < 39) -> Sends HIGH alert to BOTH active recipients (not paused)
        # Simulate Officer One failing on WhatsApp while Officer Two succeeds -> partial failure isolation!
        fake_wa.fail_phones.add("+919800000001")
        evaluate_live_density_and_alerts(
            camera=cam, road=road, live_session_id=live_sess.id,
            flow_per_minute=30.0,
            counts={"car": 16, "motorcycle": 11, "bus": 2, "truck": 1},
            total_vehicles=30,
        )
        whatsapp_worker.flush(timeout=5.0)

        high_logs = WhatsAppAlertLog.query.filter_by(severity="HIGH").order_by(WhatsAppAlertLog.id.asc()).all()
        assert len(high_logs) == 2  # Active officers only (paused skipped)
        by_phone = {lg.recipient_phone: lg for lg in high_logs}
        assert by_phone["+919800000001"].status == "FAILED"
        assert "not registered" in (by_phone["+919800000001"].error_details or "")
        assert by_phone["+919800000002"].status == "SENT"
        assert by_phone["+919800000002"].delivery_state == "SUBMITTED"
        assert len(fake_wa.sent_requests) == 1
        assert "🚦 TRAFFIX AI - HIGH TRAFFIC ALERT" in fake_wa.sent_requests[0]["message"]
        assert "Location: Ring Road Junction" in fake_wa.sent_requests[0]["message"]
        assert "Detected Vehicles: 30" in fake_wa.sent_requests[0]["message"]
        assert "Cars: 16" in fake_wa.sent_requests[0]["message"]
        assert "Bikes: 11" in fake_wa.sent_requests[0]["message"]

        # 3D. Repeated HIGH traffic within cooldown -> Suppressed (no duplicate WhatsApp alerts)
        fake_wa.fail_phones.clear()
        evaluate_live_density_and_alerts(
            camera=cam, road=road, live_session_id=live_sess.id,
            flow_per_minute=32.0,
            counts={"car": 18, "motorcycle": 12, "bus": 1, "truck": 1},
            total_vehicles=32,
        )
        whatsapp_worker.flush(timeout=3.0)
        assert WhatsAppAlertLog.query.filter_by(severity="HIGH").count() == 2

        # 3E. Escalation HIGH -> CRITICAL (flow=45 >= 39) -> Bypasses cooldown, sends CRITICAL alert to both!
        evaluate_live_density_and_alerts(
            camera=cam, road=road, live_session_id=live_sess.id,
            flow_per_minute=45.0,
            counts={"car": 25, "motorcycle": 15, "bus": 3, "truck": 2},
            total_vehicles=45,
        )
        whatsapp_worker.flush(timeout=5.0)
        crit_logs = WhatsAppAlertLog.query.filter_by(severity="CRITICAL").order_by(WhatsAppAlertLog.id.asc()).all()
        assert len(crit_logs) == 2
        assert all(lg.status == "SENT" for lg in crit_logs)
        assert len(fake_wa.sent_requests) == 3  # 1 prior HIGH + 2 CRITICAL
        assert "🚨 TRAFFIX AI - CRITICAL TRAFFIC ALERT" in fake_wa.sent_requests[-1]["message"]
        assert "Detected Vehicles: 45" in fake_wa.sent_requests[-1]["message"]
        assert "Cars: 25" in fake_wa.sent_requests[-1]["message"]
        assert "Bikes: 15" in fake_wa.sent_requests[-1]["message"]

    # 3F. Verify dashboards render WhatsApp logs with masked phone numbers (never raw secrets)
    _login(client, "admin", "Admin@123")
    r_admin = client.get("/admin/dashboard")
    assert r_admin.status_code == 200
    assert b"Automatic WhatsApp Traffic Alert Settings" in r_admin.data
    assert b"Ring Road Junction" in r_admin.data
    assert b"+919*****0002" in r_admin.data
    assert b"unit-test-whatsapp-key" not in r_admin.data
    client.post("/logout", follow_redirects=True)

    _login(client, "officer_wa", "Police@123")
    r_pol = client.get("/police/dashboard")
    assert r_pol.status_code == 200
    assert b"Automatic WhatsApp Traffic Alert History (Read-Only)" in r_pol.data
    assert b"Ring Road Junction" in r_pol.data
    assert b"+919*****0002" in r_pol.data
    assert b"unit-test-whatsapp-key" not in r_pol.data


# ------------------------------------------------------------------ 4. Disconnected Service Graceful Degradation
def test_disconnected_whatsapp_service_never_crashes_traffic_alerts(app, fake_wa):
    fake_wa.unreachable = True
    with app.app_context():
        road = Road(
            name="Airport Expressway",
            location="Terminal Gate",
            low_threshold=10,
            high_threshold=21,
        )
        db.session.add(road)
        db.session.add(WhatsAppRecipient(name="Expressway Police", phone_number="+919855555555", is_active=True))
        db.session.commit()

        from traffix.models import AnalysisSession
        sess = AnalysisSession(
            name="Expressway Upload Test",
            road_id=road.id,
            status="completed",
            total_vehicles=50,
            car_count=30,
            motorcycle_count=15,
            bus_count=3,
            truck_count=2,
            density_level="High",
            flow_per_minute=50.0,
            recording_date=datetime.now().date(),
        )
        db.session.add(sess)
        db.session.commit()

        # Uploaded-video High/Critical traffic alert must still succeed even when Node.js is offline!
        alert = record_uploaded_density_and_alert(sess, road)
        assert alert is not None
        assert alert.density_level == "High"

        whatsapp_worker.flush(timeout=5.0)
        logs = WhatsAppAlertLog.query.filter_by(alert_id=alert.id).all()
        assert len(logs) == 1
        assert logs[0].status == "FAILED"
        assert logs[0].delivery_state == "NOT_SUBMITTED"
        assert logs[0].attempt_count >= 1
        assert "unreachable" in (logs[0].error_details or "").lower()
