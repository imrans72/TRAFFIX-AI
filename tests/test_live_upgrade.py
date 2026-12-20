"""Comprehensive end-to-end tests for TRAFFIX AI Live Camera, GPS, Density, Recording & SocketIO Alert upgrade."""
import time
import numpy as np
import pytest

from config import TestConfig
from traffix import create_app
from traffix.extensions import db, socketio
from traffix.models import (ROLE_POLICE, AlertAcknowledgement, Camera, CameraRecording,
                            DensityHistory, LiveCrossingEvent, LiveMonitoringSession, Road,
                            TrafficAlert, User)
from traffix.services.detection import Detection
from traffix.services.live_cameras import CameraAlreadyRunningError, live_cameras


class SyntheticCameraCapture:
    """In-memory frame generator used strictly in automated tests to exercise CameraWorker."""

    def __init__(self, total_frames=28, width=640, height=360, fps=15.0):
        self.total_frames = total_frames
        self.width = width
        self.height = height
        self.fps = fps
        self.idx = 0
        self.opened = True

    def isOpened(self):
        return self.opened

    def get(self, prop_id):
        import cv2
        if prop_id == cv2.CAP_PROP_FPS:
            return self.fps
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return self.width
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.height
        return 0

    def read(self):
        if not self.opened or self.idx >= self.total_frames:
            return False, None
        self.idx += 1
        frame = np.full((self.height, self.width, 3), 35, dtype=np.uint8)
        time.sleep(0.015)
        return True, frame

    def release(self):
        self.opened = False


class HighDensityFakeDetector:
    """Deterministic test tracker moving 6 unique vehicles across y=216 (0.6*360) to trigger HIGH/CRITICAL density."""

    def __init__(self):
        self.step = 0

    def __call__(self, frame):
        self.step += 1
        dets = []
        # 6 distinct tracks crossing the virtual line once each at staggered steps
        specs = [
            (101, "car", 60, 0.94),
            (102, "car", 150, 0.91),
            (103, "motorcycle", 240, 0.88),
            (104, "bus", 330, 0.93),
            (105, "truck", 420, 0.90),
            (106, "car", 510, 0.92),
        ]
        for idx, (tid, cls_name, x, conf) in enumerate(specs):
            y = 140 + (self.step - idx) * 14
            if 0 <= y <= 310:
                dets.append(Detection(x, y, x + 55, y + 36, cls_name, conf, track_id=tid))
        return dets


@pytest.fixture()
def upgrade_app(tmp_path):
    class LocalTestConfig(TestConfig):
        STORAGE_DIR = str(tmp_path / "storage")
        UPLOAD_DIR = str(tmp_path / "storage" / "uploads")
        PROCESSED_DIR = str(tmp_path / "storage" / "processed")
        FRAMES_DIR = str(tmp_path / "storage" / "frames")
        REPORTS_DIR = str(tmp_path / "storage" / "reports")
        EXPORTS_DIR = str(tmp_path / "storage" / "exports")
        CAMERA_RAW_DIR = str(tmp_path / "storage" / "camera_recordings" / "raw")
        CAMERA_ANNOTATED_DIR = str(tmp_path / "storage" / "camera_recordings" / "annotated")

    application = create_app(LocalTestConfig)
    with application.app_context():
        police = User(username="officer_live", email="officer_live@police.local",
                      full_name="Inspector Live", role=ROLE_POLICE, badge_number="P-777",
                      station="Traffic HQ")
        police.set_password("Police@123")
        db.session.add(police)
        road = Road(name="Shivaji Chowk Corridor", location="Kolhapur Central",
                    category="Urban Arterial", direction="Bidirectional", lanes=4,
                    low_threshold=4.0, high_threshold=10.0, critical_threshold=20.0, status="active")
        db.session.add(road)
        db.session.commit()
    yield application
    live_cameras.stop_all()
    live_cameras.capture_factory = None
    live_cameras.detector_factory = None


def _login(client, username, password):
    return client.post("/login", data={"username": username, "password": password}, follow_redirects=True)


def test_camera_crud_gps_and_rbac(upgrade_app):
    client = upgrade_app.test_client()
    with upgrade_app.app_context():
        road_id = Road.query.first().id

    # Admin login & register RTSP camera with valid GPS
    _login(client, "admin", "Admin@123")
    resp = client.post("/cameras/new", data={
        "name": "Shivaji Chowk North CCTV",
        "road_id": road_id,
        "source_type": "rtsp",
        "source_url": "rtsp://admin:secret@192.168.1.50:554/stream1",
        "location_name": "Shivaji Chowk Pole #4",
        "latitude": "16.705000",
        "longitude": "74.243300",
        "gps_source": "manual",
        "is_active": "1",
    }, follow_redirects=True)
    assert resp.status_code == 200
    assert b"CAM-001" in resp.data
    assert b"16.705000, 74.243300" in resp.data
    # Password must be masked in UI
    assert b"secret@" not in resp.data

    # Register camera WITHOUT GPS -> must display "Location Not Available" (never invent GPS)
    resp2 = client.post("/cameras/new", data={
        "name": "Secondary Webcam",
        "road_id": road_id,
        "source_type": "webcam",
        "source_url": "0",
        "location_name": "Temporary Checkpoint",
        "latitude": "",
        "longitude": "",
        "is_active": "1",
    }, follow_redirects=True)
    assert resp2.status_code == 200
    assert b"Location Not Available" in resp2.data

    # Reject invalid RTSP URL
    bad_rtsp = client.post("/cameras/new", data={
        "name": "Broken RTSP",
        "road_id": road_id,
        "source_type": "rtsp",
        "source_url": "not-a-valid-url",
        "location_name": "Test",
    }, follow_redirects=True)
    assert b"must start with rtsp://" in bad_rtsp.data

    with upgrade_app.app_context():
        cam1 = Camera.query.filter_by(camera_code="CAM-001").first()
        cam2 = Camera.query.filter_by(camera_code="CAM-002").first()
        assert cam1.google_maps_url == "https://www.google.com/maps?q=16.705000,74.243300"
        assert cam2.has_gps is False
        assert cam2.google_maps_url is None
        cam1_id, cam2_id = cam1.id, cam2.id

    # Map API returns real saved GPS only
    map_json = client.get("/cameras/api/map").get_json()
    assert len(map_json["cameras"]) == 2
    by_code = {c["camera_code"]: c for c in map_json["cameras"]}
    assert by_code["CAM-001"]["has_gps"] is True
    assert by_code["CAM-002"]["has_gps"] is False

    # Delete unused camera CAM-002
    client.post(f"/cameras/{cam2_id}/delete", follow_redirects=True)
    with upgrade_app.app_context():
        assert db.session.get(Camera, cam2_id) is None

    # Police RBAC check: Police MUST get 403 on all Admin camera routes
    client.post("/logout", follow_redirects=True)
    _login(client, "officer_live", "Police@123")
    for path in ("/cameras/", "/cameras/new", f"/cameras/{cam1_id}/edit",
                 f"/cameras/{cam1_id}/monitor", f"/cameras/{cam1_id}/stream",
                 f"/cameras/{cam1_id}/status", "/cameras/map", "/cameras/api/map"):
        assert client.get(path).status_code == 403
    for path in (f"/cameras/{cam1_id}/start", f"/cameras/{cam1_id}/stop",
                 f"/cameras/{cam1_id}/record/start", f"/cameras/{cam1_id}/delete"):
        assert client.post(path).status_code == 403

    # Police CAN access read-only Police Map & Alerts API
    assert client.get("/police/map").status_code == 200
    assert client.get("/police/api/map").status_code == 200
    assert client.get("/police/api/alerts").status_code == 200


def test_live_camera_monitoring_recording_alert_and_police_workflow(upgrade_app):
    admin_client = upgrade_app.test_client()
    police_client = upgrade_app.test_client()
    _login(admin_client, "admin", "Admin@123")
    _login(police_client, "officer_live", "Police@123")

    # Connect authenticated Police SocketIO test client & verify unauthenticated socket is rejected
    unauth_sio = socketio.test_client(upgrade_app)
    assert not unauth_sio.is_connected()

    police_sio = socketio.test_client(upgrade_app, flask_test_client=police_client)
    assert police_sio.is_connected()

    with upgrade_app.app_context():
        road = Road.query.first()
        cam = Camera(
            camera_code="CAM-101",
            name="Main Corridor Live Cam",
            road_id=road.id,
            source_type="rtsp",
            source_url="rtsp://127.0.0.1:554/live",
            location_name="Shivaji Chowk East",
            latitude=16.705123,
            longitude=74.243456,
            gps_source="manual",
            line_orientation="horizontal",
            line_position=0.60,
            count_direction="both",
            density_window_seconds=60,
            alert_cooldown_seconds=180,
            is_active=True,
        )
        db.session.add(cam)
        db.session.commit()
        cam_id = cam.id

    live_cameras.capture_factory = lambda c: SyntheticCameraCapture(total_frames=32)
    live_cameras.detector_factory = lambda c: HighDensityFakeDetector()

    # Start live monitoring + start dual raw/annotated recording
    with upgrade_app.app_context():
        sess = live_cameras.start_camera(cam_id, user_id=1)
        # Duplicate worker must be prevented
        with pytest.raises(CameraAlreadyRunningError):
            live_cameras.start_camera(cam_id, user_id=1)
        live_cameras.start_recording(cam_id, user_id=1)
        sess_id = sess.id

    # Wait for worker to finish all 32 synthetic frames cleanly
    deadline = time.time() + 10.0
    while live_cameras.is_running(cam_id) and time.time() < deadline:
        time.sleep(0.1)
    assert not live_cameras.is_running(cam_id)

    with upgrade_app.app_context():
        sess = db.session.get(LiveMonitoringSession, sess_id)
        assert sess.ended_at is not None
        assert sess.total_vehicles == 6  # 6 unique vehicles crossed once each (no duplicates!)
        assert sess.car_count == 3
        assert sess.motorcycle_count == 1
        assert sess.bus_count == 1
        assert sess.truck_count == 1
        assert sess.unique_tracks == 6
        assert sess.frame_detections > sess.unique_tracks
        assert LiveCrossingEvent.query.filter_by(session_id=sess_id).count() == 6

        # Recording saved BOTH original raw and annotated videos separately
        rec = CameraRecording.query.filter_by(session_id=sess_id).first()
        assert rec is not None
        assert rec.status == "completed"
        assert rec.raw_file_size > 0
        assert rec.annotated_file_size > 0
        assert rec.latitude == pytest.approx(16.705123)
        rec_id = rec.id

        # Automatic density history & DEDUPLICATED high/critical police alert
        assert DensityHistory.query.filter_by(camera_id=cam_id, density_level="High").count() >= 1
        alerts = TrafficAlert.query.filter_by(camera_id=cam_id).all()
        assert len(alerts) == 1  # Strictly deduplicated for the same ongoing high-density event!
        al = alerts[0]
        assert al.density_level == "High"
        assert al.priority in ("high", "critical")
        assert al.latitude == pytest.approx(16.705123)
        assert al.longitude == pytest.approx(74.243456)
        assert al.google_maps_url == "https://www.google.com/maps?q=16.705123,74.243456"
        assert al.has_evidence is True
        alert_id = al.id

    # Verify real-time SocketIO alert was received by Police client WITHOUT refresh!
    received = police_sio.get_received()
    event_names = [e["name"] for e in received]
    assert "new_traffic_alert" in event_names

    # Admin can download both Annotated and Original Raw recordings
    r_ann = admin_client.get(f"/cameras/recordings/{rec_id}/video")
    assert r_ann.status_code == 200
    r_ann.close()
    r_raw = admin_client.get(f"/cameras/recordings/{rec_id}/video?type=raw")
    assert r_raw.status_code == 200
    r_raw.close()

    # Police views dashboard, alert detail, authorized annotated evidence, and updates status lifecycle
    pdash = police_client.get("/police/dashboard")
    assert pdash.status_code == 200
    assert b"Shivaji Chowk Corridor" in pdash.data
    assert b"Google Maps" in pdash.data

    adet = police_client.get(f"/police/alerts/{alert_id}")
    assert adet.status_code == 200
    assert b"16.705123, 74.243456" in adet.data

    ev = police_client.get(f"/police/alerts/{alert_id}/evidence")
    assert ev.status_code == 200
    ev.close()

    for next_st, note in [("acknowledged", "Patrol notified"), ("monitoring", "Unit on site"), ("resolved", "Flow cleared")]:
        upd = police_client.post(f"/police/alerts/{alert_id}/status",
                                 data={"status": next_st, "remarks": note}, follow_redirects=True)
        assert upd.status_code == 200

    with upgrade_app.app_context():
        al = db.session.get(TrafficAlert, alert_id)
        assert al.status == "resolved"
        assert al.resolved_at is not None
        assert AlertAcknowledgement.query.filter_by(alert_id=alert_id).count() == 3

    # Admin Dashboard renders cleanly with integrated Live Camera & Alert metrics
    adash = admin_client.get("/admin/dashboard")
    assert adash.status_code == 200
    assert b"Registered Cameras" in adash.data
    assert b"Active Traffic Alerts" in adash.data
    police_sio.disconnect()
