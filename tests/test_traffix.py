"""Comprehensive test suite for TRAFFIX AI."""
import io
import os
import zipfile

import cv2
import numpy as np
import pytest

from config import BASE_DIR, TestConfig
from traffix import create_app
from traffix.extensions import db
from traffix.models import (ROLE_ADMIN, ROLE_POLICE, AnalysisSession, Annotation,
                            AnnotationReview, ExtractedFrame, GeneratedReport,
                            NoticeAcknowledgement, Road, TrafficNotice, User)
from traffix.services.detection import Detection, LineCrossingCounter, YoloByteTracker
from traffix.services.jobs import DuplicateJobError, jobs, live


def _make_test_video(path, frames=18, width=320, height=240, fps=15):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, (width, height))
    for i in range(frames):
        img = np.full((height, width, 3), 40, dtype=np.uint8)
        y = int(20 + i * 10)
        cv2.rectangle(img, (80, y), (130, y + 30), (0, 200, 0), -1)
        out.write(img)
    out.release()


class FakeTracker:
    """Deterministic tracker moving 2 vehicles across the horizontal line (y=144 on 240p)."""

    def __init__(self):
        self.step = 0

    def __call__(self, frame):
        self.step += 1
        y1 = 30 + self.step * 12  # crosses y=144 around step 10
        y2 = 200 - self.step * 10  # moves up across y=144
        return [
            Detection(60, y1, 110, y1 + 30, "car", 0.92, track_id=1),
            Detection(180, y2, 220, y2 + 25, "motorcycle", 0.87, track_id=2),
        ]

    def predict(self, frame):
        return [Detection(60, 80, 110, 110, "car", 0.91, track_id=1)]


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

    application = create_app(LocalTestConfig)
    jobs.detector_factory = lambda session: FakeTracker()
    with application.app_context():
        police = User(username="officer1", email="officer1@police.local",
                      full_name="Officer First", role=ROLE_POLICE, badge_number="B-101",
                      station="Central")
        police.set_password("Police@123")
        db.session.add(police)
        db.session.commit()
    yield application
    jobs.detector_factory = None


@pytest.fixture()
def client(app):
    return app.test_client()


def login(client, username, password):
    return client.post("/login", data={"username": username, "password": password}, follow_redirects=True)


# ------------------------------------------------------------------ 1. Auth & Role Restrictions
def test_admin_and_police_login_and_rbac(client):
    # Admin login
    r = login(client, "admin", "Admin@123")
    assert b"Administrator Traffic Command Center" in r.data
    client.post("/logout", follow_redirects=True)

    # Police login
    r = login(client, "officer1", "Police@123")
    assert b"Police Traffic Intelligence" in r.data

    # Police forbidden from admin routes
    for path in ("/admin/dashboard", "/roads/", "/analysis/upload", "/annotations/",
                 "/analytics/", "/reports/", "/notices/", "/admin/police-users", "/admin/settings"):
        resp = client.get(path)
        assert resp.status_code == 403

    # Police cannot POST to road creation or notice publication
    assert client.post("/roads/new", data={"name": "X"}).status_code == 403
    assert client.post("/notices/publish", data={"session_id": 1}).status_code == 403


# ------------------------------------------------------------------ 2. Road CRUD & Safeguards
def test_road_crud_and_safeguards(client, app):
    login(client, "admin", "Admin@123")
    r = client.post("/roads/new", data={
        "name": "Outer Ring Road",
        "location": "Sector 9",
        "category": "Highway",
        "direction": "Northbound",
        "lanes": 6,
        "low_threshold": 12,
        "high_threshold": 35,
        "status": "active",
        "description": "Primary logistics corridor",
    }, follow_redirects=True)
    assert r.status_code == 200
    assert b"Outer Ring Road" in r.data

    with app.app_context():
        road = Road.query.filter_by(name="Outer Ring Road").first()
        assert road is not None
        road_id = road.id

    # Edit road
    r = client.post(f"/roads/{road_id}/edit", data={
        "name": "Outer Ring Road Updated",
        "location": "Sector 9 East",
        "category": "Highway",
        "direction": "Bidirectional",
        "lanes": 6,
        "low_threshold": 15,
        "high_threshold": 40,
        "status": "active",
        "description": "Updated description",
    }, follow_redirects=True)
    assert b"Outer Ring Road Updated" in r.data

    # Delete road when no sessions exist -> deleted
    r = client.post(f"/roads/{road_id}/delete", follow_redirects=True)
    with app.app_context():
        assert db.session.get(Road, road_id) is None


# ------------------------------------------------------------------ 3. Unique Line-Crossing Logic
def test_unique_line_crossing_counter():
    counter = LineCrossingCounter("horizontal", 100.0, "both")
    # Track 7 starts above line (y=80), crosses below (y=115), then oscillates around line
    assert counter.update(7, (50, 80)) is None
    assert counter.update(7, (50, 115)) == "down"
    # Subsequent crossings by same track_id must NOT be counted again
    assert counter.update(7, (50, 85)) is None
    assert counter.update(7, (50, 120)) is None
    assert len(counter.counted) == 1


# ------------------------------------------------------------------ 4. End-to-End Workflow (Unit)
def test_end_to_end_workflow(client, app, tmp_path):
    login(client, "admin", "Admin@123")

    # 1. Add Road
    client.post("/roads/new", data={
        "name": "MG Road Corridor", "location": "Central CBD", "category": "Urban Arterial",
        "direction": "Bidirectional", "lanes": 4, "low_threshold": 5, "high_threshold": 20,
        "status": "active",
    }, follow_redirects=True)
    with app.app_context():
        road = Road.query.filter_by(name="MG Road Corridor").first()
        road_id = road.id

    # 2. Reject invalid upload
    bad = client.post("/analysis/upload", data={
        "road_id": road_id,
        "video": (io.BytesIO(b"not a real video file"), "fake.mp4"),
    })
    assert bad.status_code == 400

    # 3. Upload valid video
    vid_path = str(tmp_path / "test_clip.mp4")
    _make_test_video(vid_path, frames=18, width=320, height=240, fps=15)
    with open(vid_path, "rb") as fh:
        up = client.post("/analysis/upload", data={
            "road_id": road_id,
            "video": (fh, "traffic_clip.mp4"),
        })
    assert up.status_code == 200
    payload = up.get_json()
    session_id = payload["session_id"]
    assert payload["video"]["width"] == 320
    assert payload["video"]["height"] == 240
    assert payload["video"]["total_frames"] == 18

    # 4. Configure session & test duplicate job prevention
    with app.app_context():
        s = db.session.get(AnalysisSession, session_id)
        s.recording_date = s.created_at.date()
        s.time_period = "Morning"
        s.time_source = "manual"
        s.annotation_interval = 0.5
        db.session.commit()

        jobs.enqueue(session_id)
        with pytest.raises(DuplicateJobError):
            jobs.enqueue(session_id)

        # Execute processing job
        jobs.run_session(session_id)
        jobs._active.discard(session_id)

        s = db.session.get(AnalysisSession, session_id)
        assert s.status == "completed"
        assert s.total_vehicles == 2  # 1 car + 1 motorcycle crossed the line once each
        assert s.car_count == 1
        assert s.motorcycle_count == 1
        assert s.unique_tracks == 2
        assert s.frame_detections == 36  # 18 frames * 2 detections/frame > 2 unique vehicles
        assert live.frame(session_id)[1] is not None  # Annotated JPEG frame published

    # 5. Processed video playback & download
    vresp = client.get(f"/analysis/{session_id}/video")
    assert vresp.status_code == 200
    vresp.close()

    # 6. Frame extraction, annotation correction, review history & dataset export
    client.post("/annotations/extract", data={
        "session_id": session_id, "method": "timestamp", "timestamps": "0.2, 0.6",
    }, follow_redirects=True)
    with app.app_context():
        frame = ExtractedFrame.query.filter_by(session_id=session_id).first()
        assert frame is not None
        # AI annotations must start as 'pending', never auto-confirmed
        for a in frame.annotations:
            assert a.status == "pending"
        frame_id = frame.id

    save_resp = client.post(f"/annotations/frame/{frame_id}/save", json={
        "frame_status": "confirmed",
        "annotations": [
            {"id": None, "vehicle_class": "bus", "x1": 10, "y1": 15, "x2": 100, "y2": 90, "status": "confirmed"}
        ],
    })
    assert save_resp.status_code == 200
    assert save_resp.get_json()["frame_status"] == "confirmed"
    with app.app_context():
        assert AnnotationReview.query.filter_by(frame_id=frame_id).count() >= 1

    zresp = client.get(f"/annotations/export?session_id={session_id}")
    assert zresp.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(zresp.data))
    names = zf.namelist()
    assert "data.yaml" in names and "annotations_coco.json" in names
    assert any(n.startswith("labels/train/") for n in names)

    # 7. Analytics API check
    an = client.get(f"/analytics/api?road_id={road_id}").get_json()
    assert an["summary"]["total"] == 2

    # 8. All Five PDF Reports
    for rtype in (1, 2, 3, 4, 5):
        rep_resp = client.post("/reports/generate", data={
            "report_type": rtype, "road_id": road_id, "share_with_police": "1",
        }, follow_redirects=True)
        assert rep_resp.status_code == 200
    with app.app_context():
        reports = GeneratedReport.query.order_by(GeneratedReport.report_type).all()
        assert len(reports) == 5
        rep_id = reports[0].id
    dl = client.get(f"/reports/{rep_id}/download")
    assert dl.status_code == 200 and dl.data.startswith(b"%PDF")
    dl.close()

    # 9. Cannot publish unapproved session to police
    client.post("/notices/publish", data={"session_id": session_id, "title": "Unapproved"}, follow_redirects=True)
    with app.app_context():
        assert TrafficNotice.query.count() == 0

    # Approve session & publish notice
    client.post(f"/analysis/{session_id}/approve", data={"action": "approve", "notes": "Verified counts"})
    client.post("/notices/publish", data={
        "session_id": session_id, "title": "MG Road Alert", "priority": "high",
        "remarks": "Deploy traffic marshal", "include_evidence": "1",
    }, follow_redirects=True)
    with app.app_context():
        notice = TrafficNotice.query.first()
        assert notice is not None
        notice_id = notice.id

    # 10. Switch to Police user -> view notice, evidence, shared report & acknowledge
    client.post("/logout", follow_redirects=True)
    login(client, "officer1", "Police@123")

    pdash = client.get("/police/dashboard")
    assert pdash.status_code == 200
    assert b"MG Road Alert" in pdash.data

    ev = client.get(f"/police/notices/{notice_id}/evidence")
    assert ev.status_code == 200
    ev.close()

    ack = client.post(f"/police/notices/{notice_id}/acknowledge",
                      data={"remarks": "Unit dispatched and monitoring."}, follow_redirects=True)
    assert ack.status_code == 200
    with app.app_context():
        assert NoticeAcknowledgement.query.filter_by(notice_id=notice_id).count() == 1


# ------------------------------------------------------------------ 5. Real YOLOv8 + ByteTrack Acceptance Test
def test_real_yolov8_model_and_live_annotated_frames():
    model_path = os.path.join(BASE_DIR, "models", "yolov8n.pt")
    sample_video = os.path.join(BASE_DIR, "storage", "sample_real_traffic.mp4")
    if not (os.path.isfile(model_path) and os.path.isfile(sample_video)):
        pytest.skip("Real model weights or sample video not present")

    tracker = YoloByteTracker(model_path, conf=0.30, iou=0.45)
    cap = cv2.VideoCapture(sample_video)
    assert cap.isOpened()
    detections_found = 0
    tracked_ids = set()
    for _ in range(15):
        ok, frame = cap.read()
        if not ok:
            break
        dets = tracker(frame)
        detections_found += len(dets)
        for d in dets:
            if d.track_id is not None:
                tracked_ids.add(d.track_id)
    cap.release()
    assert detections_found > 0
    assert len(tracked_ids) > 0
