"""Live Camera Monitoring Engine (Webcam & RTSP IP CCTV).

* Runs one dedicated background thread per active camera (prevents duplicates).
* Uses actual OpenCV VideoCapture (webcam index or RTSP URL) and real YOLOv8 + ByteTrack.
* Never substitutes prerecorded videos or dummy frames.
* Supports simultaneous raw + annotated video recording sessions.
* Continuously calculates rolling-window traffic density and triggers deduplicated real-time Police alerts.
"""
import json
import logging
import os
import threading
import time
from collections import Counter, defaultdict, deque
from datetime import datetime

import cv2
from sqlalchemy.exc import IntegrityError

from ..extensions import db
from ..models import (Camera, CameraRecording, DensityHistory, LiveCrossingEvent,
                      LiveMonitoringSession, Road, TrafficAlert, get_setting)
from .alerts import emit_alert_event, emit_camera_telemetry, evaluate_live_density_and_alerts
from .detection import (LineCrossingCounter, YoloByteTracker, draw_counting_line, draw_detection,
                        draw_hud, encode_preview_jpeg, transcode_for_browser)

log = logging.getLogger("traffix.live_cameras")


class CameraAlreadyRunningError(Exception):
    pass


def _open_capture(source_type, source_url):
    """Open an actual webcam or IP CCTV RTSP stream via OpenCV."""
    if source_type == "webcam":
        idx = int(source_url)
        if os.name == "nt":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(idx)
    # RTSP / HTTP IP camera: use FFmpeg backend with bounded open/read timeouts
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
    cap = cv2.VideoCapture(source_url, cv2.CAP_FFMPEG)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    except Exception:
        pass
    return cap


class _RecordingState:
    def __init__(self, recording_id, raw_rel, ann_rel, raw_abs, ann_abs, width, height, fps, started_at):
        self.recording_id = recording_id
        self.raw_rel = raw_rel
        self.ann_rel = ann_rel
        self.raw_abs = raw_abs
        self.ann_abs = ann_abs
        self.width = width
        self.height = height
        self.fps = fps
        self.started_at = started_at
        self.frames = 0
        self.counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
        self.tracks = set()
        self.frame_detections = 0
        self.thumb_saved = False
        self.thumb_rel = os.path.splitext(ann_rel)[0] + "_thumb.jpg"
        self.thumb_abs = os.path.splitext(ann_abs)[0] + "_thumb.jpg"

        os.makedirs(os.path.dirname(raw_abs), exist_ok=True)
        os.makedirs(os.path.dirname(ann_abs), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.raw_writer = cv2.VideoWriter(raw_abs, fourcc, fps, (width, height))
        self.ann_writer = cv2.VideoWriter(ann_abs, fourcc, fps, (width, height))
        if not (self.raw_writer.isOpened() and self.ann_writer.isOpened()):
            self.release_writers()
            raise RuntimeError("OpenCV VideoWriter failed to initialize for live camera recording.")

    def write(self, raw_frame, ann_frame):
        if raw_frame.shape[1] != self.width or raw_frame.shape[0] != self.height:
            raw_frame = cv2.resize(raw_frame, (self.width, self.height))
            ann_frame = cv2.resize(ann_frame, (self.width, self.height))
        self.raw_writer.write(raw_frame)
        self.ann_writer.write(ann_frame)
        self.frames += 1
        if not self.thumb_saved:
            cv2.imwrite(self.thumb_abs, ann_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            self.thumb_saved = True

    def release_writers(self):
        for w in (getattr(self, "raw_writer", None), getattr(self, "ann_writer", None)):
            if w is not None:
                try:
                    w.release()
                except Exception:
                    pass
        self.raw_writer = None
        self.ann_writer = None


class CameraWorker:
    """Dedicated background worker thread for one live camera."""

    MAX_CONSECUTIVE_FAILS = 15
    MAX_RECONNECT_ATTEMPTS = 4

    def __init__(self, manager, app, camera_id, session_id):
        self.manager = manager
        self.app = app
        self.camera_id = camera_id
        self.session_id = session_id
        self._stop_event = threading.Event()
        self._rec_lock = threading.Lock()
        self._rec_state = None
        self._rec_request = None  # ("start", user_id) | ("stop", None)
        self._last_frame_shape = (720, 1280)
        self._last_fps = 15.0
        self._thread = threading.Thread(target=self._run, name=f"traffix-cam-{camera_id}", daemon=True)

    def start(self):
        self._thread.start()

    def stop(self, timeout=8.0):
        self._stop_event.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=timeout)

    def is_alive(self):
        return self._thread.is_alive()

    def request_start_recording(self, user_id=None):
        with self._rec_lock:
            if self._rec_state is not None:
                return self._rec_state.recording_id
            self._rec_request = ("start", user_id)
            return None

    def request_stop_recording(self):
        with self._rec_lock:
            if self._rec_state is None:
                self._rec_request = None
                return False
            self._rec_request = ("stop", None)
            return True

    @property
    def active_recording_id(self):
        with self._rec_lock:
            return self._rec_state.recording_id if self._rec_state else None

    def _begin_recording(self, cam, road, user_id):
        now_dt = datetime.now()
        h, w = self._last_frame_shape
        fps = max(5.0, min(30.0, float(self._last_fps or 15.0)))
        rec = CameraRecording(
            camera_id=cam.id,
            road_id=road.id,
            session_id=self.session_id,
            started_by_id=user_id,
            status="recording",
            started_at=now_dt,
            width=w,
            height=h,
            fps=round(fps, 2),
            location_name=cam.location_name,
            latitude=cam.latitude,
            longitude=cam.longitude,
        )
        db.session.add(rec)
        db.session.flush()
        raw_rel = f"cam_{cam.id}_rec_{rec.id}_raw.mp4"
        ann_rel = f"cam_{cam.id}_rec_{rec.id}_annotated.mp4"
        raw_abs = os.path.join(self.app.config["CAMERA_RAW_DIR"], raw_rel)
        ann_abs = os.path.join(self.app.config["CAMERA_ANNOTATED_DIR"], ann_rel)
        state = _RecordingState(rec.id, raw_rel, ann_rel, raw_abs, ann_abs, w, h, fps, now_dt)
        rec.raw_video_path = raw_rel
        rec.annotated_video_path = ann_rel
        sess = db.session.get(LiveMonitoringSession, self.session_id)
        if sess:
            sess.is_recording = True
        db.session.commit()
        with self._rec_lock:
            self._rec_state = state
        return state

    def _finish_recording(self, density_level, flow_per_min):
        with self._rec_lock:
            state = self._rec_state
            self._rec_state = None
        if state is None:
            return None
        state.release_writers()
        now_dt = datetime.now()
        duration = max(0.1, (now_dt - state.started_at).total_seconds())

        # Transcode annotated & raw videos to H.264 for native browser playback if ffmpeg is available
        final_ann_rel = state.ann_rel
        final_ann_abs = state.ann_abs
        h264_ann_rel = f"cam_{self.camera_id}_rec_{state.recording_id}_annotated_h264.mp4"
        h264_ann_abs = os.path.join(self.app.config["CAMERA_ANNOTATED_DIR"], h264_ann_rel)
        if os.path.isfile(state.ann_abs) and os.path.getsize(state.ann_abs) > 0:
            if transcode_for_browser(state.ann_abs, h264_ann_abs):
                try:
                    os.remove(state.ann_abs)
                except OSError:
                    pass
                final_ann_rel, final_ann_abs = h264_ann_rel, h264_ann_abs

        final_raw_rel = state.raw_rel
        final_raw_abs = state.raw_abs
        h264_raw_rel = f"cam_{self.camera_id}_rec_{state.recording_id}_raw_h264.mp4"
        h264_raw_abs = os.path.join(self.app.config["CAMERA_RAW_DIR"], h264_raw_rel)
        if os.path.isfile(state.raw_abs) and os.path.getsize(state.raw_abs) > 0:
            if transcode_for_browser(state.raw_abs, h264_raw_abs):
                try:
                    os.remove(state.raw_abs)
                except OSError:
                    pass
                final_raw_rel, final_raw_abs = h264_raw_rel, h264_raw_abs

        rec = db.session.get(CameraRecording, state.recording_id)
        if rec:
            rec.status = "completed"
            rec.ended_at = now_dt
            rec.duration_seconds = round(duration, 2)
            rec.frames_recorded = state.frames
            rec.raw_video_path = final_raw_rel
            rec.raw_file_size = os.path.getsize(final_raw_abs) if os.path.isfile(final_raw_abs) else 0
            rec.annotated_video_path = final_ann_rel
            rec.annotated_file_size = os.path.getsize(final_ann_abs) if os.path.isfile(final_ann_abs) else 0
            rec.thumbnail_path = state.thumb_rel if state.thumb_saved else None
            rec.total_vehicles = sum(state.counts.values())
            rec.car_count = state.counts["car"]
            rec.motorcycle_count = state.counts["motorcycle"]
            rec.bus_count = state.counts["bus"]
            rec.truck_count = state.counts["truck"]
            rec.unique_tracks = len(state.tracks)
            rec.frame_detections = state.frame_detections
            rec.flow_per_minute = round(flow_per_min, 2)
            rec.density_level = density_level

            # Attach completed annotated recording to any alerts triggered during this recording
            linked_alerts = TrafficAlert.query.filter(
                TrafficAlert.live_session_id == self.session_id,
                db.or_(TrafficAlert.recording_id == rec.id, TrafficAlert.evidence_video_path.is_(None)),
            ).all()
            for al in linked_alerts:
                al.recording_id = rec.id
                al.evidence_video_path = final_ann_rel
                al.evidence_video_type = "camera_recording"
                emit_alert_event("alert_updated", al.to_dict())

        sess = db.session.get(LiveMonitoringSession, self.session_id)
        if sess:
            sess.is_recording = False
        db.session.commit()
        return rec.id if rec else None

    def _run(self):
        cap = None
        density_level = "Low"
        flow_per_min = 0.0
        final_status = "stopped"
        final_error = None
        try:
            with self.app.app_context():
                cam = db.session.get(Camera, self.camera_id)
                if cam is None:
                    return
                road = db.session.get(Road, cam.road_id)
                cam.connection_status = "connecting"
                cam.last_error = None
                db.session.commit()

                # Prepare detector (real YOLOv8 + ByteTrack in production; injectable in automated tests)
                if self.manager.detector_factory:
                    detector = self.manager.detector_factory(cam)
                else:
                    cfg = self.app.config
                    detector = YoloByteTracker(
                        cfg["MODEL_PATH"],
                        conf=cam.confidence_threshold or 0.35,
                        iou=cam.iou_threshold or 0.45,
                        device=cfg["INFERENCE_DEVICE"],
                        imgsz=cfg["INFERENCE_IMGSZ"],
                        tracker=cfg["TRACKER_CONFIG"],
                    )

                def connect_stream():
                    if self.manager.capture_factory:
                        return self.manager.capture_factory(cam)
                    return _open_capture(cam.source_type, cam.source_url)

                cap = connect_stream()
                if cap is None or not cap.isOpened():
                    raise RuntimeError(
                        f"Unable to connect to camera source ({cam.masked_source}). "
                        "Verify the webcam is connected or the RTSP stream URL is reachable."
                    )

                cam.connection_status = "online"
                cam.last_connected_at = datetime.now()
                cam.last_error = None
                db.session.commit()

                counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
                class_votes = defaultdict(Counter)
                tracks_seen = set()
                frame_detections = 0
                frames_processed = 0
                crossing_timestamps = deque()  # monotonic timestamps for rolling-window density
                counter = None
                flash = 0
                t_start = time.time()
                last_db_sync = 0.0
                last_hist_sync = 0.0
                consecutive_fails = 0
                reconnects = 0
                window_sec = max(10, int(cam.density_window_seconds or 60))
                preview_max_w = int(get_setting("preview_max_width", 960))

                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        consecutive_fails += 1
                        if self.manager.capture_factory is not None:
                            # Test capture reached EOF cleanly
                            break
                        if consecutive_fails < self.MAX_CONSECUTIVE_FAILS:
                            time.sleep(0.1)
                            continue
                        # Attempt automatic reconnection
                        reconnects += 1
                        if reconnects > self.MAX_RECONNECT_ATTEMPTS:
                            final_status = "disconnected"
                            final_error = "Camera stream disconnected and reconnection attempts failed."
                            break
                        cam = db.session.get(Camera, self.camera_id)
                        cam.connection_status = "reconnecting"
                        cam.last_error = f"Stream lost; reconnect attempt {reconnects}/{self.MAX_RECONNECT_ATTEMPTS}"
                        db.session.commit()
                        self.manager.publish(self.camera_id, None, {
                            "camera_id": self.camera_id, "connection_status": "reconnecting",
                            "error": cam.last_error,
                        })
                        try:
                            cap.release()
                        except Exception:
                            pass
                        time.sleep(min(4.0, 1.0 * reconnects))
                        cap = connect_stream()
                        if cap is not None and cap.isOpened():
                            consecutive_fails = 0
                            cam.connection_status = "online"
                            cam.last_error = None
                            db.session.commit()
                        continue

                    consecutive_fails = 0
                    reconnects = 0
                    h, w = frame.shape[:2]
                    self._last_frame_shape = (h, w)
                    src_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
                    if 1.0 <= src_fps <= 60.0:
                        self._last_fps = src_fps

                    if counter is None:
                        line_px = (h if cam.line_orientation == "horizontal" else w) * float(cam.line_position or 0.6)
                        counter = LineCrossingCounter(
                            cam.line_orientation or "horizontal",
                            line_px,
                            cam.count_direction or "both",
                            frame_size=(w, h),
                        )

                    # Handle pending recording start/stop requests
                    req = None
                    with self._rec_lock:
                        if self._rec_request is not None:
                            req = self._rec_request
                            self._rec_request = None
                    if req is not None:
                        action, req_uid = req
                        if action == "start" and self._rec_state is None:
                            self._begin_recording(cam, road, req_uid)
                        elif action == "stop" and self._rec_state is not None:
                            self._finish_recording(density_level, flow_per_min)

                    raw_copy = frame.copy() if self._rec_state is not None else None
                    detections = detector(frame)
                    frame_detections += len(detections)
                    frames_processed += 1
                    now_mono = time.time()
                    now_dt = datetime.now()

                    new_crossings = []
                    for det in detections:
                        if det.track_id is None:
                            continue
                        tracks_seen.add(det.track_id)
                        class_votes[det.track_id][det.vehicle_class] += det.confidence
                        det.vehicle_class = class_votes[det.track_id].most_common(1)[0][0]
                        direction = counter.update(det.track_id, det.center)
                        if direction:
                            counts[det.vehicle_class] += 1
                            crossing_timestamps.append(now_mono)
                            flash = 6
                            new_crossings.append((det, direction))
                            with self._rec_lock:
                                if self._rec_state is not None:
                                    self._rec_state.counts[det.vehicle_class] += 1
                                    self._rec_state.tracks.add(det.track_id)
                        else:
                            with self._rec_lock:
                                if self._rec_state is not None:
                                    self._rec_state.tracks.add(det.track_id)

                    with self._rec_lock:
                        if self._rec_state is not None:
                            self._rec_state.frame_detections += len(detections)

                    # Persist unique line-crossing events immediately
                    if new_crossings:
                        for det, direction in new_crossings:
                            db.session.add(LiveCrossingEvent(
                                session_id=self.session_id,
                                camera_id=cam.id,
                                road_id=road.id,
                                track_id=det.track_id,
                                vehicle_class=det.vehicle_class,
                                confidence=round(det.confidence, 4),
                                frame_number=frames_processed,
                                direction=direction,
                                bbox_json=json.dumps(det.as_list()),
                                detected_at=now_dt,
                            ))
                        try:
                            db.session.commit()
                        except IntegrityError:
                            db.session.rollback()

                    # Rolling-window density estimation from actual unique crossings
                    while crossing_timestamps and (now_mono - crossing_timestamps[0]) > window_sec:
                        crossing_timestamps.popleft()
                    elapsed_s = max(1.0, now_mono - t_start)
                    effective_window = min(float(window_sec), max(elapsed_s, 10.0))
                    flow_per_min = (len(crossing_timestamps) / effective_window) * 60.0
                    # Refresh road thresholds periodically & evaluate density + alerts
                    total_counted = sum(counts.values())
                    should_eval = bool(new_crossings) or (now_mono - last_db_sync >= 1.5)
                    if should_eval:
                        road = db.session.get(Road, cam.road_id)
                        cam = db.session.get(Camera, self.camera_id)
                        record_hist = (now_mono - last_hist_sync) >= 30.0
                        if record_hist:
                            last_hist_sync = now_mono
                        density_level, priority, _ = evaluate_live_density_and_alerts(
                            camera=cam,
                            road=road,
                            live_session_id=self.session_id,
                            flow_per_minute=flow_per_min,
                            counts=counts,
                            total_vehicles=total_counted,
                            active_recording_id=self.active_recording_id,
                            record_history_snapshot=record_hist,
                        )
                    else:
                        from ..utils import classify_density, classify_priority
                        density_level = classify_density(flow_per_min, road.low_threshold, road.high_threshold) or "Low"
                        priority = classify_priority(flow_per_min, road.low_threshold, road.high_threshold,
                                                     road.critical_threshold)

                    # Draw overlays & enterprise HUD onto frame
                    scale = max(0.6, min(2.0, w / 1280.0))
                    thickness = max(2, int(round(2 * scale)))
                    draw_counting_line(frame, cam.line_orientation or "horizontal", counter.position,
                                       flash=flash > 0, thickness=thickness)
                    flash = max(0, flash - 1)
                    for det in detections:
                        draw_detection(frame, det, thickness=thickness, scale=0.5 * scale,
                                       counted=det.track_id in counter.counted)
                    draw_hud(
                        frame, counts, total_counted, frames_processed, 0, scale=scale,
                        road_name=road.name,
                        camera_label=cam.camera_code or f"CAM-{cam.id}",
                        timestamp_str=now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                        density_level=density_level,
                        flow_per_min=flow_per_min,
                    )

                    # Write both original & annotated recordings if active
                    if self._rec_state is not None and raw_copy is not None:
                        self._rec_state.write(raw_copy, frame)

                    proc_fps = frames_processed / elapsed_s
                    telemetry = {
                        "camera_id": cam.id,
                        "camera_code": cam.camera_code,
                        "camera_name": cam.name,
                        "road_id": road.id,
                        "road_name": road.name,
                        "location_name": cam.location_name,
                        "gps_display": cam.gps_display,
                        "google_maps_url": cam.google_maps_url,
                        "session_id": self.session_id,
                        "connection_status": "online",
                        "total": total_counted,
                        "counts": dict(counts),
                        "unique_tracks": len(tracks_seen),
                        "frame_detections": frame_detections,
                        "frames_processed": frames_processed,
                        "processing_fps": round(proc_fps, 2),
                        "flow_per_minute": round(flow_per_min, 2),
                        "density_level": density_level,
                        "priority": priority,
                        "is_recording": self._rec_state is not None,
                        "recording_id": self.active_recording_id,
                        "timestamp": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    self.manager.publish(cam.id, encode_preview_jpeg(frame, preview_max_w), telemetry)

                    if now_mono - last_db_sync >= 1.5:
                        last_db_sync = now_mono
                        sess = db.session.get(LiveMonitoringSession, self.session_id)
                        if sess:
                            sess.total_vehicles = total_counted
                            sess.car_count = counts["car"]
                            sess.motorcycle_count = counts["motorcycle"]
                            sess.bus_count = counts["bus"]
                            sess.truck_count = counts["truck"]
                            sess.unique_tracks = len(tracks_seen)
                            sess.frame_detections = frame_detections
                            sess.frames_processed = frames_processed
                            sess.processing_fps = round(proc_fps, 2)
                            sess.current_flow_per_min = round(flow_per_min, 2)
                            sess.peak_flow_per_min = max(sess.peak_flow_per_min or 0.0, round(flow_per_min, 2))
                            sess.current_density = density_level
                            rank = {"Low": 0, "Medium": 1, "High": 2}
                            if rank.get(density_level, 0) > rank.get(sess.peak_density or "Low", 0):
                                sess.peak_density = density_level
                        cam.last_frame_at = now_dt
                        db.session.commit()
                        emit_camera_telemetry(telemetry)

                # Final flush of session counts on normal exit
                sess = db.session.get(LiveMonitoringSession, self.session_id)
                if sess:
                    total_counted = sum(counts.values())
                    sess.total_vehicles = total_counted
                    sess.car_count = counts["car"]
                    sess.motorcycle_count = counts["motorcycle"]
                    sess.bus_count = counts["bus"]
                    sess.truck_count = counts["truck"]
                    sess.unique_tracks = len(tracks_seen)
                    sess.frame_detections = frame_detections
                    sess.frames_processed = frames_processed
                    sess.current_flow_per_min = round(flow_per_min, 2)
                    sess.current_density = density_level
                    db.session.commit()

        except Exception as exc:
            log.exception("Live camera worker failed for camera %s", self.camera_id)
            final_status = "error"
            final_error = str(exc)[:1000]
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            try:
                with self.app.app_context():
                    if self._rec_state is not None:
                        self._finish_recording(density_level, flow_per_min)
                    now_dt = datetime.now()
                    sess = db.session.get(LiveMonitoringSession, self.session_id)
                    if sess:
                        sess.status = final_status
                        sess.ended_at = now_dt
                        sess.is_recording = False
                        if final_error:
                            sess.error_message = final_error
                    cam = db.session.get(Camera, self.camera_id)
                    if cam:
                        cam.connection_status = "error" if final_status == "error" else "offline"
                        cam.last_error = final_error
                    # Close any open density episode on stop
                    for ep in DensityHistory.query.filter_by(camera_id=self.camera_id, is_active_episode=True).all():
                        ep.is_active_episode = False
                        ep.normalized_at = now_dt
                    for al in TrafficAlert.query.filter_by(camera_id=self.camera_id, is_ongoing_episode=True).all():
                        al.is_ongoing_episode = False
                        al.normalized_at = now_dt
                    db.session.commit()
                    emit_camera_telemetry({
                        "camera_id": self.camera_id,
                        "connection_status": "error" if final_status == "error" else "offline",
                        "error": final_error,
                        "is_recording": False,
                    })
            except Exception:
                log.exception("Cleanup error for camera %s", self.camera_id)
            self.manager._on_worker_exit(self.camera_id, self)


class LiveCameraManager:
    """Thread-safe coordinator for all active live camera workers and live MJPEG frames."""

    def __init__(self):
        self.app = None
        self._lock = threading.Lock()
        self._workers = {}
        self._frames = {}
        self._telemetry = {}
        self.capture_factory = None   # Overridden ONLY in automated tests
        self.detector_factory = None  # Overridden ONLY in automated tests

    def init_app(self, app):
        self.app = app
        app.extensions["traffix_live_cameras"] = self
        # Reset stale 'online'/'connecting' statuses left by an abrupt server stop
        with app.app_context():
            stale_cams = Camera.query.filter(Camera.connection_status.in_(["online", "connecting", "reconnecting"])).all()
            for c in stale_cams:
                c.connection_status = "offline"
            stale_sess = LiveMonitoringSession.query.filter_by(status="running").all()
            now_dt = datetime.now()
            for s in stale_sess:
                s.status = "stopped"
                s.ended_at = now_dt
                s.is_recording = False
            db.session.commit()

    def is_running(self, camera_id):
        with self._lock:
            w = self._workers.get(camera_id)
            return bool(w and w.is_alive())

    def start_camera(self, camera_id, user_id=None):
        with self._lock:
            existing = self._workers.get(camera_id)
            if existing and existing.is_alive():
                raise CameraAlreadyRunningError("Camera monitoring is already running.")

        cam = db.session.get(Camera, camera_id)
        if cam is None:
            raise ValueError("Camera not found.")
        if not cam.is_active:
            raise ValueError("Camera is deactivated. Activate it before starting live monitoring.")

        sess = LiveMonitoringSession(
            camera_id=cam.id,
            road_id=cam.road_id,
            started_by_id=user_id,
            status="running",
            started_at=datetime.now(),
            location_name=cam.location_name,
            latitude=cam.latitude,
            longitude=cam.longitude,
        )
        db.session.add(sess)
        cam.connection_status = "connecting"
        cam.last_error = None
        db.session.commit()

        worker = CameraWorker(self, self.app, cam.id, sess.id)
        with self._lock:
            self._workers[cam.id] = worker
            self._telemetry[cam.id] = {
                "camera_id": cam.id,
                "camera_code": cam.camera_code,
                "connection_status": "connecting",
                "session_id": sess.id,
                "total": 0,
                "counts": {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0},
                "density_level": "Low",
                "flow_per_minute": 0.0,
                "is_recording": False,
            }
        worker.start()
        return sess

    def stop_camera(self, camera_id, wait=True):
        with self._lock:
            worker = self._workers.get(camera_id)
        if worker:
            worker.stop(timeout=8.0 if wait else 0.1)
            return True
        # Ensure DB reflects offline if worker wasn't running
        cam = db.session.get(Camera, camera_id)
        if cam and cam.connection_status != "offline":
            cam.connection_status = "offline"
            db.session.commit()
        return False

    def stop_all(self):
        with self._lock:
            workers = list(self._workers.values())
        for w in workers:
            w.stop(timeout=5.0)

    def start_recording(self, camera_id, user_id=None):
        with self._lock:
            worker = self._workers.get(camera_id)
        if not worker or not worker.is_alive():
            raise RuntimeError("Start live monitoring on this camera before recording.")
        worker.request_start_recording(user_id=user_id)
        return True

    def stop_recording(self, camera_id):
        with self._lock:
            worker = self._workers.get(camera_id)
        if not worker or not worker.is_alive():
            return False
        return worker.request_stop_recording()

    def publish(self, camera_id, jpeg, telemetry):
        with self._lock:
            if jpeg is not None:
                seq = self._frames.get(camera_id, (0, None))[0] + 1
                self._frames[camera_id] = (seq, jpeg)
            if telemetry is not None:
                self._telemetry[camera_id] = telemetry

    def frame(self, camera_id):
        with self._lock:
            return self._frames.get(camera_id, (0, None))

    def telemetry(self, camera_id):
        with self._lock:
            t = self._telemetry.get(camera_id)
            return dict(t) if t else None

    def _on_worker_exit(self, camera_id, worker):
        with self._lock:
            if self._workers.get(camera_id) is worker:
                self._workers.pop(camera_id, None)


live_cameras = LiveCameraManager()
