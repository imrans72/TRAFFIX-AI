"""Local background processing architecture.

A single in-process worker thread consumes a queue of analysis sessions (CPU inference
is best run one video at a time). Live annotated JPEG frames + telemetry are kept in an
in-memory :class:`LiveRegistry` for the MJPEG stream and polling API, while durable
progress is written to SQLite. Duplicate jobs are blocked both in memory and by session
status in the database, so refreshing the browser never starts a second job.
"""
import json
import logging
import os
import queue
import shutil
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta

from ..extensions import db
from ..models import (AnalysisSession, Annotation, CrossingEvent, ExtractedFrame, ProcessingJob,
                      Road, TrackedVehicle, TrafficStatistic, get_setting)
from ..utils import classify_density, period_for_hour
from .detection import (AnalyzerConfig, VideoAnalyzer, YoloByteTracker, encode_preview_jpeg,
                        transcode_for_browser)

log = logging.getLogger("traffix.jobs")


class DuplicateJobError(Exception):
    pass


class LiveRegistry:
    def __init__(self):
        self._lock = threading.Lock()
        self._frames = {}
        self._telemetry = {}
        self._cancel = set()

    def publish(self, session_id, jpeg, telemetry):
        with self._lock:
            if jpeg is not None:
                seq = self._frames.get(session_id, (0, None))[0] + 1
                self._frames[session_id] = (seq, jpeg)
            self._telemetry[session_id] = telemetry

    def update_telemetry(self, session_id, **fields):
        with self._lock:
            t = dict(self._telemetry.get(session_id, {}))
            t.update(fields)
            self._telemetry[session_id] = t

    def frame(self, session_id):
        with self._lock:
            return self._frames.get(session_id, (0, None))

    def telemetry(self, session_id):
        with self._lock:
            t = self._telemetry.get(session_id)
            return dict(t) if t else None

    def clear(self, session_id, keep_last_frame=True):
        with self._lock:
            if not keep_last_frame:
                self._frames.pop(session_id, None)
            self._cancel.discard(session_id)

    def request_cancel(self, session_id):
        with self._lock:
            self._cancel.add(session_id)

    def is_cancelled(self, session_id):
        with self._lock:
            return session_id in self._cancel


live = LiveRegistry()


class JobManager:
    def __init__(self):
        self.app = None
        self.q = queue.Queue()
        self._active = set()
        self._lock = threading.Lock()
        self._thread = None
        self.detector_factory = None  # override in tests

    # ------------------------------------------------------------------ lifecycle
    def init_app(self, app, start_worker=True):
        self.app = app
        app.extensions["traffix_jobs"] = self
        if start_worker:
            with app.app_context():
                self._recover_interrupted()
            self.start()

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._worker_loop, name="traffix-worker", daemon=True)
        self._thread.start()

    def _recover_interrupted(self):
        """Sessions left 'processing' by a crashed/stopped server are marked failed; queued ones re-queued."""
        stale = AnalysisSession.query.filter(AnalysisSession.status == "processing").all()
        for s in stale:
            s.status = "failed"
            s.error_message = "Processing was interrupted because the server stopped. You can restart the analysis."
            for j in s.jobs.filter(ProcessingJob.status.in_(["running", "queued"])):
                j.status, j.finished_at, j.error_message = "failed", datetime.now(), "Interrupted"
        db.session.commit()
        for s in AnalysisSession.query.filter(AnalysisSession.status == "queued").all():
            with self._lock:
                self._active.add(s.id)
            self.q.put(s.id)

    # ------------------------------------------------------------------ public API
    def is_active(self, session_id):
        with self._lock:
            return session_id in self._active

    def enqueue(self, session_id, user_id=None):
        with self._lock:
            if session_id in self._active:
                raise DuplicateJobError("This analysis is already queued or processing.")
            session = db.session.get(AnalysisSession, session_id)
            if session is None:
                raise ValueError("Analysis session not found.")
            if session.status in ("queued", "processing"):
                raise DuplicateJobError("This analysis is already queued or processing.")
            if session.status == "completed":
                raise DuplicateJobError("This analysis has already completed. Use 'Re-run analysis' to reprocess.")
            self._active.add(session_id)
        try:
            session.status = "queued"
            session.progress = 0
            session.frames_processed = 0
            session.error_message = None
            job = ProcessingJob(session_id=session_id, status="queued", requested_by_id=user_id)
            db.session.add(job)
            db.session.commit()
        except Exception:
            with self._lock:
                self._active.discard(session_id)
            raise
        live.publish(session_id, None, {"status": "queued", "frames_processed": 0,
                                        "total_frames": session.total_frames, "progress": 0})
        self.q.put(session_id)
        return job

    def cancel(self, session_id):
        live.request_cancel(session_id)

    # ------------------------------------------------------------------ worker
    def _worker_loop(self):
        while True:
            session_id = self.q.get()
            try:
                with self.app.app_context():
                    self.run_session(session_id)
            except Exception:  # never let the worker die
                log.exception("Worker crashed on session %s", session_id)
            finally:
                with self._lock:
                    self._active.discard(session_id)
                live.clear(session_id)
                self.q.task_done()

    def run_session(self, session_id):
        """Process one session synchronously (called by the worker thread or tests)."""
        app = self.app
        session = db.session.get(AnalysisSession, session_id)
        if session is None:
            return
        job = session.jobs.filter(ProcessingJob.status == "queued").order_by(ProcessingJob.id.desc()).first()
        if job is None:
            job = ProcessingJob(session_id=session_id, status="queued")
            db.session.add(job)
        video = session.video
        road = session.road
        session.status = "processing"
        session.started_at = datetime.now()
        job.status, job.started_at, job.heartbeat_at = "running", datetime.now(), datetime.now()
        db.session.commit()

        cfg = app.config
        video_path = os.path.join(cfg["UPLOAD_DIR"], video.stored_filename) if video else None
        out_dir = os.path.join(cfg["PROCESSED_DIR"], f"session_{session_id}")
        frames_dir = os.path.join(cfg["FRAMES_DIR"], f"session_{session_id}")
        raw_out = os.path.join(out_dir, "annotated_raw.mp4")
        base_telemetry = {"road": road.name if road else "-", "recording": session.recording_label,
                          "session_name": session.name}
        last_db_write = [0.0]

        def on_frame(frame, frame_idx, total_frames, counts, total, proc_fps, unique_tracks,
                     frame_detections, video_ts, preview_max_width, density=None, flow_per_min=None):
            progress = round(min(99.0, frame_idx * 100.0 / total_frames), 2) if total_frames else 0
            telemetry = dict(base_telemetry, status="processing", frames_processed=frame_idx,
                             total_frames=total_frames, progress=progress, counts=counts, total=total,
                             processing_fps=round(proc_fps, 2), unique_tracks=unique_tracks,
                             frame_detections=frame_detections, video_time=round(video_ts, 2),
                             density=density, flow_per_minute=flow_per_min)
            live.publish(session_id, encode_preview_jpeg(frame, preview_max_width), telemetry)
            now_t = time.time()
            if now_t - last_db_write[0] > 1.0:
                last_db_write[0] = now_t
                s = db.session.get(AnalysisSession, session_id)
                s.frames_processed, s.progress, s.processing_fps = frame_idx, progress, round(proc_fps, 2)
                s.total_vehicles = total
                s.car_count, s.motorcycle_count = counts["car"], counts["motorcycle"]
                s.bus_count, s.truck_count = counts["bus"], counts["truck"]
                j = db.session.get(ProcessingJob, job.id)
                j.heartbeat_at = datetime.now()
                db.session.commit()

        try:
            if not video_path or not os.path.isfile(video_path):
                raise RuntimeError("The original uploaded video file is missing from storage.")
            # Clean previous outputs (re-run) but never touch the original upload.
            shutil.rmtree(out_dir, ignore_errors=True)
            os.makedirs(out_dir, exist_ok=True)
            self._purge_results(session)

            if self.detector_factory:
                detector = self.detector_factory(session)
            else:
                detector = YoloByteTracker(cfg["MODEL_PATH"], conf=session.confidence_threshold,
                                           iou=session.iou_threshold, device=cfg["INFERENCE_DEVICE"],
                                           imgsz=cfg["INFERENCE_IMGSZ"], tracker=cfg["TRACKER_CONFIG"])
            rec_start_dt = None
            if session.recording_date and session.recording_start_time:
                rec_start_dt = datetime.combine(session.recording_date, session.recording_start_time)
            analyzer = VideoAnalyzer(
                AnalyzerConfig(video_path=video_path, output_path=raw_out,
                               line_orientation=session.line_orientation or "horizontal",
                               line_position=session.line_position or 0.6,
                               count_direction=session.count_direction or "both",
                               frame_stride=session.frame_stride or 1,
                               annotation_interval=session.annotation_interval or 0,
                               annotation_dir=frames_dir if session.annotation_interval else None,
                               snapshot_dir=os.path.join(out_dir, "snapshots"),
                               preview_max_width=int(get_setting("preview_max_width", 960)),
                               road_name=road.name if road else None,
                               camera_label=f"UPLOAD #{session_id}",
                               recording_timestamp_str=session.recording_label,
                               recording_start_dt=rec_start_dt,
                               low_threshold=float(road.low_threshold) if road else 10.0,
                               high_threshold=float(road.high_threshold) if road else 30.0),
                detector=detector, on_frame=on_frame, should_cancel=lambda: live.is_cancelled(session_id))
            result = analyzer.run()

            if result.cancelled:
                session = db.session.get(AnalysisSession, session_id)
                session.status, session.error_message = "cancelled", "Processing cancelled by administrator."
                j = db.session.get(ProcessingJob, job.id)
                j.status, j.finished_at = "cancelled", datetime.now()
                db.session.commit()
                live.update_telemetry(session_id, status="cancelled")
                return

            live.update_telemetry(session_id, status="finalizing", progress=99.5)
            final_name, mime = "annotated.mp4", "video/mp4"
            final_path = os.path.join(out_dir, final_name)
            if transcode_for_browser(raw_out, final_path):
                os.remove(raw_out)
            else:
                final_name = "annotated_raw.mp4"  # mp4v: downloadable, may not play in every browser
            self._persist_results(session_id, result, road, f"session_{session_id}/{final_name}", mime,
                                  f"session_{session_id}/" + os.path.basename(result.thumbnail_path))
            j = db.session.get(ProcessingJob, job.id)
            j.status, j.finished_at = "completed", datetime.now()
            db.session.commit()
            s = db.session.get(AnalysisSession, session_id)
            from .alerts import record_uploaded_density_and_alert
            record_uploaded_density_and_alert(s, road)
            live.update_telemetry(session_id, status="completed", progress=100,
                                  frames_processed=result.frames_processed, total=result.total,
                                  counts=result.counts, density=s.density_level)
        except Exception as exc:  # report a useful error to the UI
            log.exception("Analysis %s failed", session_id)
            db.session.rollback()
            s = db.session.get(AnalysisSession, session_id)
            s.status = "failed"
            s.error_message = str(exc)[:1000]
            j = db.session.get(ProcessingJob, job.id)
            if j:
                j.status, j.finished_at, j.error_message = "failed", datetime.now(), str(exc)[:1000]
            db.session.commit()
            live.update_telemetry(session_id, status="failed", error=str(exc)[:300])

    # ------------------------------------------------------------------ persistence
    @staticmethod
    def _purge_results(session):
        CrossingEvent.query.filter_by(session_id=session.id).delete()
        TrackedVehicle.query.filter_by(session_id=session.id).delete()
        TrafficStatistic.query.filter_by(session_id=session.id).delete()
        frame_ids = [f.id for f in ExtractedFrame.query.filter_by(session_id=session.id,
                                                                    extraction_method="live_tracking")]
        if frame_ids:
            Annotation.query.filter(Annotation.frame_id.in_(frame_ids)).delete(synchronize_session=False)
            ExtractedFrame.query.filter(ExtractedFrame.id.in_(frame_ids)).delete(synchronize_session=False)
        session.review_status = "unreviewed"
        session.approved_by_id = None
        session.approved_at = None
        db.session.commit()

    @staticmethod
    def _persist_results(session_id, result, road, video_rel, mime, thumb_rel):
        s = db.session.get(AnalysisSession, session_id)
        start_dt = None
        if s.recording_date and s.recording_start_time:
            start_dt = datetime.combine(s.recording_date, s.recording_start_time)

        for c in result.crossings:
            db.session.add(CrossingEvent(
                session_id=s.id, road_id=s.road_id, track_id=c["track_id"], vehicle_class=c["vehicle_class"],
                confidence=c["confidence"], frame_number=c["frame_number"], video_timestamp=c["video_timestamp"],
                direction=c["direction"], bbox_json=json.dumps(c["bbox"]),
                event_time=start_dt + timedelta(seconds=c["video_timestamp"]) if start_dt else None))
        for tid, t in result.tracks.items():
            db.session.add(TrackedVehicle(session_id=s.id, track_id=tid, **t))

        # Hourly statistics from crossing timestamps (verified recording time) or one manual bucket.
        duration = result.duration_seconds or 0
        if start_dt:
            buckets = defaultdict(lambda: {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0})
            end_dt = start_dt + timedelta(seconds=duration)
            cursor = start_dt.replace(minute=0, second=0, microsecond=0)
            while cursor < end_dt:
                buckets[cursor]  # ensure observed hours with zero counts exist
                cursor += timedelta(hours=1)
            for c in result.crossings:
                ev = start_dt + timedelta(seconds=c["video_timestamp"])
                buckets[ev.replace(minute=0, second=0, microsecond=0)][c["vehicle_class"]] += 1
            for hour_dt, cnt in sorted(buckets.items()):
                observed = (min(end_dt, hour_dt + timedelta(hours=1)) - max(start_dt, hour_dt)).total_seconds()
                db.session.add(TrafficStatistic(
                    road_id=s.road_id, session_id=s.id, date=hour_dt.date(), hour=hour_dt.hour,
                    time_period=period_for_hour(hour_dt.hour), time_source="recording",
                    total_count=sum(cnt.values()), car_count=cnt["car"], motorcycle_count=cnt["motorcycle"],
                    bus_count=cnt["bus"], truck_count=cnt["truck"], observed_seconds=max(0, observed)))
        else:
            db.session.add(TrafficStatistic(
                road_id=s.road_id, session_id=s.id, date=s.recording_date, hour=None,
                time_period=s.time_period, time_source="manual", total_count=result.total,
                car_count=result.counts["car"], motorcycle_count=result.counts["motorcycle"],
                bus_count=result.counts["bus"], truck_count=result.counts["truck"], observed_seconds=duration))

        # AI annotation candidates (pending human review — never auto-verified)
        for af in result.annotation_frames:
            frame = ExtractedFrame(session_id=s.id, frame_number=af["frame_number"],
                                   video_timestamp=af["video_timestamp"],
                                   filename=f"session_{s.id}/{af['filename']}", width=af["width"],
                                   height=af["height"], extraction_method="live_tracking", review_status="pending")
            db.session.add(frame)
            db.session.flush()
            for d in af["detections"]:
                x1, y1, x2, y2 = d["bbox"]
                db.session.add(Annotation(frame_id=frame.id, vehicle_class=d["vehicle_class"], x1=x1, y1=y1,
                                          x2=x2, y2=y2, confidence=round(d["confidence"], 4),
                                          track_id=d["track_id"], source="ai", status="pending"))

        flow = (result.total / (duration / 60.0)) if duration > 0 else 0
        s.total_vehicles = result.total
        s.car_count, s.motorcycle_count = result.counts["car"], result.counts["motorcycle"]
        s.bus_count, s.truck_count = result.counts["bus"], result.counts["truck"]
        s.unique_tracks = len(result.tracks)
        s.frame_detections = result.frame_detections
        s.frames_processed = result.frames_processed
        s.flow_per_minute = round(flow, 2)
        s.density_level = classify_density(flow, road.low_threshold, road.high_threshold)
        s.processed_video, s.processed_video_mime = video_rel, mime
        s.thumbnail = thumb_rel
        s.status, s.progress, s.completed_at = "completed", 100, datetime.now()
        if s.video and not s.video.duration_seconds:
            s.video.duration_seconds = duration
        db.session.commit()


jobs = JobManager()
