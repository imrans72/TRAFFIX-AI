import os
import shutil
import time
from datetime import datetime

import cv2
from flask import (Blueprint, Response, current_app, flash, jsonify, redirect, render_template, request,
                   send_file, url_for)
from flask_login import current_user

from ..extensions import db
from ..models import (AnalysisSession, CrossingEvent, ExtractedFrame, Road, TrackedVehicle, TrafficNotice,
                      VideoUpload, get_setting)
from ..services.jobs import DuplicateJobError, jobs, live
from ..utils import (PERIOD_NAMES, TIME_PERIODS, admin_required, allowed_extension, audit, clamp, parse_date,
                     parse_time, period_for_hour, probe_video, safe_join_storage, sniff_video_signature,
                     unique_stored_name)

bp = Blueprint("analysis", __name__, url_prefix="/analysis")


def _session_or_404(session_id):
    return db.get_or_404(AnalysisSession, session_id)


# ------------------------------------------------------------------ list
@bp.route("/")
@admin_required
def index():
    q = AnalysisSession.query
    if request.args.get("status"):
        q = q.filter(AnalysisSession.status == request.args["status"])
    if request.args.get("road_id", type=int):
        q = q.filter(AnalysisSession.road_id == request.args.get("road_id", type=int))
    if request.args.get("q"):
        q = q.filter(AnalysisSession.name.ilike(f"%{request.args['q'].strip()}%"))
    if request.args.get("source") == "legacy":
        q = q.filter(AnalysisSession.source == "legacy_import")
    elif request.args.get("source") != "all":
        q = q.filter(AnalysisSession.source == "traffix")
    page = q.order_by(AnalysisSession.id.desc()).paginate(page=request.args.get("page", 1, type=int), per_page=15)
    return render_template("analysis/index.html", page=page, roads=Road.query.order_by(Road.name).all())


# ------------------------------------------------------------------ upload wizard
@bp.route("/upload", methods=["GET"])
@admin_required
def upload():
    roads = Road.query.filter_by(status="active").order_by(Road.name).all()
    defaults = {"conf": float(get_setting("default_confidence")), "iou": float(get_setting("default_iou")),
                "line": float(get_setting("default_line_position")),
                "ann": float(get_setting("default_annotation_interval"))}
    return render_template("analysis/upload.html", roads=roads, periods=TIME_PERIODS, defaults=defaults,
                           preselect=request.args.get("road_id", type=int),
                           max_mb=current_app.config["MAX_UPLOAD_MB"])


@bp.route("/upload", methods=["POST"])
@admin_required
def upload_post():
    cfg = current_app.config
    road = db.session.get(Road, request.form.get("road_id", type=int) or 0)
    if not road or road.status != "active":
        return jsonify(error="Select an active road before uploading."), 400
    file = request.files.get("video")
    if not file or not file.filename:
        return jsonify(error="No video file received."), 400
    if not allowed_extension(file.filename, cfg["ALLOWED_VIDEO_EXTENSIONS"]):
        return jsonify(error="Unsupported format. Allowed: MP4, AVI, MOV, MKV."), 400
    stored = unique_stored_name(file.filename)
    path = os.path.join(cfg["UPLOAD_DIR"], stored)
    file.save(path)
    try:
        if not sniff_video_signature(path):
            raise ValueError("File content does not match a supported video container.")
        meta = probe_video(path)
    except ValueError as exc:
        os.remove(path)
        audit("upload_rejected", "video", None, f"{file.filename}: {exc}")
        return jsonify(error=str(exc)), 400
    video = VideoUpload(road_id=road.id, original_filename=file.filename[:255], stored_filename=stored,
                        file_size=os.path.getsize(path), duration_seconds=meta["duration_seconds"],
                        width=meta["width"], height=meta["height"], fps=meta["fps"],
                        total_frames=meta["total_frames"], uploaded_by_id=current_user.id)
    db.session.add(video)
    db.session.flush()
    session = AnalysisSession(road_id=road.id, video_id=video.id, status="ready",
                              name=f"{road.name} — {datetime.now():%d %b %Y %H:%M}",
                              total_frames=meta["total_frames"], created_by_id=current_user.id,
                              confidence_threshold=float(get_setting("default_confidence")),
                              iou_threshold=float(get_setting("default_iou")),
                              line_position=float(get_setting("default_line_position")))
    db.session.add(session)
    db.session.commit()
    # preview frame (unannotated, used only for configuring the counting line)
    prev_dir = os.path.join(cfg["PROCESSED_DIR"], f"session_{session.id}")
    os.makedirs(prev_dir, exist_ok=True)
    cv2.imwrite(os.path.join(prev_dir, "config_preview.jpg"), meta["first_frame"])
    audit("video_uploaded", "session", session.id, f"{file.filename} ({video.file_size} bytes) road={road.name}")
    return jsonify(session_id=session.id, video={
        "filename": video.original_filename, "size": video.file_size, "duration": video.duration_seconds,
        "width": video.width, "height": video.height, "fps": video.fps, "total_frames": video.total_frames},
        preview_url=url_for("analysis.config_preview", session_id=session.id),
        default_name=session.name)


@bp.route("/<int:session_id>/config-preview.jpg")
@admin_required
def config_preview(session_id):
    _session_or_404(session_id)
    folder = os.path.join(current_app.config["PROCESSED_DIR"], f"session_{session_id}")
    return send_file(safe_join_storage(folder, "config_preview.jpg"), mimetype="image/jpeg", max_age=0)


@bp.route("/<int:session_id>/configure", methods=["GET"])
@admin_required
def configure(session_id):
    s = _session_or_404(session_id)
    if s.status not in ("ready", "failed", "cancelled"):
        return redirect(url_for("analysis.monitor", session_id=s.id))
    return render_template("analysis/configure.html", s=s, periods=TIME_PERIODS)


@bp.route("/<int:session_id>/start", methods=["POST"])
@admin_required
def start(session_id):
    s = _session_or_404(session_id)
    is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest"
    if s.status in ("queued", "processing") or jobs.is_active(s.id):
        msg = "This analysis is already running — showing the live monitor."
        return (jsonify(error=msg, redirect=url_for("analysis.monitor", session_id=s.id)), 409) if is_ajax else \
            (flash(msg, "info") or redirect(url_for("analysis.monitor", session_id=s.id)))
    form = request.form
    errors = []
    s.name = (form.get("name") or s.name).strip()[:200]
    s.recording_date = parse_date(form.get("recording_date"))
    s.recording_start_time = parse_time(form.get("recording_time"))
    if not s.recording_date:
        errors.append("Original recording date is required.")
    if s.recording_start_time:
        s.time_period = period_for_hour(s.recording_start_time.hour)
        s.time_source = "recording"
    else:
        s.time_period = form.get("time_period") if form.get("time_period") in PERIOD_NAMES else None
        s.time_source = "manual"
        if not s.time_period:
            errors.append("Provide the recording start time or select a time period.")
    s.confidence_threshold = clamp(form.get("confidence"), 0.05, 0.95, 0.35)
    s.iou_threshold = clamp(form.get("iou"), 0.1, 0.95, 0.45)
    s.line_orientation = form.get("line_orientation") if form.get("line_orientation") in ("horizontal", "vertical") \
        else "horizontal"
    s.line_position = clamp(form.get("line_position"), 0.05, 0.95, 0.6)
    s.count_direction = form.get("count_direction") if form.get("count_direction") in ("both", "forward", "reverse") \
        else "both"
    s.frame_stride = int(clamp(form.get("frame_stride"), 1, 5, 1))
    s.annotation_interval = clamp(form.get("annotation_interval"), 0, 60, 2.0)
    s.lane_notes = (form.get("lane_notes") or "").strip()[:200] or None
    if errors:
        db.session.rollback()
        if is_ajax:
            return jsonify(error=" ".join(errors)), 400
        for e in errors:
            flash(e, "danger")
        return redirect(url_for("analysis.configure", session_id=s.id))
    db.session.commit()
    try:
        jobs.enqueue(s.id, current_user.id)
    except DuplicateJobError as exc:
        if is_ajax:
            return jsonify(error=str(exc), redirect=url_for("analysis.monitor", session_id=s.id)), 409
        flash(str(exc), "info")
        return redirect(url_for("analysis.monitor", session_id=s.id))
    audit("analysis_started", "session", s.id, f"conf={s.confidence_threshold} iou={s.iou_threshold} "
                                                f"line={s.line_orientation}@{s.line_position}")
    target = url_for("analysis.monitor", session_id=s.id)
    return jsonify(ok=True, redirect=target) if is_ajax else redirect(target)


@bp.route("/<int:session_id>/rerun", methods=["POST"])
@admin_required
def rerun(session_id):
    s = _session_or_404(session_id)
    if s.source != "traffix" or not s.video:
        flash("Only TRAFFIX AI sessions with an uploaded video can be re-run.", "warning")
        return redirect(url_for("analysis.detail", session_id=s.id))
    if s.is_active_job:
        return redirect(url_for("analysis.monitor", session_id=s.id))
    if TrafficNotice.query.filter_by(session_id=s.id, status="published").count():
        flash("This analysis has published notices. Withdraw them before re-running.", "warning")
        return redirect(url_for("analysis.detail", session_id=s.id))
    s.status = "ready"
    db.session.commit()
    audit("analysis_rerun_requested", "session", s.id)
    return redirect(url_for("analysis.configure", session_id=s.id))


@bp.route("/<int:session_id>/cancel", methods=["POST"])
@admin_required
def cancel(session_id):
    s = _session_or_404(session_id)
    if s.status == "queued" and not jobs.is_active(s.id):
        s.status = "cancelled"
        db.session.commit()
    else:
        jobs.cancel(s.id)
    audit("analysis_cancel", "session", s.id)
    flash("Cancellation requested.", "info")
    return redirect(url_for("analysis.monitor", session_id=s.id))


# ------------------------------------------------------------------ live monitor
@bp.route("/monitor")
@admin_required
def monitor_index():
    active = AnalysisSession.query.filter(AnalysisSession.status.in_(["queued", "processing"])).order_by(
        AnalysisSession.id).all()
    if len(active) == 1:
        return redirect(url_for("analysis.monitor", session_id=active[0].id))
    recent = AnalysisSession.query.filter_by(source="traffix").order_by(AnalysisSession.id.desc()).limit(8).all()
    return render_template("analysis/monitor_index.html", active=active, recent=recent)


@bp.route("/<int:session_id>/monitor")
@admin_required
def monitor(session_id):
    s = _session_or_404(session_id)
    return render_template("analysis/monitor.html", s=s)


@bp.route("/<int:session_id>/stream")
@admin_required
def stream(session_id):
    """Protected MJPEG stream of backend-annotated frames (OpenCV-drawn) for the live preview."""
    _session_or_404(session_id)
    app = current_app._get_current_object()

    def generate():
        last_seq, idle_since = -1, time.time()
        while True:
            seq, jpeg = live.frame(session_id)
            if jpeg is not None and seq != last_seq:
                last_seq, idle_since = seq, time.time()
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() +
                       b"\r\n\r\n" + jpeg + b"\r\n")
            else:
                active = jobs.is_active(session_id)
                if not active and time.time() - idle_since > 3:
                    break  # job finished; client switches to the final video
                if time.time() - idle_since > 600:
                    break
                time.sleep(0.03)

    resp = Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp


@bp.route("/<int:session_id>/status")
@admin_required
def status(session_id):
    s = _session_or_404(session_id)
    t = live.telemetry(session_id) if s.status in ("queued", "processing") or jobs.is_active(s.id) else None
    data = {"status": s.status, "progress": s.progress, "frames_processed": s.frames_processed,
            "total_frames": s.total_frames or (s.video.total_frames if s.video else 0),
            "processing_fps": s.processing_fps, "total": s.total_vehicles or 0, "counts": s.counts,
            "road": s.road.name, "recording": s.recording_label, "error": s.error_message,
            "density": s.density_level, "unique_tracks": s.unique_tracks, "frame_detections": s.frame_detections,
            "has_live_frame": live.frame(session_id)[1] is not None}
    if t:
        data.update({k: v for k, v in t.items() if v is not None})
        if s.status in ("completed", "failed", "cancelled"):
            data["status"] = s.status
    if s.status == "completed":
        data["video_url"] = url_for("analysis.video", session_id=s.id)
        data["detail_url"] = url_for("analysis.detail", session_id=s.id)
        data["download_url"] = url_for("analysis.video", session_id=s.id, download=1)
    return jsonify(data)


# ------------------------------------------------------------------ results
@bp.route("/<int:session_id>")
@admin_required
def detail(session_id):
    s = _session_or_404(session_id)
    crossings = s.crossings.order_by(CrossingEvent.video_timestamp).all()
    tracks = s.tracks.order_by(TrackedVehicle.track_id).all()
    snap_dir = os.path.join(current_app.config["PROCESSED_DIR"], f"session_{s.id}", "snapshots")
    snapshots = sorted(os.listdir(snap_dir))[:24] if os.path.isdir(snap_dir) else []
    frames = {st: s.frames.filter(ExtractedFrame.review_status == st).count()
              for st in ("pending", "confirmed", "rejected", "needs_correction")}
    notices = TrafficNotice.query.filter_by(session_id=s.id).order_by(TrafficNotice.id.desc()).all()
    return render_template("analysis/detail.html", s=s, crossings=crossings, tracks=tracks, snapshots=snapshots,
                           frames=frames, notices=notices)


@bp.route("/<int:session_id>/video")
@admin_required
def video(session_id):
    s = _session_or_404(session_id)
    if not s.processed_video:
        return jsonify(error="Processed video not available"), 404
    path = safe_join_storage(current_app.config["PROCESSED_DIR"], s.processed_video)
    if request.args.get("download"):
        audit("processed_video_download", "session", s.id)
        return send_file(path, mimetype="video/mp4", as_attachment=True,
                         download_name=f"traffix_session_{s.id}_annotated.mp4")
    return send_file(path, mimetype=s.processed_video_mime or "video/mp4", conditional=True)


@bp.route("/<int:session_id>/original-video")
@admin_required
def original_video(session_id):
    s = _session_or_404(session_id)
    if not s.video or not s.video.stored_filename:
        return jsonify(error="Original uploaded video not available"), 404
    path = safe_join_storage(current_app.config["UPLOAD_DIR"], s.video.stored_filename)
    if request.args.get("download"):
        audit("original_video_download", "session", s.id)
        return send_file(path, mimetype="video/mp4", as_attachment=True,
                         download_name=s.video.original_filename or f"traffix_session_{s.id}_original.mp4")
    return send_file(path, mimetype="video/mp4", conditional=True)


@bp.route("/<int:session_id>/thumbnail")
@admin_required
def thumbnail(session_id):
    s = _session_or_404(session_id)
    return send_file(safe_join_storage(current_app.config["PROCESSED_DIR"], s.thumbnail), mimetype="image/jpeg")


@bp.route("/<int:session_id>/snapshot/<name>")
@admin_required
def snapshot(session_id, name):
    _session_or_404(session_id)
    folder = os.path.join(current_app.config["PROCESSED_DIR"], f"session_{session_id}", "snapshots")
    return send_file(safe_join_storage(folder, os.path.basename(name)), mimetype="image/jpeg")


@bp.route("/<int:session_id>/approve", methods=["POST"])
@admin_required
def approve(session_id):
    s = _session_or_404(session_id)
    action = request.form.get("action", "approve")
    if s.status != "completed" or s.source != "traffix":
        flash("Only completed TRAFFIX AI analyses can be approved.", "warning")
        return redirect(url_for("analysis.detail", session_id=s.id))
    if action == "approve":
        s.review_status, s.approved_by_id, s.approved_at = "approved", current_user.id, datetime.now()
    elif action == "reject":
        s.review_status, s.approved_by_id, s.approved_at = "rejected", current_user.id, datetime.now()
    else:
        s.review_status, s.approved_by_id, s.approved_at = "unreviewed", None, None
    s.review_notes = (request.form.get("notes") or "").strip()[:2000] or s.review_notes
    db.session.commit()
    audit(f"analysis_{action}", "session", s.id, s.review_notes)
    flash({"approve": "Results approved — they can now be published to police.",
           "reject": "Results marked as rejected.", "reset": "Approval reset."}.get(action, "Updated."), "success")
    return redirect(url_for("analysis.detail", session_id=s.id))


@bp.route("/<int:session_id>/delete", methods=["POST"])
@admin_required
def delete(session_id):
    s = _session_or_404(session_id)
    if s.is_active_job:
        flash("Cancel the running job before deleting.", "warning")
        return redirect(url_for("analysis.detail", session_id=s.id))
    if TrafficNotice.query.filter_by(session_id=s.id).count():
        flash("This analysis is referenced by traffic notices and cannot be deleted.", "warning")
        return redirect(url_for("analysis.detail", session_id=s.id))
    cfg = current_app.config
    from ..models import TrafficStatistic
    TrafficStatistic.query.filter_by(session_id=s.id).delete()
    shutil.rmtree(os.path.join(cfg["PROCESSED_DIR"], f"session_{s.id}"), ignore_errors=True)
    shutil.rmtree(os.path.join(cfg["FRAMES_DIR"], f"session_{s.id}"), ignore_errors=True)
    name = s.name
    db.session.delete(s)
    db.session.commit()
    audit("analysis_deleted", "session", session_id, name + " (original upload retained)")
    flash("Analysis deleted. The original uploaded video file was retained.", "success")
    return redirect(url_for("analysis.index"))
