"""Admin Live Camera Monitoring, Recording & GPS Map blueprint.

All endpoints strictly enforce @admin_required on the backend.
"""
import time
from datetime import datetime

from flask import (Blueprint, Response, abort, current_app, flash, jsonify, redirect,
                   render_template, request, send_file, url_for)
from flask_login import current_user

from ..extensions import db
from ..models import (CAMERA_SOURCE_TYPES, Camera, CameraRecording, DensityHistory,
                      LiveMonitoringSession, Road, TrafficAlert, get_setting)
from ..services.live_cameras import CameraAlreadyRunningError, live_cameras
from ..utils import (admin_required, audit, clamp, parse_gps_coords, safe_join_storage,
                     validate_camera_source)

bp = Blueprint("cameras", __name__, url_prefix="/cameras")


def _build_map_payload():
    """Shared real-data payload for Admin and Police GPS Traffic Monitoring Maps (never invents coordinates)."""
    cameras = Camera.query.order_by(Camera.id.asc()).all()
    active_alerts = TrafficAlert.query.filter(
        TrafficAlert.status.in_(["active", "acknowledged", "monitoring"])
    ).order_by(TrafficAlert.created_at.desc()).all()

    alerts_by_cam = {}
    alerts_by_road = {}
    for al in active_alerts:
        if al.camera_id:
            alerts_by_cam.setdefault(al.camera_id, []).append(al.to_dict())
        alerts_by_road.setdefault(al.road_id, []).append(al.to_dict())

    cam_rows = []
    for c in cameras:
        tel = live_cameras.telemetry(c.id) if live_cameras.is_running(c.id) else None
        latest_sess = LiveMonitoringSession.query.filter_by(camera_id=c.id).order_by(
            LiveMonitoringSession.id.desc()).first()
        density = (tel.get("density_level") if tel else None) or (latest_sess.current_density if latest_sess else "Low")
        counts = (tel.get("counts") if tel else None) or (latest_sess.counts if latest_sess else {
            "car": 0, "motorcycle": 0, "bus": 0, "truck": 0
        })
        total = tel.get("total", 0) if tel else (latest_sess.total_vehicles if latest_sess else 0)
        flow = tel.get("flow_per_minute", 0.0) if tel else (latest_sess.current_flow_per_min if latest_sess else 0.0)
        cam_alerts = alerts_by_cam.get(c.id, [])

        cam_rows.append({
            "id": c.id,
            "camera_code": c.camera_code,
            "name": c.name,
            "road_id": c.road_id,
            "road_name": c.road.name if c.road else "-",
            "location_name": c.location_name,
            "source_type": c.source_type,
            "is_active": bool(c.is_active),
            "connection_status": "online" if live_cameras.is_running(c.id) and c.connection_status == "online" else c.connection_status,
            "has_gps": c.has_gps,
            "latitude": c.latitude,
            "longitude": c.longitude,
            "gps_display": c.gps_display,
            "google_maps_url": c.google_maps_url,
            "density_level": density,
            "flow_per_minute": round(float(flow or 0.0), 2),
            "total_vehicles": total,
            "counts": counts,
            "active_alerts_count": len(cam_alerts),
            "alerts": cam_alerts[:5],
            "road_thresholds": {
                "low": c.road.low_threshold if c.road else 10.0,
                "high": c.road.high_threshold if c.road else 30.0,
                "critical": c.road.effective_critical_threshold if c.road else 45.0,
            },
        })

    alert_markers = [al.to_dict() for al in active_alerts if al.has_gps]
    return {"cameras": cam_rows, "alerts": alert_markers, "total_active_alerts": len(active_alerts)}


@bp.route("/")
@admin_required
def index():
    cameras = Camera.query.order_by(Camera.is_active.desc(), Camera.id.desc()).all()
    roads = Road.query.filter_by(status="active").order_by(Road.name).all()
    recent_sessions = LiveMonitoringSession.query.order_by(LiveMonitoringSession.started_at.desc()).limit(10).all()
    recent_recordings = CameraRecording.query.order_by(CameraRecording.started_at.desc()).limit(12).all()
    active_alerts = TrafficAlert.query.filter(
        TrafficAlert.status.in_(["active", "acknowledged", "monitoring"])
    ).order_by(TrafficAlert.created_at.desc()).limit(10).all()
    live_states = {c.id: live_cameras.telemetry(c.id) for c in cameras if live_cameras.is_running(c.id)}
    running_ids = {c.id for c in cameras if live_cameras.is_running(c.id)}
    return render_template(
        "cameras/index.html",
        cameras=cameras,
        roads=roads,
        recent_sessions=recent_sessions,
        recent_recordings=recent_recordings,
        active_alerts=active_alerts,
        live_states=live_states,
        running_ids=running_ids,
    )


def _populate_camera_from_form(cam, form):
    road = db.session.get(Road, form.get("road_id", type=int) or 0)
    if not road:
        raise ValueError("Select a valid monitored road for this camera.")
    name = (form.get("name") or "").strip()[:150]
    if not name:
        raise ValueError("Camera name is required.")
    source_type = form.get("source_type", "rtsp")
    if source_type not in CAMERA_SOURCE_TYPES:
        raise ValueError("Invalid camera source type.")
    source_url = validate_camera_source(source_type, form.get("source_url"))
    location_name = (form.get("location_name") or road.location).strip()[:200]
    lat, lon = parse_gps_coords(form.get("latitude"), form.get("longitude"))
    gps_source = form.get("gps_source", "manual")
    if lat is None:
        gps_source = "unset"
    elif gps_source not in ("manual", "browser_geolocation"):
        gps_source = "manual"

    cam.name = name
    cam.road_id = road.id
    cam.source_type = source_type
    cam.source_url = source_url
    cam.location_name = location_name
    cam.latitude = lat
    cam.longitude = lon
    cam.gps_source = gps_source
    cam.confidence_threshold = clamp(form.get("confidence_threshold"), 0.1, 0.95, float(get_setting("default_confidence", 0.35)))
    cam.iou_threshold = clamp(form.get("iou_threshold"), 0.1, 0.95, float(get_setting("default_iou", 0.45)))
    orient = form.get("line_orientation", "horizontal")
    cam.line_orientation = orient if orient in ("horizontal", "vertical") else "horizontal"
    cam.line_position = clamp(form.get("line_position"), 0.05, 0.95, float(get_setting("default_line_position", 0.60)))
    direction = form.get("count_direction", "both")
    cam.count_direction = direction if direction in ("both", "forward", "reverse") else "both"
    cam.density_window_seconds = int(clamp(form.get("density_window_seconds"), 10, 600,
                                           float(get_setting("live_density_window_seconds", 60))))
    cam.alert_cooldown_seconds = int(clamp(form.get("alert_cooldown_seconds"), 15, 3600,
                                           float(get_setting("live_alert_cooldown_seconds", 180))))
    cam.is_active = form.get("is_active") in ("1", "true", "on", "active", None) if cam.id is None else (
        form.get("is_active") in ("1", "true", "on", "active")
    )


@bp.route("/new", methods=["GET", "POST"])
@admin_required
def create():
    roads = Road.query.filter_by(status="active").order_by(Road.name).all()
    if request.method == "POST":
        cam = Camera(created_by_id=current_user.id)
        try:
            _populate_camera_from_form(cam, request.form)
        except ValueError as exc:
            flash(str(exc), "danger")
            return render_template("cameras/form.html", cam=cam, roads=roads)
        db.session.add(cam)
        db.session.flush()
        cam.camera_code = f"CAM-{cam.id:03d}"
        db.session.commit()
        audit("camera_created", "camera", cam.id, f"{cam.camera_code} {cam.name} ({cam.source_type})")
        flash(f"Camera {cam.camera_code} ('{cam.name}') registered successfully.", "success")
        return redirect(url_for("cameras.index"))
    return render_template("cameras/form.html", cam=None, roads=roads)


@bp.route("/<int:camera_id>/edit", methods=["GET", "POST"])
@admin_required
def edit(camera_id):
    cam = db.get_or_404(Camera, camera_id)
    roads = Road.query.order_by(Road.name).all()
    if request.method == "POST":
        if live_cameras.is_running(cam.id):
            flash("Stop live monitoring on this camera before modifying its configuration.", "warning")
            return redirect(url_for("cameras.index"))
        try:
            _populate_camera_from_form(cam, request.form)
        except ValueError as exc:
            flash(str(exc), "danger")
            return render_template("cameras/form.html", cam=cam, roads=roads)
        db.session.commit()
        audit("camera_updated", "camera", cam.id, f"{cam.camera_code} {cam.name}")
        flash(f"Camera {cam.camera_code} configuration updated.", "success")
        return redirect(url_for("cameras.index"))
    return render_template("cameras/form.html", cam=cam, roads=roads)


@bp.route("/<int:camera_id>/toggle", methods=["POST"])
@admin_required
def toggle(camera_id):
    cam = db.get_or_404(Camera, camera_id)
    if cam.is_active and live_cameras.is_running(cam.id):
        live_cameras.stop_camera(cam.id)
    cam.is_active = not cam.is_active
    db.session.commit()
    audit("camera_status", "camera", cam.id, "active" if cam.is_active else "inactive")
    flash(f"Camera {cam.camera_code} is now {'active' if cam.is_active else 'deactivated'}.", "info")
    return redirect(url_for("cameras.index"))


@bp.route("/<int:camera_id>/delete", methods=["POST"])
@admin_required
def delete(camera_id):
    cam = db.get_or_404(Camera, camera_id)
    if live_cameras.is_running(cam.id):
        live_cameras.stop_camera(cam.id)
    has_history = (
        LiveMonitoringSession.query.filter_by(camera_id=cam.id).count()
        or CameraRecording.query.filter_by(camera_id=cam.id).count()
        or TrafficAlert.query.filter_by(camera_id=cam.id).count()
    )
    if has_history:
        cam.is_active = False
        cam.connection_status = "offline"
        db.session.commit()
        audit("camera_deactivated", "camera", cam.id, "delete blocked: has monitoring/alert history")
        flash(f"Camera {cam.camera_code} has recorded sessions or alerts and was deactivated to preserve history.", "warning")
        return redirect(url_for("cameras.index"))
    code = cam.camera_code
    db.session.delete(cam)
    db.session.commit()
    audit("camera_deleted", "camera", camera_id, code)
    flash(f"Camera {code} removed.", "success")
    return redirect(url_for("cameras.index"))


@bp.route("/<int:camera_id>/start", methods=["POST"])
@admin_required
def start(camera_id):
    cam = db.get_or_404(Camera, camera_id)
    is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json
    try:
        sess = live_cameras.start_camera(cam.id, user_id=current_user.id)
    except (CameraAlreadyRunningError, ValueError) as exc:
        if is_ajax:
            return jsonify(error=str(exc)), 409
        flash(str(exc), "warning")
        return redirect(url_for("cameras.index"))
    audit("live_camera_started", "camera", cam.id, f"session={sess.id} source={cam.masked_source}")
    if is_ajax:
        return jsonify(ok=True, session_id=sess.id, camera_id=cam.id)
    flash(f"Live monitoring started for {cam.camera_code} ({cam.name}).", "success")
    return redirect(url_for("cameras.monitor", camera_id=cam.id))


@bp.route("/<int:camera_id>/stop", methods=["POST"])
@admin_required
def stop(camera_id):
    cam = db.get_or_404(Camera, camera_id)
    is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json
    live_cameras.stop_camera(cam.id)
    audit("live_camera_stopped", "camera", cam.id, cam.camera_code)
    if is_ajax:
        return jsonify(ok=True, camera_id=cam.id)
    flash(f"Live monitoring stopped for {cam.camera_code}.", "info")
    return redirect(request.referrer or url_for("cameras.index"))


@bp.route("/<int:camera_id>/record/start", methods=["POST"])
@admin_required
def record_start(camera_id):
    cam = db.get_or_404(Camera, camera_id)
    is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json
    try:
        live_cameras.start_recording(cam.id, user_id=current_user.id)
    except RuntimeError as exc:
        if is_ajax:
            return jsonify(error=str(exc)), 400
        flash(str(exc), "warning")
        return redirect(url_for("cameras.monitor", camera_id=cam.id))
    audit("live_recording_started", "camera", cam.id, cam.camera_code)
    if is_ajax:
        return jsonify(ok=True, recording=True)
    flash(f"Recording started on {cam.camera_code} (raw + YOLOv8 annotated streams).", "success")
    return redirect(url_for("cameras.monitor", camera_id=cam.id))


@bp.route("/<int:camera_id>/record/stop", methods=["POST"])
@admin_required
def record_stop(camera_id):
    cam = db.get_or_404(Camera, camera_id)
    is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json
    stopped = live_cameras.stop_recording(cam.id)
    audit("live_recording_stopped", "camera", cam.id, f"stopped={stopped}")
    if is_ajax:
        return jsonify(ok=True, recording=False)
    flash(f"Recording stopped on {cam.camera_code}. Finalizing annotated video...", "info")
    return redirect(url_for("cameras.monitor", camera_id=cam.id))


@bp.route("/<int:camera_id>/monitor")
@admin_required
def monitor(camera_id):
    cam = db.get_or_404(Camera, camera_id)
    is_running = live_cameras.is_running(cam.id)
    tel = live_cameras.telemetry(cam.id) if is_running else None
    sessions = LiveMonitoringSession.query.filter_by(camera_id=cam.id).order_by(
        LiveMonitoringSession.started_at.desc()).limit(10).all()
    recordings = CameraRecording.query.filter_by(camera_id=cam.id).order_by(
        CameraRecording.started_at.desc()).limit(10).all()
    alerts = TrafficAlert.query.filter_by(camera_id=cam.id).order_by(
        TrafficAlert.created_at.desc()).limit(10).all()
    density_hist = DensityHistory.query.filter_by(camera_id=cam.id).order_by(
        DensityHistory.recorded_at.desc()).limit(15).all()
    return render_template(
        "cameras/monitor.html",
        cam=cam,
        is_running=is_running,
        tel=tel,
        sessions=sessions,
        recordings=recordings,
        alerts=alerts,
        density_hist=density_hist,
    )


@bp.route("/<int:camera_id>/stream")
@admin_required
def stream(camera_id):
    """Protected live MJPEG stream of actual OpenCV + YOLOv8 annotated camera frames."""
    db.get_or_404(Camera, camera_id)

    def generate():
        last_seq = -1
        idle_since = time.time()
        while True:
            seq, jpeg = live_cameras.frame(camera_id)
            if jpeg is not None and seq != last_seq:
                last_seq = seq
                idle_since = time.time()
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                       str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            else:
                if not live_cameras.is_running(camera_id) and (time.time() - idle_since) > 2.5:
                    break
                if (time.time() - idle_since) > 600:
                    break
                time.sleep(0.04)

    resp = Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp


@bp.route("/<int:camera_id>/status")
@admin_required
def status(camera_id):
    cam = db.get_or_404(Camera, camera_id)
    running = live_cameras.is_running(cam.id)
    tel = live_cameras.telemetry(cam.id) if running else None
    latest_sess = LiveMonitoringSession.query.filter_by(camera_id=cam.id).order_by(
        LiveMonitoringSession.id.desc()).first()
    data = {
        "camera_id": cam.id,
        "camera_code": cam.camera_code,
        "running": running,
        "connection_status": cam.connection_status,
        "error": cam.last_error,
        "gps_display": cam.gps_display,
        "google_maps_url": cam.google_maps_url,
        "total": latest_sess.total_vehicles if latest_sess else 0,
        "counts": latest_sess.counts if latest_sess else {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0},
        "unique_tracks": latest_sess.unique_tracks if latest_sess else 0,
        "frame_detections": latest_sess.frame_detections if latest_sess else 0,
        "frames_processed": latest_sess.frames_processed if latest_sess else 0,
        "processing_fps": latest_sess.processing_fps if latest_sess else 0.0,
        "flow_per_minute": latest_sess.current_flow_per_min if latest_sess else 0.0,
        "density_level": latest_sess.current_density if latest_sess else "Low",
        "is_recording": bool(latest_sess.is_recording) if (running and latest_sess) else False,
        "has_live_frame": live_cameras.frame(cam.id)[1] is not None,
    }
    if tel:
        data.update({k: v for k, v in tel.items() if v is not None})
        data["running"] = running
    return jsonify(data)


@bp.route("/recordings/<int:rec_id>/video")
@admin_required
def recording_video(rec_id):
    rec = db.get_or_404(CameraRecording, rec_id)
    kind = request.args.get("type", "annotated")
    if kind == "raw":
        if not rec.raw_video_path:
            abort(404)
        path = safe_join_storage(current_app.config["CAMERA_RAW_DIR"], rec.raw_video_path)
        dl_name = f"{rec.camera.camera_code}_rec_{rec.id}_original.mp4"
    else:
        if not rec.annotated_video_path:
            abort(404)
        path = safe_join_storage(current_app.config["CAMERA_ANNOTATED_DIR"], rec.annotated_video_path)
        dl_name = f"{rec.camera.camera_code}_rec_{rec.id}_annotated.mp4"
    if request.args.get("download"):
        audit("camera_recording_download", "camera_recording", rec.id, f"type={kind}")
        return send_file(path, mimetype="video/mp4", as_attachment=True, download_name=dl_name)
    return send_file(path, mimetype="video/mp4", conditional=True)


@bp.route("/map")
@admin_required
def map_view():
    payload = _build_map_payload()
    return render_template("cameras/map.html", map_data=payload, is_police=False)


@bp.route("/api/map")
@admin_required
def api_map():
    return jsonify(_build_map_payload())
