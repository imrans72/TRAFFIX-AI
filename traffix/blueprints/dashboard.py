from flask import Blueprint, current_app, jsonify, redirect, render_template, request, session, url_for
from flask_login import current_user, login_required

from ..models import (AnalysisSession, Annotation, Camera, CameraRecording, ExtractedFrame,
                      LiveMonitoringSession, Road, TrafficAlert, TrafficNotice,
                      WhatsAppAlertLog, WhatsAppRecipient)
from ..services import analytics as A
from ..services.live_cameras import live_cameras
from ..services.whatsapp import (get_whatsapp_cooldown_seconds, get_whatsapp_max_retries,
                                 get_whatsapp_status, is_whatsapp_enabled,
                                 refresh_delivery_confirmations)
from ..utils import admin_required

bp = Blueprint("dashboard", __name__)


@bp.route("/")
def root():
    if not current_user.is_authenticated:
        return redirect(url_for("auth.login"))
    return redirect(url_for("dashboard.admin_dashboard") if current_user.is_admin else url_for("police.dashboard"))


@bp.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    f = A.Filters.from_args(request.args)
    all_cameras = Camera.query.all()
    active_cam_count = sum(1 for c in all_cameras if live_cameras.is_running(c.id) and c.connection_status == "online")
    disconnected_cam_count = sum(1 for c in all_cameras if c.is_active and not (
        live_cameras.is_running(c.id) and c.connection_status == "online"))
    monitored_road_ids = {c.road_id for c in all_cameras if c.is_active}

    live_alerts_active = TrafficAlert.query.filter(
        TrafficAlert.status.in_(["active", "acknowledged", "monitoring"])
    ).order_by(TrafficAlert.created_at.desc()).all()
    unacked_alerts_count = TrafficAlert.query.filter_by(status="active").count()

    # Live session totals combined cleanly with uploaded-video totals for live KPI visibility
    live_totals = {
        "total": sum((s.total_vehicles or 0) for s in LiveMonitoringSession.query.all()),
        "car": sum((s.car_count or 0) for s in LiveMonitoringSession.query.all()),
        "motorcycle": sum((s.motorcycle_count or 0) for s in LiveMonitoringSession.query.all()),
        "bus": sum((s.bus_count or 0) for s in LiveMonitoringSession.query.all()),
        "truck": sum((s.truck_count or 0) for s in LiveMonitoringSession.query.all()),
    }
    high_density_live_roads = {
        al.road_id for al in live_alerts_active if al.density_level == "High"
    }

    live_stats = {
        "total_cameras": len(all_cameras),
        "active_cameras": active_cam_count,
        "disconnected_cameras": disconnected_cam_count,
        "monitored_roads_live": len(monitored_road_ids),
        "active_alerts": len(live_alerts_active),
        "unacked_alerts": unacked_alerts_count,
        "high_density_live_roads": len(high_density_live_roads),
        "live_totals": live_totals,
    }

    widgets = {
        "recent_uploads": AnalysisSession.query.filter(AnalysisSession.video_id.isnot(None)).order_by(
            AnalysisSession.created_at.desc()).limit(6).all(),
        "processing": AnalysisSession.query.filter(AnalysisSession.status.in_(["queued", "processing"])).all(),
        "completed": AnalysisSession.query.filter_by(status="completed", source="traffix").order_by(
            AnalysisSession.completed_at.desc()).limit(6).all(),
        "failed": AnalysisSession.query.filter_by(status="failed", source="traffix").order_by(
            AnalysisSession.id.desc()).limit(5).all(),
        "pending_frames": ExtractedFrame.query.filter(ExtractedFrame.review_status.in_(
            ["pending", "needs_correction"])).count(),
        "pending_sessions": AnalysisSession.query.join(ExtractedFrame).filter(
            ExtractedFrame.review_status.in_(["pending", "needs_correction"])).distinct().limit(5).all(),
        "notices": TrafficNotice.query.order_by(TrafficNotice.published_at.desc()).limit(5).all(),
        "alerts": TrafficNotice.query.filter(TrafficNotice.priority.in_(["high", "critical"]),
                                             TrafficNotice.status == "published").order_by(
            TrafficNotice.published_at.desc()).limit(5).all(),
        "live_alerts": live_alerts_active[:8],
        "recent_live_sessions": LiveMonitoringSession.query.order_by(
            LiveMonitoringSession.started_at.desc()).limit(6).all(),
        "recent_recordings": CameraRecording.query.order_by(
            CameraRecording.started_at.desc()).limit(6).all(),
        "high_density": A.session_query(f).filter(AnalysisSession.density_level == "High").order_by(
            AnalysisSession.recording_date.desc()).limit(5).all(),
        "road_rows": A.by_road(f),
    }
    roads = Road.query.order_by(Road.name).all()
    wa_recipients = WhatsAppRecipient.query.order_by(WhatsAppRecipient.id.asc()).all()
    wa_logs = WhatsAppAlertLog.query.order_by(WhatsAppAlertLog.created_at.desc()).limit(25).all()
    wa_status = get_whatsapp_status(current_app, timeout=1.0)
    if wa_status.get("service_reachable"):
        refresh_delivery_confirmations(current_app, wa_logs, timeout=0.8)
    wa = {
        "status": wa_status,
        "enabled": is_whatsapp_enabled(),
        "cooldown": get_whatsapp_cooldown_seconds(),
        "max_retries": get_whatsapp_max_retries(),
        "recipients": wa_recipients,
        "logs": wa_logs,
        "service_url": current_app.config.get("WHATSAPP_SERVICE_URL", "http://127.0.0.1:3001"),
        "feedback": session.pop("wa_feedback", None),
        "form_data": session.pop("wa_form_data", None) or {},
    }
    return render_template("dashboard/admin.html", f=f, roads=roads, s=A.summary(f), w=widgets, ls=live_stats, wa=wa)


@bp.route("/api/dashboard")
@admin_required
def api_dashboard():
    f = A.Filters.from_args(request.args)
    return jsonify({"summary": A.summary(f), "roads": A.by_road(f), "hourly": A.hourly(f),
                    "daily": A.daily(f), "weekly": A.weekly(f), "density": A.density_distribution(f),
                    "activity": A.activity_timeline(30)})
