"""Dedicated Police Intelligence Dashboard blueprint.

Strictly enforces read-only access to administrator-approved and published intelligence:
* Published traffic notices + acknowledgements
* Approved road-wise traffic counts, vehicle distributions, density classifications, peak periods
* Authorized processed-video evidence (only when shared on a published notice)
* Explicitly shared PDF reports
"""
from datetime import datetime

from flask import (Blueprint, abort, current_app, flash, jsonify, redirect, render_template,
                   request, send_file, url_for)
from flask_login import current_user

from ..extensions import db
from ..models import (ALERT_STATUSES, PRIORITIES, AlertAcknowledgement, GeneratedReport,
                      NoticeAcknowledgement, Road, TrafficAlert, TrafficNotice, WhatsAppAlertLog)
from ..services import analytics as A
from ..services.alerts import emit_alert_event
from ..services.whatsapp import refresh_delivery_confirmations
from ..utils import audit, parse_date, police_required, safe_join_storage

bp = Blueprint("police", __name__, url_prefix="/police")


@bp.route("/dashboard")
@police_required
def dashboard():
    road_id = request.args.get("road_id", type=int)
    priority = request.args.get("priority", "")
    alert_status = request.args.get("alert_status", "")
    start = parse_date(request.args.get("start"))
    end = parse_date(request.args.get("end"))

    # Analytics strictly limited to approved sessions
    f = A.Filters(road_id=road_id, start=start, end=end, approved_only=True)
    nq = TrafficNotice.query.filter_by(status="published")
    if road_id:
        nq = nq.filter(TrafficNotice.road_id == road_id)
    if priority in PRIORITIES:
        nq = nq.filter(TrafficNotice.priority == priority)
    if start:
        nq = nq.filter(db.func.date(TrafficNotice.published_at) >= start)
    if end:
        nq = nq.filter(db.func.date(TrafficNotice.published_at) <= end)
    notices = nq.order_by(TrafficNotice.published_at.desc()).all()

    # Live Automatic High/Critical Traffic Alerts
    aq = TrafficAlert.query
    if road_id:
        aq = aq.filter(TrafficAlert.road_id == road_id)
    if priority in PRIORITIES:
        aq = aq.filter(TrafficAlert.priority == priority)
    if alert_status in ALERT_STATUSES:
        aq = aq.filter(TrafficAlert.status == alert_status)
    if start:
        aq = aq.filter(db.func.date(TrafficAlert.created_at) >= start)
    if end:
        aq = aq.filter(db.func.date(TrafficAlert.created_at) <= end)
    live_alerts = aq.order_by(TrafficAlert.created_at.desc()).limit(100).all()
    active_live_alerts_count = TrafficAlert.query.filter_by(status="active").count()

    my_acks = {a.notice_id: a for a in NoticeAcknowledgement.query.filter_by(user_id=current_user.id).all()}
    ack_history = NoticeAcknowledgement.query.filter_by(user_id=current_user.id).order_by(
        NoticeAcknowledgement.acknowledged_at.desc()).limit(30).all()
    alert_ack_history = AlertAcknowledgement.query.filter_by(user_id=current_user.id).order_by(
        AlertAcknowledgement.created_at.desc()).limit(30).all()
    shared_reports = GeneratedReport.query.filter_by(shared_with_police=True).order_by(
        GeneratedReport.created_at.desc()).all()
    roads = Road.query.filter_by(status="active").order_by(Road.name).all()
    high_alerts = [n for n in notices if n.priority in ("high", "critical")]

    wq = WhatsAppAlertLog.query.filter(WhatsAppAlertLog.severity.in_(["HIGH", "CRITICAL"]))
    if road_id:
        wq = wq.filter(WhatsAppAlertLog.road_id == road_id)
    if start:
        wq = wq.filter(db.func.date(WhatsAppAlertLog.created_at) >= start)
    if end:
        wq = wq.filter(db.func.date(WhatsAppAlertLog.created_at) <= end)
    wa_logs = wq.order_by(WhatsAppAlertLog.created_at.desc()).limit(30).all()
    refresh_delivery_confirmations(current_app, wa_logs, timeout=0.8)

    return render_template(
        "police/dashboard.html",
        f=f, priority=priority, alert_status=alert_status, alert_statuses=ALERT_STATUSES,
        roads=roads, notices=notices, high_alerts=high_alerts,
        live_alerts=live_alerts, active_live_alerts_count=active_live_alerts_count,
        my_acks=my_acks, ack_history=ack_history, alert_ack_history=alert_ack_history,
        shared_reports=shared_reports, wa_logs=wa_logs,
        s=A.summary(f), road_rows=A.by_road(f), hourly=A.hourly(f), periods=A.periods(f),
        density=A.density_distribution(f), congestion=A.congestion_periods(f))


@bp.route("/api/alerts")
@police_required
def api_alerts():
    q = TrafficAlert.query
    road_id = request.args.get("road_id", type=int)
    priority = request.args.get("priority", "")
    status = request.args.get("status", "")
    if road_id:
        q = q.filter(TrafficAlert.road_id == road_id)
    if priority in PRIORITIES:
        q = q.filter(TrafficAlert.priority == priority)
    if status in ALERT_STATUSES:
        q = q.filter(TrafficAlert.status == status)
    alerts = q.order_by(TrafficAlert.created_at.desc()).limit(100).all()
    return jsonify(alerts=[a.to_dict() for a in alerts], active_count=TrafficAlert.query.filter_by(status="active").count())


@bp.route("/alerts/<int:alert_id>")
@police_required
def alert_detail(alert_id):
    alert = db.get_or_404(TrafficAlert, alert_id)
    history = alert.acknowledgements.order_by(AlertAcknowledgement.created_at.desc()).all()
    return render_template("police/alert_detail.html", alert=alert, history=history, alert_statuses=ALERT_STATUSES)


@bp.route("/alerts/<int:alert_id>/status", methods=["POST"])
@police_required
def update_alert_status(alert_id):
    alert = db.get_or_404(TrafficAlert, alert_id)
    new_status = (request.form.get("status") or "acknowledged").strip().lower()
    if new_status not in ("acknowledged", "monitoring", "resolved"):
        new_status = "acknowledged"
    remarks = (request.form.get("remarks") or "").strip()[:500]
    now_dt = datetime.now()
    alert.status = new_status
    if alert.acknowledged_at is None or new_status == "acknowledged":
        alert.acknowledged_by_id = current_user.id
        alert.acknowledged_at = now_dt
    if new_status == "resolved":
        alert.resolved_at = now_dt
        alert.is_ongoing_episode = False
    if remarks:
        alert.notes = remarks
    db.session.add(AlertAcknowledgement(
        alert_id=alert.id,
        user_id=current_user.id,
        status=new_status,
        remarks=remarks,
        created_at=now_dt,
    ))
    db.session.commit()
    audit("traffic_alert_updated", "traffic_alert", alert.id, f"status={new_status} {remarks}")
    emit_alert_event("alert_updated", alert.to_dict())
    if request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json:
        return jsonify(ok=True, alert=alert.to_dict())
    flash(f"Alert {alert.alert_code} updated to {new_status.upper()}.", "success")
    return redirect(request.referrer or url_for("police.alert_detail", alert_id=alert.id))


@bp.route("/alerts/<int:alert_id>/evidence")
@police_required
def alert_evidence(alert_id):
    alert = db.get_or_404(TrafficAlert, alert_id)
    folder = None
    rel_path = None
    if alert.evidence_video_type == "camera_recording" and alert.evidence_video_path:
        folder, rel_path = current_app.config["CAMERA_ANNOTATED_DIR"], alert.evidence_video_path
    elif alert.recording and alert.recording.annotated_video_path:
        folder, rel_path = current_app.config["CAMERA_ANNOTATED_DIR"], alert.recording.annotated_video_path
    elif alert.evidence_video_type == "analysis_session" and alert.evidence_video_path:
        folder, rel_path = current_app.config["PROCESSED_DIR"], alert.evidence_video_path
    elif alert.analysis_session and alert.analysis_session.processed_video:
        folder, rel_path = current_app.config["PROCESSED_DIR"], alert.analysis_session.processed_video
    if not folder or not rel_path:
        abort(404)
    path = safe_join_storage(folder, rel_path)
    if request.args.get("download"):
        audit("police_alert_evidence_download", "traffic_alert", alert.id)
        return send_file(path, mimetype="video/mp4", as_attachment=True,
                         download_name=f"{alert.alert_code}_evidence.mp4")
    return send_file(path, mimetype="video/mp4", conditional=True)


@bp.route("/map")
@police_required
def map_view():
    from .cameras import _build_map_payload
    payload = _build_map_payload()
    return render_template("cameras/map.html", map_data=payload, is_police=True)


@bp.route("/api/map")
@police_required
def api_map():
    from .cameras import _build_map_payload
    return jsonify(_build_map_payload())


@bp.route("/api/analytics")
@police_required
def api_analytics():
    f = A.Filters(
        road_id=request.args.get("road_id", type=int) or None,
        start=parse_date(request.args.get("start")),
        end=parse_date(request.args.get("end")),
        approved_only=True,
    )
    return jsonify(A.full_payload(f))


@bp.route("/notices/<int:notice_id>")
@police_required
def notice_detail(notice_id):
    notice = db.get_or_404(TrafficNotice, notice_id)
    if notice.status != "published":
        abort(404)
    my_ack = NoticeAcknowledgement.query.filter_by(notice_id=notice.id, user_id=current_user.id).first()
    acks = notice.acknowledgements.order_by(NoticeAcknowledgement.acknowledged_at.desc()).all()
    return render_template("police/notice_detail.html", notice=notice, my_ack=my_ack, acks=acks)


@bp.route("/notices/<int:notice_id>/acknowledge", methods=["POST"])
@police_required
def acknowledge(notice_id):
    notice = db.get_or_404(TrafficNotice, notice_id)
    if notice.status != "published":
        abort(404)
    remarks = (request.form.get("remarks") or "").strip()[:500]
    existing = NoticeAcknowledgement.query.filter_by(notice_id=notice.id, user_id=current_user.id).first()
    if existing:
        existing.remarks = remarks or existing.remarks
        existing.acknowledged_at = datetime.now()
    else:
        db.session.add(NoticeAcknowledgement(notice_id=notice.id, user_id=current_user.id,
                                             remarks=remarks, acknowledged_at=datetime.now()))
    db.session.commit()
    audit("notice_acknowledged", "notice", notice.id, remarks)
    flash(f"Acknowledged notice {notice.notice_code}.", "success")
    return redirect(request.referrer or url_for("police.notice_detail", notice_id=notice.id))


@bp.route("/notices/<int:notice_id>/evidence")
@police_required
def evidence_video(notice_id):
    notice = db.get_or_404(TrafficNotice, notice_id)
    if notice.status != "published" or not notice.include_evidence:
        abort(403)
    session = notice.session
    if not session or not session.processed_video:
        abort(404)
    path = safe_join_storage(current_app.config["PROCESSED_DIR"], session.processed_video)
    if request.args.get("download"):
        audit("police_evidence_download", "notice", notice.id)
        return send_file(path, mimetype="video/mp4", as_attachment=True,
                         download_name=f"{notice.notice_code}_evidence.mp4")
    return send_file(path, mimetype=session.processed_video_mime or "video/mp4", conditional=True)


@bp.route("/reports/<int:report_id>/download")
@police_required
def download_report(report_id):
    rep = db.get_or_404(GeneratedReport, report_id)
    if not rep.shared_with_police:
        audit("police_unauthorized_report", "report", rep.id)
        abort(403)
    path = safe_join_storage(current_app.config["REPORTS_DIR"], rep.filename)
    audit("police_report_download", "report", rep.id)
    return send_file(path, mimetype="application/pdf", as_attachment=True, download_name=rep.filename)
