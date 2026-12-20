"""Admin Traffic Notices & Police Intelligence Publication blueprint."""
import json
from datetime import datetime

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user

from ..extensions import db
from ..models import (PRIORITIES, AnalysisSession, NoticeAcknowledgement, Road, TrafficNotice)
from ..utils import admin_required, audit

bp = Blueprint("notices", __name__, url_prefix="/notices")


@bp.route("/")
@admin_required
def index():
    q = TrafficNotice.query
    road_id = request.args.get("road_id", type=int)
    priority = request.args.get("priority", "")
    status = request.args.get("status", "")
    if road_id:
        q = q.filter(TrafficNotice.road_id == road_id)
    if priority in PRIORITIES:
        q = q.filter(TrafficNotice.priority == priority)
    if status in ("published", "withdrawn"):
        q = q.filter(TrafficNotice.status == status)
    notices = q.order_by(TrafficNotice.published_at.desc()).all()
    approved_sessions = AnalysisSession.query.filter_by(status="completed", review_status="approved",
                                                        source="traffix").order_by(AnalysisSession.id.desc()).all()
    roads = Road.query.order_by(Road.name).all()
    acks = NoticeAcknowledgement.query.order_by(NoticeAcknowledgement.acknowledged_at.desc()).limit(30).all()
    return render_template("notices/index.html", notices=notices, approved_sessions=approved_sessions,
                           roads=roads, acks=acks)


@bp.route("/publish", methods=["POST"])
@admin_required
def publish():
    session_id = request.form.get("session_id", type=int)
    session = db.get_or_404(AnalysisSession, session_id)
    if session.status != "completed" or session.review_status != "approved" or session.source != "traffix":
        flash("Only human-approved TRAFFIX AI analysis results can be published to police.", "danger")
        return redirect(request.referrer or url_for("notices.index"))
    title = (request.form.get("title") or f"Traffic Notice — {session.road.name}").strip()[:200]
    priority = request.form.get("priority", "normal")
    if priority not in PRIORITIES:
        priority = "normal"
    remarks = (request.form.get("remarks") or "").strip()[:2000]
    include_evidence = request.form.get("include_evidence") in ("1", "true", "on")

    total = session.total_vehicles or 0
    counts = session.counts
    pct = {k: round(v * 100.0 / total, 1) if total else 0.0 for k, v in counts.items()}
    snapshot = {
        "total": total,
        "counts": counts,
        "percentages": pct,
        "flow_per_minute": session.flow_per_minute,
        "density_level": session.density_level,
        "recording_label": session.recording_label,
        "road_name": session.road.name,
        "road_location": session.road.location,
    }
    notice = TrafficNotice(
        session_id=session.id, road_id=session.road_id, title=title, priority=priority,
        density_level=session.density_level, snapshot_json=json.dumps(snapshot), remarks=remarks,
        include_evidence=include_evidence, status="published", published_by_id=current_user.id,
        published_at=datetime.now())
    db.session.add(notice)
    db.session.flush()
    notice.notice_code = f"TX-NTC-{datetime.now():%Y%m%d}-{notice.id:04d}"
    db.session.commit()
    audit("notice_published", "notice", notice.id, f"{notice.notice_code} priority={priority}")
    flash(f"Published traffic notice {notice.notice_code} to Police Intelligence Dashboard.", "success")
    return redirect(url_for("notices.detail", notice_id=notice.id))


@bp.route("/<int:notice_id>")
@admin_required
def detail(notice_id):
    notice = db.get_or_404(TrafficNotice, notice_id)
    acks = notice.acknowledgements.order_by(NoticeAcknowledgement.acknowledged_at.desc()).all()
    return render_template("notices/detail.html", notice=notice, acks=acks)


@bp.route("/<int:notice_id>/withdraw", methods=["POST"])
@admin_required
def withdraw(notice_id):
    notice = db.get_or_404(TrafficNotice, notice_id)
    notice.status = "withdrawn" if notice.status == "published" else "published"
    db.session.commit()
    audit("notice_status", "notice", notice.id, notice.status)
    flash(f"Notice {notice.notice_code} is now {notice.status}.", "info")
    return redirect(request.referrer or url_for("notices.detail", notice_id=notice.id))
