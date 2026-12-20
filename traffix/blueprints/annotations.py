"""Data Annotation & Human Verification Workspace blueprint."""
import io
import json
from datetime import datetime

from flask import (Blueprint, current_app, flash, jsonify, redirect, render_template, request,
                   send_file, url_for)
from flask_login import current_user

from ..extensions import db
from ..models import (ANNOTATION_STATES, VEHICLE_CLASSES, AnalysisSession, Annotation,
                      AnnotationReview, ExtractedFrame)
from ..services.dataset import build_dataset_zip
from ..services.frames import extract_frames
from ..utils import admin_required, audit, clamp, safe_join_storage

bp = Blueprint("annotations", __name__, url_prefix="/annotations")


def _summary_stats(session_id=None):
    fq = ExtractedFrame.query
    aq = Annotation.query.filter(Annotation.is_deleted.is_(False))
    if session_id:
        fq = fq.filter(ExtractedFrame.session_id == session_id)
        aq = aq.join(ExtractedFrame).filter(ExtractedFrame.session_id == session_id)
    return {
        "total_frames": fq.count(),
        "frames_pending": fq.filter(ExtractedFrame.review_status == "pending").count(),
        "frames_confirmed": fq.filter(ExtractedFrame.review_status == "confirmed").count(),
        "frames_rejected": fq.filter(ExtractedFrame.review_status == "rejected").count(),
        "frames_needs_correction": fq.filter(ExtractedFrame.review_status == "needs_correction").count(),
        "total_annotations": aq.count(),
        "ai_annotations": aq.filter(Annotation.source == "ai").count(),
        "confirmed_annotations": aq.filter(Annotation.status == "confirmed").count(),
        "rejected_annotations": aq.filter(Annotation.status == "rejected").count(),
        "pending_annotations": aq.filter(Annotation.status == "pending").count(),
        "corrected_annotations": aq.filter(Annotation.is_corrected.is_(True)).count(),
    }


@bp.route("/")
@admin_required
def index():
    session_id = request.args.get("session_id", type=int)
    status = request.args.get("status", "")
    sessions = AnalysisSession.query.filter(AnalysisSession.source == "traffix").order_by(
        AnalysisSession.id.desc()).all()
    q = ExtractedFrame.query
    if session_id:
        q = q.filter(ExtractedFrame.session_id == session_id)
    if status in ANNOTATION_STATES:
        q = q.filter(ExtractedFrame.review_status == status)
    frames = q.order_by(ExtractedFrame.session_id.desc(), ExtractedFrame.frame_number.asc()).limit(120).all()
    selected_session = db.session.get(AnalysisSession, session_id) if session_id else None
    history = AnnotationReview.query.order_by(AnnotationReview.created_at.desc()).limit(25).all()
    return render_template("annotations/index.html", sessions=sessions, selected_session=selected_session,
                           frames=frames, status=status, stats=_summary_stats(session_id), history=history)


@bp.route("/extract", methods=["POST"])
@admin_required
def extract():
    session_id = request.form.get("session_id", type=int)
    session = db.get_or_404(AnalysisSession, session_id)
    if not session.video:
        flash("Selected session does not have an uploaded video.", "danger")
        return redirect(url_for("annotations.index"))
    method = request.form.get("method", "interval")
    interval = clamp(request.form.get("interval"), 0.5, 120.0, 5.0)
    raw_ts = request.form.get("timestamps", "")
    timestamps = []
    if method == "timestamp":
        for part in raw_ts.replace(";", ",").split(","):
            part = part.strip()
            if part:
                try:
                    timestamps.append(float(part))
                except ValueError:
                    pass
    try:
        detector = None
        jobs_ext = current_app.extensions.get("traffix_jobs")
        if jobs_ext and jobs_ext.detector_factory:
            det_obj = jobs_ext.detector_factory(session)
            detector = getattr(det_obj, "predict", det_obj)
        created = extract_frames(current_app, session, method=method, interval_seconds=interval,
                                 timestamps=timestamps, detector=detector)
        audit("frames_extracted", "session", session.id, f"method={method} created={created}")
        flash(f"Extracted and pre-annotated {created} new frame(s). All AI boxes are marked Pending Review.", "success")
    except Exception as exc:
        flash(f"Frame extraction failed: {exc}", "danger")
    return redirect(url_for("annotations.index", session_id=session.id))


@bp.route("/frame/<int:frame_id>")
@admin_required
def review_frame(frame_id):
    frame = db.get_or_404(ExtractedFrame, frame_id)
    siblings = ExtractedFrame.query.filter_by(session_id=frame.session_id).order_by(
        ExtractedFrame.frame_number.asc()).all()
    ids = [f.id for f in siblings]
    idx = ids.index(frame.id) if frame.id in ids else 0
    prev_id = ids[idx - 1] if idx > 0 else None
    next_id = ids[idx + 1] if idx + 1 < len(ids) else None
    anns = frame.annotations.filter(Annotation.is_deleted.is_(False)).order_by(Annotation.id.asc()).all()
    history = AnnotationReview.query.filter_by(frame_id=frame.id).order_by(
        AnnotationReview.created_at.desc()).limit(30).all()
    return render_template("annotations/review.html", frame=frame, siblings=siblings, prev_id=prev_id,
                           next_id=next_id, annotations=[a.to_dict() for a in anns], history=history,
                           stats=_summary_stats(frame.session_id))


@bp.route("/frame/<int:frame_id>/image")
@admin_required
def frame_image(frame_id):
    frame = db.get_or_404(ExtractedFrame, frame_id)
    path = safe_join_storage(current_app.config["FRAMES_DIR"], frame.filename)
    return send_file(path, mimetype="image/jpeg")


@bp.route("/frame/<int:frame_id>/save", methods=["POST"])
@admin_required
def save_frame(frame_id):
    """Save human edits, box adjustments, additions, deletions, and review status."""
    frame = db.get_or_404(ExtractedFrame, frame_id)
    payload = request.get_json(silent=True) or {}
    items = payload.get("annotations", [])
    frame_status = payload.get("frame_status")

    existing = {a.id: a for a in frame.annotations.filter(Annotation.is_deleted.is_(False)).all()}
    seen_ids = set()
    w = float(frame.width or 1920)
    h = float(frame.height or 1080)

    for item in items:
        vclass = item.get("vehicle_class", "car")
        if vclass not in VEHICLE_CLASSES:
            vclass = "car"
        x1 = clamp(item.get("x1"), 0.0, w, 0.0)
        y1 = clamp(item.get("y1"), 0.0, h, 0.0)
        x2 = clamp(item.get("x2"), 0.0, w, w)
        y2 = clamp(item.get("y2"), 0.0, h, h)
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        st = item.get("status", "pending")
        if st not in ANNOTATION_STATES:
            st = "pending"

        aid = item.get("id")
        if aid and int(aid) in existing:
            ann = existing[int(aid)]
            seen_ids.add(ann.id)
            before = ann.to_dict()
            changed_geom = (abs(ann.x1 - x1) > 0.5 or abs(ann.y1 - y1) > 0.5 or
                            abs(ann.x2 - x2) > 0.5 or abs(ann.y2 - y2) > 0.5 or
                            ann.vehicle_class != vclass)
            changed_status = ann.status != st
            if changed_geom or changed_status:
                ann.vehicle_class = vclass
                ann.x1, ann.y1, ann.x2, ann.y2 = x1, y1, x2, y2
                ann.status = st
                if changed_geom:
                    ann.is_corrected = True
                ann.reviewed_by_id = current_user.id
                ann.reviewed_at = datetime.now()
                db.session.add(AnnotationReview(
                    annotation_id=ann.id, frame_id=frame.id, user_id=current_user.id,
                    action="corrected" if changed_geom else f"status_{st}",
                    before_json=json.dumps(before), after_json=json.dumps(ann.to_dict())))
        else:
            ann = Annotation(frame_id=frame.id, vehicle_class=vclass, x1=x1, y1=y1, x2=x2, y2=y2,
                             confidence=None, track_id=item.get("track_id"), source="human",
                             status=st if st != "pending" else "confirmed", is_corrected=True,
                             reviewed_by_id=current_user.id, reviewed_at=datetime.now())
            db.session.add(ann)
            db.session.flush()
            db.session.add(AnnotationReview(
                annotation_id=ann.id, frame_id=frame.id, user_id=current_user.id,
                action="added_box", before_json="{}", after_json=json.dumps(ann.to_dict())))

    # Soft-delete removed annotations
    for aid, ann in existing.items():
        if aid not in seen_ids:
            before = ann.to_dict()
            ann.is_deleted = True
            ann.reviewed_by_id = current_user.id
            ann.reviewed_at = datetime.now()
            db.session.add(AnnotationReview(
                annotation_id=ann.id, frame_id=frame.id, user_id=current_user.id,
                action="deleted_box", before_json=json.dumps(before), after_json="{}"))

    if frame_status in ANNOTATION_STATES:
        prev_fs = frame.review_status
        frame.review_status = frame_status
        frame.reviewed_by_id = current_user.id
        frame.reviewed_at = datetime.now()
        if frame_status == "confirmed":
            for a in frame.annotations.filter(Annotation.is_deleted.is_(False),
                                              Annotation.status == "pending"):
                a.status = "confirmed"
                a.reviewed_by_id = current_user.id
                a.reviewed_at = datetime.now()
        elif frame_status == "rejected":
            for a in frame.annotations.filter(Annotation.is_deleted.is_(False),
                                              Annotation.status == "pending"):
                a.status = "rejected"
                a.reviewed_by_id = current_user.id
                a.reviewed_at = datetime.now()
        if prev_fs != frame_status:
            db.session.add(AnnotationReview(
                annotation_id=None, frame_id=frame.id, user_id=current_user.id,
                action=f"frame_{frame_status}", before_json=json.dumps({"status": prev_fs}),
                after_json=json.dumps({"status": frame_status})))

    db.session.commit()
    audit("annotation_saved", "frame", frame.id, f"status={frame.review_status}")
    anns = frame.annotations.filter(Annotation.is_deleted.is_(False)).order_by(Annotation.id.asc()).all()
    return jsonify(ok=True, frame_status=frame.review_status, annotations=[a.to_dict() for a in anns],
                   stats=_summary_stats(frame.session_id))


@bp.route("/export")
@admin_required
def export_dataset():
    session_id = request.args.get("session_id", type=int)
    include_pending = request.args.get("include_pending") in ("1", "true", "on")
    if session_id:
        sessions = [db.get_or_404(AnalysisSession, session_id)]
    else:
        sessions = AnalysisSession.query.filter_by(source="traffix").order_by(AnalysisSession.id.asc()).all()
    data, stats = build_dataset_zip(current_app, sessions, include_pending=include_pending)
    audit("dataset_exported", "session", session_id, f"images={stats['images']} annotations={stats['annotations']}")
    suffix = f"session_{session_id}" if session_id else "all"
    return send_file(io.BytesIO(data), mimetype="application/zip", as_attachment=True,
                     download_name=f"traffix_dataset_{suffix}_{datetime.now():%Y%m%d_%H%M%S}.zip")
