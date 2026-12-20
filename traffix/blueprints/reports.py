"""Five Professional PDF Reports Center blueprint."""
import json
import os

from flask import Blueprint, current_app, flash, redirect, render_template, request, send_file, url_for
from flask_login import current_user

from ..extensions import db
from ..models import REPORT_TYPES, GeneratedReport, Road
from ..services import analytics as A
from ..services.reports import generate_report
from ..utils import admin_required, audit, safe_join_storage

bp = Blueprint("reports", __name__, url_prefix="/reports")


@bp.route("/")
@admin_required
def index():
    roads = Road.query.order_by(Road.name).all()
    history = GeneratedReport.query.order_by(GeneratedReport.created_at.desc()).limit(40).all()
    f = A.Filters.from_args(request.args)
    return render_template("reports/index.html", report_types=REPORT_TYPES, roads=roads, history=history,
                           f=f, s=A.summary(f))


@bp.route("/generate", methods=["POST"])
@admin_required
def generate():
    rtype = request.form.get("report_type", type=int)
    if rtype not in REPORT_TYPES:
        flash("Invalid report type selected.", "danger")
        return redirect(url_for("reports.index"))
    f = A.Filters(
        road_id=request.form.get("road_id", type=int) or None,
        start=A.parse_date(request.form.get("start")),
        end=A.parse_date(request.form.get("end")),
        approved_only=request.form.get("approved_only") in ("1", "true", "on"),
    )
    share_police = request.form.get("share_with_police") in ("1", "true", "on")
    filename, size = generate_report(rtype, f, current_app.config["REPORTS_DIR"])
    rec = GeneratedReport(report_type=rtype, title=REPORT_TYPES[rtype],
                          filters_json=json.dumps(f.as_dict()), filename=filename, file_size=size,
                          shared_with_police=share_police, generated_by_id=current_user.id)
    db.session.add(rec)
    db.session.commit()
    audit("report_generated", "report", rec.id, f"type={rtype} shared={share_police}")
    flash(f"Generated '{rec.title}'.", "success")
    if request.form.get("download_now") == "1":
        return redirect(url_for("reports.download", report_id=rec.id))
    return redirect(url_for("reports.index"))


@bp.route("/<int:report_id>/download")
@admin_required
def download(report_id):
    rep = db.get_or_404(GeneratedReport, report_id)
    path = safe_join_storage(current_app.config["REPORTS_DIR"], rep.filename)
    audit("report_downloaded", "report", rep.id)
    return send_file(path, mimetype="application/pdf", as_attachment=True, download_name=rep.filename)


@bp.route("/<int:report_id>/share", methods=["POST"])
@admin_required
def toggle_share(report_id):
    rep = db.get_or_404(GeneratedReport, report_id)
    rep.shared_with_police = not rep.shared_with_police
    db.session.commit()
    audit("report_share_toggled", "report", rep.id, f"shared={rep.shared_with_police}")
    flash(f"Report sharing with Police set to {'Shared' if rep.shared_with_police else 'Private'}.", "info")
    return redirect(url_for("reports.index"))


@bp.route("/<int:report_id>/delete", methods=["POST"])
@admin_required
def delete(report_id):
    rep = db.get_or_404(GeneratedReport, report_id)
    try:
        full = safe_join_storage(current_app.config["REPORTS_DIR"], rep.filename)
        if os.path.isfile(full):
            os.remove(full)
    except Exception:
        pass
    db.session.delete(rep)
    db.session.commit()
    audit("report_deleted", "report", report_id)
    flash("Report deleted.", "success")
    return redirect(url_for("reports.index"))
