from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user
from flask_wtf import FlaskForm
from wtforms import FloatField, IntegerField, SelectField, StringField, TextAreaField
from wtforms.validators import DataRequired, Length, NumberRange, Optional, ValidationError

from ..extensions import db
from ..models import AnalysisSession, Road, TrafficNotice, get_setting
from ..services import analytics as A
from ..utils import admin_required, audit

bp = Blueprint("roads", __name__, url_prefix="/roads")

CATEGORIES = ["Highway", "Expressway", "Urban Arterial", "Collector Road", "Local Street", "Commercial",
              "Residential", "Ring Road", "Bridge / Flyover", "Intersection Approach", "Other"]
DIRECTIONS = ["", "Northbound", "Southbound", "Eastbound", "Westbound", "Bidirectional", "Inbound", "Outbound"]


class RoadForm(FlaskForm):
    name = StringField("Road name", validators=[DataRequired(), Length(max=150)])
    location = StringField("Location / area", validators=[DataRequired(), Length(max=200)])
    category = SelectField("Road category", choices=[(c, c) for c in CATEGORIES])
    direction = SelectField("Direction", choices=[(d, d or "Not specified") for d in DIRECTIONS])
    lanes = IntegerField("Number of lanes", validators=[Optional(), NumberRange(min=1, max=20)])
    description = TextAreaField("Description", validators=[Optional(), Length(max=2000)])
    low_threshold = FloatField("Low-density threshold (vehicles/min)", validators=[DataRequired(),
                                                                                    NumberRange(min=0.1, max=1000)])
    high_threshold = FloatField("High-density threshold (vehicles/min)", validators=[DataRequired(),
                                                                                      NumberRange(min=0.2, max=2000)])
    critical_threshold = FloatField("Critical-alert threshold (vehicles/min, optional)",
                                    validators=[Optional(), NumberRange(min=0.5, max=5000)])
    status = SelectField("Status", choices=[("active", "Active"), ("inactive", "Inactive")])

    def validate_high_threshold(self, field):
        if self.low_threshold.data is not None and field.data <= self.low_threshold.data:
            raise ValidationError("High threshold must be greater than the low threshold.")

    def validate_critical_threshold(self, field):
        if field.data is not None and self.high_threshold.data is not None and field.data <= self.high_threshold.data:
            raise ValidationError("Critical threshold must be greater than the high threshold.")


@bp.route("/")
@admin_required
def index():
    q = Road.query
    term = request.args.get("q", "").strip()
    if term:
        like = f"%{term}%"
        q = q.filter(db.or_(Road.name.ilike(like), Road.location.ilike(like), Road.description.ilike(like)))
    if request.args.get("category"):
        q = q.filter(Road.category == request.args["category"])
    if request.args.get("status"):
        q = q.filter(Road.status == request.args["status"])
    roads = q.order_by(Road.name).all()
    stats = {r["road_id"]: r for r in A.by_road(A.Filters())}
    session_counts = dict(db.session.query(AnalysisSession.road_id, db.func.count()).group_by(
        AnalysisSession.road_id).all())
    return render_template("roads/index.html", roads=roads, stats=stats, session_counts=session_counts,
                           categories=CATEGORIES, term=term)


@bp.route("/new", methods=["GET", "POST"])
@admin_required
def create():
    form = RoadForm()
    if request.method == "GET":
        form.low_threshold.data = float(get_setting("default_low_threshold", 10))
        form.high_threshold.data = float(get_setting("default_high_threshold", 30))
    if form.validate_on_submit():
        road = Road(created_by_id=current_user.id)
        form.populate_obj(road)
        road.direction = road.direction or None
        db.session.add(road)
        db.session.commit()
        audit("road_created", "road", road.id, road.name)
        flash(f"Road '{road.name}' added.", "success")
        return redirect(url_for("roads.detail", road_id=road.id))
    return render_template("roads/form.html", form=form, road=None)


@bp.route("/<int:road_id>/edit", methods=["GET", "POST"])
@admin_required
def edit(road_id):
    road = db.get_or_404(Road, road_id)
    form = RoadForm(obj=road)
    if form.validate_on_submit():
        form.populate_obj(road)
        road.direction = road.direction or None
        db.session.commit()
        audit("road_updated", "road", road.id, road.name)
        flash("Road updated. Density thresholds apply to future analyses.", "success")
        return redirect(url_for("roads.detail", road_id=road.id))
    return render_template("roads/form.html", form=form, road=road)


@bp.route("/<int:road_id>")
@admin_required
def detail(road_id):
    road = db.get_or_404(Road, road_id)
    f = A.Filters(road_id=road.id)
    sessions = AnalysisSession.query.filter_by(road_id=road.id).order_by(AnalysisSession.recording_date.desc(),
                                                                          AnalysisSession.id.desc()).all()
    return render_template("roads/detail.html", road=road, sessions=sessions, s=A.summary(f),
                           daily=A.daily(f), density=A.density_distribution(f), hourly=A.hourly(f))


@bp.route("/<int:road_id>/toggle", methods=["POST"])
@admin_required
def toggle(road_id):
    road = db.get_or_404(Road, road_id)
    road.status = "inactive" if road.status == "active" else "active"
    db.session.commit()
    audit("road_status", "road", road.id, road.status)
    flash(f"Road '{road.name}' is now {road.status}.", "info")
    return redirect(request.referrer or url_for("roads.index"))


@bp.route("/<int:road_id>/delete", methods=["POST"])
@admin_required
def delete(road_id):
    road = db.get_or_404(Road, road_id)
    if AnalysisSession.query.filter_by(road_id=road.id).count() or TrafficNotice.query.filter_by(road_id=road.id).count():
        flash("This road has analysis history or notices and cannot be deleted. It has been deactivated instead.",
              "warning")
        road.status = "inactive"
        db.session.commit()
        audit("road_deactivated", "road", road.id, "delete blocked: has history")
        return redirect(url_for("roads.detail", road_id=road.id))
    name = road.name
    db.session.delete(road)
    db.session.commit()
    audit("road_deleted", "road", road_id, name)
    flash(f"Road '{name}' deleted.", "success")
    return redirect(url_for("roads.index"))


@bp.route("/compare")
@admin_required
def compare():
    ids = [int(i) for i in request.args.getlist("road") if i.isdigit()][:6]
    roads = Road.query.order_by(Road.name).all()
    rows = []
    for rid in ids:
        f = A.Filters(road_id=rid, start=A.parse_date(request.args.get("start")),
                      end=A.parse_date(request.args.get("end")))
        road = db.session.get(Road, rid)
        if road:
            rows.append({"road": road, "summary": A.summary(f), "daily": A.daily(f),
                         "density": A.density_distribution(f)})
    return render_template("roads/compare.html", roads=roads, rows=rows, selected=ids)
