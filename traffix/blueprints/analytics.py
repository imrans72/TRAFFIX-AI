"""Advanced Traffic Analytics Command Center blueprint."""
from flask import Blueprint, jsonify, render_template, request

from ..models import Road
from ..services import analytics as A
from ..utils import admin_required

bp = Blueprint("analytics", __name__, url_prefix="/analytics")


@bp.route("/")
@admin_required
def index():
    f = A.Filters.from_args(request.args)
    roads = Road.query.order_by(Road.name).all()
    payload = A.full_payload(f)
    congestion = A.congestion_periods(f)
    return render_template("analytics/index.html", f=f, roads=roads, data=payload, congestion=congestion)


@bp.route("/api")
@admin_required
def api_data():
    f = A.Filters.from_args(request.args)
    payload = A.full_payload(f)
    payload["congestion"] = A.congestion_periods(f)
    return jsonify(payload)
