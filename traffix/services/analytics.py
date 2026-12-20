"""Traffic analytics aggregations. Every number is computed from stored analysis records.

Only completed sessions flagged ``include_in_analytics`` are used (legacy imported rows are
excluded). Time analysis uses the ORIGINAL recording date/time, never processing time.
"""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

from sqlalchemy import func

from ..extensions import db
from ..models import (VEHICLE_CLASSES, AnalysisSession, Annotation, Road, TrafficStatistic)
from ..utils import PERIOD_NAMES, parse_date


@dataclass
class Filters:
    road_id: Optional[int] = None
    start: Optional[date] = None
    end: Optional[date] = None
    approved_only: bool = False

    @classmethod
    def from_args(cls, args, approved_only=None):
        road = args.get("road_id", type=int) if hasattr(args, "get") else None
        appr = approved_only if approved_only is not None else args.get("approved_only") in ("1", "true", "on")
        return cls(road_id=road or None, start=parse_date(args.get("start")), end=parse_date(args.get("end")),
                   approved_only=bool(appr))

    def as_dict(self):
        return {"road_id": self.road_id, "start": self.start.isoformat() if self.start else "",
                "end": self.end.isoformat() if self.end else "", "approved_only": self.approved_only}

    def describe(self):
        road = db.session.get(Road, self.road_id).name if self.road_id and db.session.get(Road, self.road_id) else "All roads"
        rng = f"{self.start or 'earliest'} to {self.end or 'latest'}"
        return f"Road: {road} | Recording dates: {rng} | {'Approved results only' if self.approved_only else 'All completed analyses'}"


def session_query(f: Filters):
    q = AnalysisSession.query.filter(AnalysisSession.status == "completed",
                                     AnalysisSession.include_in_analytics.is_(True))
    if f.road_id:
        q = q.filter(AnalysisSession.road_id == f.road_id)
    if f.start:
        q = q.filter(AnalysisSession.recording_date >= f.start)
    if f.end:
        q = q.filter(AnalysisSession.recording_date <= f.end)
    if f.approved_only:
        q = q.filter(AnalysisSession.review_status == "approved")
    return q


def stats_query(f: Filters):
    return TrafficStatistic.query.join(AnalysisSession, TrafficStatistic.session_id == AnalysisSession.id).filter(
        AnalysisSession.id.in_(session_query(f).with_entities(AnalysisSession.id)))


def _class_totals(sessions):
    t = {c: 0 for c in VEHICLE_CLASSES}
    for s in sessions:
        for c, v in s.counts.items():
            t[c] += v
    return t


def summary(f: Filters):
    sessions = session_query(f).all()
    totals = _class_totals(sessions)
    total = sum(totals.values())
    high_roads = {s.road_id for s in sessions if s.density_level == "High"}
    pending = Annotation.query.filter(Annotation.status == "pending", Annotation.is_deleted.is_(False)).count()
    observed_min = sum((s.video.duration_seconds if s.video else 0) or 0 for s in sessions) / 60.0
    return {"total": total, "classes": totals,
            "percent": {c: round(v * 100.0 / total, 1) if total else 0 for c, v in totals.items()},
            "sessions": len(sessions),
            "roads_monitored": Road.query.filter_by(status="active").count(),
            "roads_with_data": len({s.road_id for s in sessions}),
            "high_density_roads": len(high_roads),
            "pending_annotations": pending,
            "observed_minutes": round(observed_min, 1),
            "top_class": max(totals, key=totals.get) if total else None}


def by_road(f: Filters):
    rows = OrderedDict()
    for s in session_query(f).order_by(AnalysisSession.recording_date):
        r = rows.setdefault(s.road_id, {"road_id": s.road_id, "road": s.road.name, "location": s.road.location,
                                        "low": s.road.low_threshold, "high": s.road.high_threshold,
                                        "sessions": 0, "total": 0, "observed_sec": 0.0,
                                        "density": {"Low": 0, "Medium": 0, "High": 0}, "latest_density": None,
                                        **{c: 0 for c in VEHICLE_CLASSES}})
        r["sessions"] += 1
        r["total"] += s.total_vehicles or 0
        for c, v in s.counts.items():
            r[c] += v
        r["observed_sec"] += (s.video.duration_seconds if s.video else 0) or 0
        if s.density_level:
            r["density"][s.density_level] += 1
            r["latest_density"] = s.density_level
    for r in rows.values():
        r["flow_per_min"] = round(r["total"] / (r["observed_sec"] / 60.0), 2) if r["observed_sec"] else 0
    return sorted(rows.values(), key=lambda x: x["total"], reverse=True)


def hourly(f: Filters):
    """Hourly volume — ONLY from sessions with a verified recording start time."""
    counts = [0] * 24
    observed = [0.0] * 24
    by_class = {c: [0] * 24 for c in VEHICLE_CLASSES}
    for st in stats_query(f).filter(TrafficStatistic.time_source == "recording",
                                    TrafficStatistic.hour.isnot(None)):
        counts[st.hour] += st.total_count
        observed[st.hour] += st.observed_seconds or 0
        for c in VEHICLE_CLASSES:
            by_class[c][st.hour] += getattr(st, f"{c}_count")
    rate = [round(counts[h] / (observed[h] / 3600.0), 1) if observed[h] else None for h in range(24)]
    obs_hours = [h for h in range(24) if observed[h] > 0]
    peak = max(obs_hours, key=lambda h: counts[h]) if obs_hours else None
    low = min(obs_hours, key=lambda h: counts[h]) if obs_hours else None
    return {"labels": [f"{h:02d}:00" for h in range(24)], "counts": counts, "observed_minutes":
            [round(o / 60, 1) for o in observed], "rate_per_hour": rate, "by_class": by_class,
            "peak_hour": peak, "low_hour": low, "has_data": bool(obs_hours)}


def periods(f: Filters):
    out = {p: {"verified": 0, "manual": 0, "sessions": set()} for p in PERIOD_NAMES}
    for st in stats_query(f):
        if st.time_period in out:
            out[st.time_period]["verified" if st.time_source == "recording" else "manual"] += st.total_count
            out[st.time_period]["sessions"].add(st.session_id)
    result = []
    for p in PERIOD_NAMES:
        d = out[p]
        result.append({"period": p, "verified": d["verified"], "manual": d["manual"],
                       "total": d["verified"] + d["manual"], "sessions": len(d["sessions"])})
    return result


def _bucketed(f: Filters, keyfn, labelfn):
    agg = OrderedDict()
    for s in session_query(f).filter(AnalysisSession.recording_date.isnot(None)).order_by(
            AnalysisSession.recording_date):
        k = keyfn(s.recording_date)
        r = agg.setdefault(k, {"label": labelfn(s.recording_date), "total": 0, "sessions": 0,
                               **{c: 0 for c in VEHICLE_CLASSES}})
        r["total"] += s.total_vehicles or 0
        r["sessions"] += 1
        for c, v in s.counts.items():
            r[c] += v
    rows = list(agg.values())
    prev = None
    for r in rows:
        r["change"] = None if prev in (None, 0) else round((r["total"] - prev) * 100.0 / prev, 1)
        prev = r["total"]
    return rows


def daily(f):
    return _bucketed(f, lambda d: d, lambda d: d.strftime("%d %b %Y"))


def weekly(f):
    return _bucketed(f, lambda d: d.isocalendar()[:2],
                     lambda d: f"Wk {d.isocalendar()[1]} ({(d - timedelta(days=d.weekday())):%d %b %Y})")


def monthly(f):
    return _bucketed(f, lambda d: (d.year, d.month), lambda d: d.strftime("%b %Y"))


def density_distribution(f):
    d = {"Low": 0, "Medium": 0, "High": 0}
    for s in session_query(f):
        if s.density_level in d:
            d[s.density_level] += 1
    return d


def congestion_periods(f):
    """Sessions/hours classified High by road thresholds — potential congestion windows."""
    out = []
    for s in session_query(f).filter(AnalysisSession.density_level == "High").order_by(
            AnalysisSession.recording_date.desc()):
        out.append({"session": s.name, "road": s.road.name, "recording": s.recording_label,
                    "period": s.time_period, "time_source": s.time_source, "total": s.total_vehicles,
                    "flow": s.flow_per_minute, "high": s.road.high_threshold})
    return out


def activity_timeline(days=30):
    """Analysis activity (by creation/processing date — operational, not traffic data)."""
    start = date.today() - timedelta(days=days - 1)
    rows = db.session.query(func.date(AnalysisSession.created_at), AnalysisSession.status, func.count()).filter(
        AnalysisSession.created_at >= start).group_by(func.date(AnalysisSession.created_at),
                                                       AnalysisSession.status).all()
    labels = [(start + timedelta(days=i)) for i in range(days)]
    series = defaultdict(lambda: [0] * days)
    for d, status, n in rows:
        d = parse_date(str(d))
        if d:
            idx = (d - start).days
            if 0 <= idx < days:
                series[status][idx] += n
    return {"labels": [d.strftime("%d %b") for d in labels],
            "completed": series["completed"], "failed": series["failed"],
            "other": [series["ready"][i] + series["queued"][i] + series["processing"][i] + series["cancelled"][i]
                      for i in range(days)]}


def full_payload(f: Filters):
    return {"summary": summary(f), "roads": by_road(f), "hourly": hourly(f), "periods": periods(f),
            "daily": daily(f), "weekly": weekly(f), "monthly": monthly(f),
            "density": density_distribution(f), "filters": f.as_dict()}
