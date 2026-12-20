"""Automatic Traffic Density History & Real-Time Police Alert service.

* Never invents GPS coordinates: uses registered camera coordinates or None ("Location Not Available").
* Deduplicates alerts for the same ongoing high-density episode.
* Emits real-time Flask-SocketIO events to 'police' and 'admin' rooms.
"""
import logging
from datetime import datetime, timedelta

from ..extensions import db, socketio
from ..models import (Camera, DensityHistory, Road, TrafficAlert)
from ..utils import classify_density, classify_priority
from .whatsapp import trigger_whatsapp_traffic_alert

log = logging.getLogger("traffix.alerts")


def emit_alert_event(event_name, payload):
    """Safely emit a SocketIO event to police and admin rooms (no-op if no clients connected)."""
    try:
        socketio.emit(event_name, payload, room="police")
        socketio.emit(event_name, payload, room="admin")
    except Exception:
        log.debug("SocketIO emit skipped for %s", event_name, exc_info=True)


def emit_camera_telemetry(payload):
    """Safely emit live camera telemetry to connected admin clients."""
    try:
        socketio.emit("camera_telemetry", payload, room="admin")
    except Exception:
        log.debug("SocketIO camera_telemetry skipped", exc_info=True)


def evaluate_live_density_and_alerts(
    *,
    camera: Camera,
    road: Road,
    live_session_id: int,
    flow_per_minute: float,
    counts: dict,
    total_vehicles: int,
    active_recording_id=None,
    record_history_snapshot=False,
):
    """Evaluate current density for an active camera, update DensityHistory episodes, and trigger deduplicated alerts.

    Returns ``(density_level, priority, created_or_active_alert)``.
    """
    now_dt = datetime.now()
    density = classify_density(flow_per_minute, road.low_threshold, road.high_threshold) or "Low"
    priority = classify_priority(flow_per_minute, road.low_threshold, road.high_threshold, road.critical_threshold)

    active_episode = DensityHistory.query.filter_by(
        camera_id=camera.id, is_active_episode=True
    ).order_by(DensityHistory.id.desc()).first()

    ongoing_alert = TrafficAlert.query.filter_by(
        camera_id=camera.id, is_ongoing_episode=True
    ).order_by(TrafficAlert.id.desc()).first()

    created_alert = None

    if density == "High":
        if active_episode is None:
            active_episode = DensityHistory(
                road_id=road.id,
                camera_id=camera.id,
                session_id=live_session_id,
                density_level="High",
                flow_per_minute=round(flow_per_minute, 2),
                total_vehicles=total_vehicles,
                car_count=counts.get("car", 0),
                motorcycle_count=counts.get("motorcycle", 0),
                bus_count=counts.get("bus", 0),
                truck_count=counts.get("truck", 0),
                high_density_started_at=now_dt,
                is_active_episode=True,
                recorded_at=now_dt,
            )
            db.session.add(active_episode)
        else:
            active_episode.flow_per_minute = max(active_episode.flow_per_minute or 0.0, round(flow_per_minute, 2))
            active_episode.total_vehicles = total_vehicles
            active_episode.car_count = counts.get("car", 0)
            active_episode.motorcycle_count = counts.get("motorcycle", 0)
            active_episode.bus_count = counts.get("bus", 0)
            active_episode.truck_count = counts.get("truck", 0)
            active_episode.recorded_at = now_dt

        # Deduplication: do not generate repeated alerts for the same ongoing high-density event.
        if ongoing_alert is None:
            cooldown = int(camera.alert_cooldown_seconds or 180)
            recent_cutoff = now_dt - timedelta(seconds=cooldown)
            recent_alert = TrafficAlert.query.filter(
                TrafficAlert.camera_id == camera.id,
                TrafficAlert.created_at >= recent_cutoff,
                TrafficAlert.status != "resolved",
            ).order_by(TrafficAlert.id.desc()).first()

            if recent_alert is None:
                alert = TrafficAlert(
                    road_id=road.id,
                    camera_id=camera.id,
                    live_session_id=live_session_id,
                    recording_id=active_recording_id,
                    source_type="live_camera",
                    road_name=road.name,
                    road_location=camera.location_name or road.location,
                    camera_code_snapshot=camera.camera_code,
                    latitude=camera.latitude,
                    longitude=camera.longitude,
                    density_level="High",
                    priority=priority if priority in ("high", "critical") else "high",
                    flow_per_minute=round(flow_per_minute, 2),
                    total_vehicles=total_vehicles,
                    car_count=counts.get("car", 0),
                    motorcycle_count=counts.get("motorcycle", 0),
                    bus_count=counts.get("bus", 0),
                    truck_count=counts.get("truck", 0),
                    status="active",
                    is_ongoing_episode=True,
                    high_density_started_at=active_episode.high_density_started_at or now_dt,
                )
                db.session.add(alert)
                db.session.flush()
                alert.alert_code = f"TX-ALT-{now_dt:%Y%m%d}-{alert.id:04d}"
                db.session.commit()
                created_alert = alert
                emit_alert_event("new_traffic_alert", alert.to_dict())
                try:
                    trigger_whatsapp_traffic_alert(alert)
                except Exception:
                    log.exception("WhatsApp trigger failed for live alert %s", alert.alert_code)
            else:
                ongoing_alert = recent_alert
                ongoing_alert.is_ongoing_episode = True
                escalated_to_critical = False
                if priority == "critical" and ongoing_alert.priority != "critical":
                    ongoing_alert.priority = "critical"
                    escalated_to_critical = True
                if total_vehicles > (ongoing_alert.total_vehicles or 0):
                    ongoing_alert.total_vehicles = total_vehicles
                    ongoing_alert.car_count = counts.get("car", 0)
                    ongoing_alert.motorcycle_count = counts.get("motorcycle", 0)
                    ongoing_alert.bus_count = counts.get("bus", 0)
                    ongoing_alert.truck_count = counts.get("truck", 0)
                    ongoing_alert.flow_per_minute = max(ongoing_alert.flow_per_minute or 0.0, round(flow_per_minute, 2))
                if active_recording_id and not ongoing_alert.recording_id:
                    ongoing_alert.recording_id = active_recording_id
                db.session.commit()
                if escalated_to_critical:
                    emit_alert_event("alert_updated", ongoing_alert.to_dict())
                    try:
                        trigger_whatsapp_traffic_alert(ongoing_alert, escalated_to_critical=True)
                    except Exception:
                        log.exception("WhatsApp escalation trigger failed for alert %s", ongoing_alert.alert_code)
        else:
            # Update ongoing alert with latest vehicle counts / escalation to critical if reached
            changed = False
            escalated_to_critical = False
            if priority == "critical" and ongoing_alert.priority != "critical":
                ongoing_alert.priority = "critical"
                changed = True
                escalated_to_critical = True
            if total_vehicles > (ongoing_alert.total_vehicles or 0):
                ongoing_alert.total_vehicles = total_vehicles
                ongoing_alert.car_count = counts.get("car", 0)
                ongoing_alert.motorcycle_count = counts.get("motorcycle", 0)
                ongoing_alert.bus_count = counts.get("bus", 0)
                ongoing_alert.truck_count = counts.get("truck", 0)
                ongoing_alert.flow_per_minute = max(ongoing_alert.flow_per_minute or 0.0, round(flow_per_minute, 2))
                changed = True
            if active_recording_id and not ongoing_alert.recording_id:
                ongoing_alert.recording_id = active_recording_id
                changed = True
            if changed:
                db.session.commit()
                emit_alert_event("alert_updated", ongoing_alert.to_dict())
                if escalated_to_critical:
                    try:
                        trigger_whatsapp_traffic_alert(ongoing_alert, escalated_to_critical=True)
                    except Exception:
                        log.exception("WhatsApp escalation trigger failed for alert %s", ongoing_alert.alert_code)
    else:
        # Traffic density returned to normal (Low or Medium): close active episode cleanly.
        closed = False
        if active_episode is not None:
            active_episode.is_active_episode = False
            active_episode.normalized_at = now_dt
            closed = True
        if ongoing_alert is not None:
            ongoing_alert.is_ongoing_episode = False
            ongoing_alert.normalized_at = now_dt
            closed = True
        if record_history_snapshot:
            db.session.add(DensityHistory(
                road_id=road.id,
                camera_id=camera.id,
                session_id=live_session_id,
                density_level=density,
                flow_per_minute=round(flow_per_minute, 2),
                total_vehicles=total_vehicles,
                car_count=counts.get("car", 0),
                motorcycle_count=counts.get("motorcycle", 0),
                bus_count=counts.get("bus", 0),
                truck_count=counts.get("truck", 0),
                is_active_episode=False,
                recorded_at=now_dt,
            ))
            closed = True
        if closed:
            db.session.commit()

    return density, priority, (created_alert or ongoing_alert)


def record_uploaded_density_and_alert(session, road):
    """Record DensityHistory for a completed uploaded-video analysis and emit an alert if HIGH/CRITICAL."""
    if not session or not road:
        return None
    now_dt = datetime.now()
    density = session.density_level or "Low"
    flow = float(session.flow_per_minute or 0.0)
    priority = classify_priority(flow, road.low_threshold, road.high_threshold, road.critical_threshold)

    db.session.add(DensityHistory(
        road_id=road.id,
        camera_id=None,
        analysis_session_id=session.id,
        density_level=density,
        flow_per_minute=round(flow, 2),
        total_vehicles=session.total_vehicles or 0,
        car_count=session.car_count or 0,
        motorcycle_count=session.motorcycle_count or 0,
        bus_count=session.bus_count or 0,
        truck_count=session.truck_count or 0,
        high_density_started_at=now_dt if density == "High" else None,
        is_active_episode=False,
        recorded_at=now_dt,
    ))

    alert = None
    if density == "High":
        # Check if an active camera registered on this road has GPS coordinates; do not invent otherwise.
        cam = Camera.query.filter_by(road_id=road.id, is_active=True).filter(
            Camera.latitude.isnot(None), Camera.longitude.isnot(None)
        ).first()
        alert = TrafficAlert(
            road_id=road.id,
            camera_id=cam.id if cam else None,
            analysis_session_id=session.id,
            source_type="uploaded_video",
            road_name=road.name,
            road_location=road.location,
            camera_code_snapshot=cam.camera_code if cam else f"UPLOAD-{session.id}",
            latitude=cam.latitude if cam else None,
            longitude=cam.longitude if cam else None,
            density_level="High",
            priority=priority if priority in ("high", "critical") else "high",
            flow_per_minute=round(flow, 2),
            total_vehicles=session.total_vehicles or 0,
            car_count=session.car_count or 0,
            motorcycle_count=session.motorcycle_count or 0,
            bus_count=session.bus_count or 0,
            truck_count=session.truck_count or 0,
            status="active",
            is_ongoing_episode=False,
            high_density_started_at=now_dt,
            evidence_video_path=session.processed_video,
            evidence_video_type="analysis_session" if session.processed_video else None,
        )
        db.session.add(alert)
        db.session.flush()
        alert.alert_code = f"TX-ALT-{now_dt:%Y%m%d}-{alert.id:04d}"
    db.session.commit()
    if alert is not None:
        emit_alert_event("new_traffic_alert", alert.to_dict())
        try:
            trigger_whatsapp_traffic_alert(alert)
        except Exception:
            log.exception("WhatsApp trigger failed for uploaded-video alert %s", alert.alert_code)
    return alert
