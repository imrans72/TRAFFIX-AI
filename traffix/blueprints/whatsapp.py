"""Admin WhatsApp Notification Settings, Recipient Management & Connection Testing blueprint.

Strictly enforces @admin_required on every endpoint. Never exposes WhatsApp LocalAuth session files
or authentication tokens to the browser.
"""
from flask import Blueprint, current_app, flash, jsonify, redirect, request, session, url_for
from flask_login import current_user
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from ..extensions import db
from ..models import WhatsAppAlertLog, WhatsAppRecipient, set_setting
from ..services.whatsapp import (get_whatsapp_status, send_test_whatsapp_message,
                                 validate_international_phone)
from ..utils import admin_required, audit, clamp

bp = Blueprint("whatsapp", __name__, url_prefix="/admin/whatsapp")


def _redirect_admin():
    return redirect(url_for("dashboard.admin_dashboard") + "#whatsappSettingsSection")


def _wa_flash(message: str, category: str = "info", form_data: dict = None):
    """Flash a message and mirror it into session so it is rendered directly inside #whatsappSettingsSection."""
    flash(message, category)
    session["wa_feedback"] = {"category": category, "message": message}
    if form_data is not None:
        session["wa_form_data"] = form_data
    else:
        session.pop("wa_form_data", None)


@bp.route("/status")
@admin_required
def status():
    st = get_whatsapp_status(current_app, timeout=3.0)
    return jsonify(st)


@bp.route("/settings", methods=["POST"])
@admin_required
def update_settings():
    enabled = "1" if request.form.get("whatsapp_alerts_enabled") in ("1", "on", "true") else "0"
    cooldown = int(clamp(request.form.get("whatsapp_alert_cooldown_seconds"), 15, 3600, 180))
    max_retries = int(clamp(request.form.get("whatsapp_max_retries"), 0, 5, 2))
    try:
        set_setting("whatsapp_alerts_enabled", enabled)
        set_setting("whatsapp_alert_cooldown_seconds", cooldown)
        set_setting("whatsapp_max_retries", max_retries)
        db.session.commit()
    except SQLAlchemyError as exc:
        db.session.rollback()
        current_app.logger.exception("Failed to save WhatsApp settings")
        _wa_flash(f"Database error while saving WhatsApp settings: {exc}", "danger")
        return _redirect_admin()
    audit("whatsapp_settings_updated", "settings", None, f"enabled={enabled} cooldown={cooldown}s retries={max_retries}")
    _wa_flash(
        f"WhatsApp alerts {'ENABLED' if enabled == '1' else 'DISABLED'} (cooldown: {cooldown}s, max retries: {max_retries}).",
        "success",
    )
    return _redirect_admin()


@bp.route("/recipients/add", methods=["POST"])
@admin_required
def add_recipient():
    name = (request.form.get("name") or "").strip()[:120]
    station = (request.form.get("station") or "").strip()[:120]
    raw_phone = (request.form.get("phone_number") or "").strip()
    submitted = {"name": name, "phone_number": raw_phone, "station": station}

    if not name:
        _wa_flash("Officer or station name is required.", "danger", form_data=submitted)
        return _redirect_admin()
    try:
        phone = validate_international_phone(raw_phone)
    except ValueError as exc:
        _wa_flash(str(exc), "danger", form_data=submitted)
        return _redirect_admin()

    existing = WhatsAppRecipient.query.filter_by(phone_number=phone).first()
    if existing:
        _wa_flash(
            f"WhatsApp number {existing.masked_phone} is already registered under '{existing.name}'.",
            "warning",
            form_data=submitted,
        )
        return _redirect_admin()

    rec = WhatsAppRecipient(
        name=name,
        phone_number=phone,
        station=station or None,
        is_active=request.form.get("is_active") in ("1", "on", "true", None),
        created_by_id=current_user.id,
    )
    try:
        db.session.add(rec)
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        _wa_flash("That police WhatsApp number is already configured.", "warning", form_data=submitted)
        return _redirect_admin()
    except SQLAlchemyError as exc:
        db.session.rollback()
        current_app.logger.exception("Failed to add WhatsApp police recipient")
        _wa_flash(f"Database error while adding police WhatsApp recipient: {exc}", "danger", form_data=submitted)
        return _redirect_admin()

    audit("whatsapp_recipient_added", "whatsapp_recipient", rec.id, f"{rec.name} ({rec.masked_phone})")
    _wa_flash(f"Added authorized police WhatsApp recipient '{rec.name}' ({rec.masked_phone}).", "success")
    return _redirect_admin()


@bp.route("/recipients/<int:recipient_id>/edit", methods=["POST"])
@admin_required
def edit_recipient(recipient_id):
    rec = db.get_or_404(WhatsAppRecipient, recipient_id)
    name = (request.form.get("name") or "").strip()[:120]
    station = (request.form.get("station") or "").strip()[:120]
    raw_phone = (request.form.get("phone_number") or "").strip()
    if not name:
        _wa_flash("Officer or station name is required.", "danger")
        return _redirect_admin()
    try:
        phone = validate_international_phone(raw_phone)
    except ValueError as exc:
        _wa_flash(str(exc), "danger")
        return _redirect_admin()

    dup = WhatsAppRecipient.query.filter(
        WhatsAppRecipient.phone_number == phone,
        WhatsAppRecipient.id != rec.id,
    ).first()
    if dup:
        _wa_flash(f"Another recipient ('{dup.name}') already uses that WhatsApp phone number.", "warning")
        return _redirect_admin()

    rec.name = name
    rec.phone_number = phone
    rec.station = station or None
    rec.is_active = request.form.get("is_active") in ("1", "on", "true")
    try:
        db.session.commit()
    except SQLAlchemyError as exc:
        db.session.rollback()
        current_app.logger.exception("Failed to update WhatsApp police recipient id=%s", recipient_id)
        _wa_flash(f"Database error while updating police WhatsApp recipient: {exc}", "danger")
        return _redirect_admin()
    audit("whatsapp_recipient_updated", "whatsapp_recipient", rec.id, f"{rec.name} ({rec.masked_phone}) active={rec.is_active}")
    _wa_flash(f"Updated police WhatsApp recipient '{rec.name}'.", "success")
    return _redirect_admin()


@bp.route("/recipients/<int:recipient_id>/delete", methods=["POST"])
@admin_required
def delete_recipient(recipient_id):
    rec = db.get_or_404(WhatsAppRecipient, recipient_id)
    label = f"{rec.name} ({rec.masked_phone})"
    try:
        # Preserve historical alert logs while detaching FK reference cleanly
        WhatsAppAlertLog.query.filter_by(recipient_id=rec.id).update({"recipient_id": None})
        db.session.delete(rec)
        db.session.commit()
    except SQLAlchemyError as exc:
        db.session.rollback()
        current_app.logger.exception("Failed to delete WhatsApp police recipient id=%s", recipient_id)
        _wa_flash(f"Database error while deleting police WhatsApp recipient: {exc}", "danger")
        return _redirect_admin()
    audit("whatsapp_recipient_deleted", "whatsapp_recipient", recipient_id, label)
    _wa_flash(f"Removed police WhatsApp recipient {label}.", "info")
    return _redirect_admin()


@bp.route("/test-connection", methods=["POST"])
@admin_required
def test_connection():
    st = get_whatsapp_status(current_app, timeout=4.0)
    is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest" or request.is_json
    if is_ajax:
        return jsonify(st)
    if st["connected"]:
        _wa_flash("WhatsApp service is CONNECTED and ready to dispatch alerts.", "success")
    elif st["status"] == "INITIALIZING":
        _wa_flash("WhatsApp service is INITIALIZING. Please wait a moment and test again.", "info")
    else:
        _wa_flash(st.get("last_error") or "WhatsApp service is currently DISCONNECTED.", "warning")
    return _redirect_admin()


@bp.route("/test-message", methods=["POST"])
@admin_required
def test_message():
    rec_id = request.form.get("recipient_id", type=int)
    custom_phone = (request.form.get("custom_phone") or "").strip()
    rec = db.session.get(WhatsAppRecipient, rec_id) if rec_id else None

    if rec is not None:
        target_phone = rec.phone_number
        target_name = rec.name
        target_rec_id = rec.id
    elif custom_phone:
        target_phone = custom_phone
        target_name = "Manual Test Number"
        target_rec_id = None
    else:
        _wa_flash("Select a configured police recipient or enter an international phone number to test.", "warning")
        return _redirect_admin()

    try:
        ok, entry, msg = send_test_whatsapp_message(
            current_app, target_phone, recipient_name=target_name, recipient_id=target_rec_id
        )
    except ValueError as exc:
        _wa_flash(str(exc), "danger")
        return _redirect_admin()

    audit("whatsapp_test_message", "whatsapp_alert_log", entry.id, f"ok={ok} status={entry.status} to={entry.masked_phone}")
    _wa_flash(f"WhatsApp Test ({entry.masked_phone}): {msg}", "success" if ok else "danger")
    return _redirect_admin()
