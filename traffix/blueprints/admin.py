"""Admin management: Police accounts, System Settings, Audit Logs, Legacy Import."""
from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user

from ..extensions import db
from ..models import DEFAULT_SETTINGS, ROLE_POLICE, AuditLog, Setting, User, get_setting, set_setting
from ..services.legacy_import import import_legacy_db
from ..utils import admin_required, audit, clamp

bp = Blueprint("admin", __name__, url_prefix="/admin")


@bp.route("/police-users", methods=["GET", "POST"])
@admin_required
def police_users():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""
        full_name = (request.form.get("full_name") or "").strip()
        badge = (request.form.get("badge_number") or "").strip()
        station = (request.form.get("station") or "").strip()
        phone = (request.form.get("phone") or "").strip()

        if not username or not email or len(password) < 6:
            flash("Username, email, and a password of at least 6 characters are required.", "danger")
        elif User.query.filter((User.username == username) | (User.email == email)).first():
            flash("A user with that username or email already exists.", "danger")
        else:
            u = User(username=username[:64], email=email[:120], full_name=full_name[:120] or username,
                     role=ROLE_POLICE, badge_number=badge[:40], station=station[:120], phone=phone[:30],
                     is_active_account=True)
            u.set_password(password)
            db.session.add(u)
            db.session.commit()
            audit("police_user_created", "user", u.id, f"{u.username} ({u.station})")
            flash(f"Police account '{u.username}' created.", "success")
            return redirect(url_for("admin.police_users"))

    users = User.query.filter_by(role=ROLE_POLICE).order_by(User.created_at.desc()).all()
    admins = User.query.filter_by(role="admin").order_by(User.id.asc()).all()
    return render_template("admin/police_users.html", users=users, admins=admins)


@bp.route("/police-users/<int:user_id>/toggle", methods=["POST"])
@admin_required
def toggle_police_user(user_id):
    u = db.get_or_404(User, user_id)
    if u.id == current_user.id:
        flash("You cannot deactivate your own account.", "warning")
        return redirect(url_for("admin.police_users"))
    u.is_active_account = not u.is_active_account
    db.session.commit()
    audit("user_status_toggled", "user", u.id, f"active={u.is_active_account}")
    flash(f"Account '{u.username}' is now {'Active' if u.is_active_account else 'Inactive'}.", "info")
    return redirect(url_for("admin.police_users"))


@bp.route("/police-users/<int:user_id>/reset-password", methods=["POST"])
@admin_required
def reset_police_password(user_id):
    u = db.get_or_404(User, user_id)
    new_pw = request.form.get("new_password") or ""
    if len(new_pw) < 6:
        flash("New password must be at least 6 characters.", "danger")
    else:
        u.set_password(new_pw)
        db.session.commit()
        audit("user_password_reset", "user", u.id, u.username)
        flash(f"Password reset for '{u.username}'.", "success")
    return redirect(url_for("admin.police_users"))


@bp.route("/settings", methods=["GET", "POST"])
@admin_required
def settings():
    if request.method == "POST":
        set_setting("default_confidence", clamp(request.form.get("default_confidence"), 0.05, 0.95, 0.35))
        set_setting("default_iou", clamp(request.form.get("default_iou"), 0.10, 0.95, 0.45))
        set_setting("default_line_position", clamp(request.form.get("default_line_position"), 0.05, 0.95, 0.60))
        set_setting("default_low_threshold", clamp(request.form.get("default_low_threshold"), 0.5, 500, 10))
        set_setting("default_high_threshold", clamp(request.form.get("default_high_threshold"), 1.0, 1000, 30))
        set_setting("default_annotation_interval", clamp(request.form.get("default_annotation_interval"), 0, 60, 2.0))
        set_setting("preview_max_width", int(clamp(request.form.get("preview_max_width"), 480, 1920, 960)))
        db.session.commit()
        audit("settings_updated", "settings", None)
        flash("System settings saved.", "success")
        return redirect(url_for("admin.settings"))

    vals = {k: get_setting(k, v) for k, v in DEFAULT_SETTINGS.items()}
    legacy_done = db.session.get(Setting, "legacy_import_done")
    return render_template("admin/settings.html", s=vals, legacy_done=legacy_done,
                           legacy_path=current_app.config["LEGACY_DB_PATH"])


@bp.route("/settings/import-legacy", methods=["POST"])
@admin_required
def run_legacy_import():
    rep = import_legacy_db(current_app.config["LEGACY_DB_PATH"])
    audit("legacy_imported", "system", None, str(rep))
    flash(f"Legacy import status: {rep}", "info")
    return redirect(url_for("admin.settings"))


@bp.route("/audit-logs")
@admin_required
def audit_logs():
    q = AuditLog.query
    action = request.args.get("action", "").strip()
    if action:
        q = q.filter(AuditLog.action == action)
    page = q.order_by(AuditLog.created_at.desc()).paginate(page=request.args.get("page", 1, type=int), per_page=40)
    actions = [r[0] for r in db.session.query(AuditLog.action).distinct().order_by(AuditLog.action).all()]
    return render_template("admin/audit_logs.html", page=page, actions=actions, selected_action=action)
