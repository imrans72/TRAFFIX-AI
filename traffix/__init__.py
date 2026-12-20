"""TRAFFIX AI application factory."""
import logging
import os

from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from flask_login import current_user
from flask_wtf.csrf import CSRFError
from sqlalchemy import event, inspect, text
from sqlalchemy.engine import Engine

from config import Config

from .extensions import csrf, db, login_manager, socketio
from .models import (DEFAULT_SETTINGS, PRIORITIES, ROLE_ADMIN, VEHICLE_CLASSES, VEHICLE_LABELS, Setting,
                     TrafficAlert, TrafficNotice, User)
from .utils import fmt_duration, human_size


@event.listens_for(Engine, "connect")
def _sqlite_pragmas(dbapi_conn, _):
    try:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.close()
    except Exception:
        pass


def ensure_schema():
    """Backward-compatible migration: create missing tables and ADD missing nullable columns.

    Existing rows are never dropped or rewritten.
    """
    db.create_all()
    insp = inspect(db.engine)
    with db.engine.begin() as conn:
        for table in db.metadata.sorted_tables:
            existing = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name in existing:
                    continue
                coltype = col.type.compile(dialect=db.engine.dialect)
                default = ""
                if col.default is not None and getattr(col.default, "is_scalar", False):
                    val = col.default.arg
                    default = f" DEFAULT {int(val) if isinstance(val, bool) else repr(val)}"
                conn.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {coltype}{default}'))


def seed_defaults(app):
    for k, v in DEFAULT_SETTINGS.items():
        if db.session.get(Setting, k) is None:
            db.session.add(Setting(key=k, value=v))
    if User.query.filter_by(role=ROLE_ADMIN).count() == 0:
        pwd = os.environ.get("TRAFFIX_ADMIN_PASSWORD", "Admin@123")
        admin = User(username=os.environ.get("TRAFFIX_ADMIN_USER", "admin"), email="admin@traffix.local",
                     full_name="System Administrator", role=ROLE_ADMIN)
        admin.set_password(pwd)
        db.session.add(admin)
        app.logger.warning("Created initial administrator '%s'. Change the password after first login.",
                           admin.username)
    db.session.commit()


def create_app(config_class=Config):
    app = Flask(__name__, instance_relative_config=False)
    app.config.from_object(config_class)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    for key in ("UPLOAD_DIR", "PROCESSED_DIR", "FRAMES_DIR", "REPORTS_DIR", "EXPORTS_DIR",
                "CAMERA_RAW_DIR", "CAMERA_ANNOTATED_DIR", "ULTRALYTICS_CONFIG_DIR"):
        if app.config.get(key):
            os.makedirs(app.config[key], exist_ok=True)
    if app.config.get("ULTRALYTICS_CONFIG_DIR"):
        os.environ.setdefault("YOLO_CONFIG_DIR", app.config["ULTRALYTICS_CONFIG_DIR"])
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(__file__)), "instance"), exist_ok=True)

    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)
    socketio.init_app(app)

    from .sockets import register_socket_handlers
    register_socket_handlers()

    @login_manager.user_loader
    def load_user(user_id):
        user = db.session.get(User, int(user_id))
        return user if user and user.is_active else None

    from .blueprints import register_blueprints
    register_blueprints(app)

    with app.app_context():
        ensure_schema()
        seed_defaults(app)

    from .services.jobs import jobs
    jobs.init_app(app, start_worker=app.config.get("START_WORKER", True))
    from .services.live_cameras import live_cameras
    live_cameras.init_app(app)
    from .services.whatsapp import whatsapp_worker
    whatsapp_worker.init_app(app)

    _register_template_helpers(app)
    _register_error_handlers(app)
    _register_cli(app)
    return app


def _register_template_helpers(app):
    app.jinja_env.filters["filesize"] = human_size
    app.jinja_env.filters["duration"] = fmt_duration
    app.jinja_env.filters["dt"] = lambda d, fmt="%d %b %Y %H:%M": d.strftime(fmt) if d else "-"

    @app.context_processor
    def inject_globals():
        ctx = {"APP_NAME": app.config["APP_NAME"], "TAGLINE": app.config["TAGLINE"],
               "VEHICLE_CLASSES": VEHICLE_CLASSES, "VEHICLE_LABELS": VEHICLE_LABELS, "PRIORITIES": PRIORITIES}
        if current_user.is_authenticated:
            from .models import AnalysisSession, Camera, NoticeAcknowledgement
            from .services.live_cameras import live_cameras
            if current_user.is_admin:
                ctx["nav_processing"] = AnalysisSession.query.filter(
                    AnalysisSession.status.in_(["queued", "processing"])).count()
                ctx["nav_live_cameras"] = sum(1 for c in Camera.query.filter_by(is_active=True).all()
                                              if live_cameras.is_running(c.id))
                ctx["nav_active_alerts"] = TrafficAlert.query.filter_by(status="active").count()
                ctx["nav_notifications"] = _admin_notifications()
            else:
                acked = {a.notice_id for a in NoticeAcknowledgement.query.filter_by(user_id=current_user.id)}
                pending = TrafficNotice.query.filter_by(status="published").order_by(
                    TrafficNotice.published_at.desc()).all()
                active_alerts = TrafficAlert.query.filter_by(status="active").order_by(
                    TrafficAlert.created_at.desc()).limit(6).all()
                ctx["nav_active_alerts"] = TrafficAlert.query.filter_by(status="active").count()
                items = [
                    {"icon": "exclamation-triangle-fill", "level": al.priority,
                     "text": f"[{al.priority.upper()}] {al.road_name} ({al.density_level} Density)",
                     "url": url_for("police.alert_detail", alert_id=al.id)}
                    for al in active_alerts
                ]
                items.extend([
                    {"icon": "megaphone", "level": n.priority, "text": f"{n.notice_code}: {n.title}",
                     "url": url_for("police.notice_detail", notice_id=n.id)}
                    for n in pending if n.id not in acked][:6])
                ctx["nav_notifications"] = items[:10]
        return ctx

    def _admin_notifications():
        from .models import AnalysisSession
        items = []
        for al in TrafficAlert.query.filter_by(status="active").order_by(TrafficAlert.created_at.desc()).limit(4):
            items.append({"icon": "exclamation-triangle-fill", "level": al.priority,
                          "text": f"Live Alert [{al.priority.upper()}]: {al.road_name}",
                          "url": url_for("cameras.index")})
        for s in AnalysisSession.query.filter(AnalysisSession.status.in_(["processing", "queued"])).limit(3):
            items.append({"icon": "cpu", "level": "info", "text": f"Processing: {s.name}",
                          "url": url_for("analysis.monitor", session_id=s.id)})
        for s in AnalysisSession.query.filter_by(status="failed").order_by(AnalysisSession.id.desc()).limit(2):
            items.append({"icon": "exclamation-octagon", "level": "critical", "text": f"Failed: {s.name}",
                          "url": url_for("analysis.detail", session_id=s.id)})
        for s in AnalysisSession.query.filter_by(status="completed", density_level="High",
                                                  review_status="unreviewed").limit(2):
            items.append({"icon": "speedometer", "level": "high", "text": f"High density: {s.road.name}",
                          "url": url_for("analysis.detail", session_id=s.id)})
        return items


def _register_error_handlers(app):
    def wants_json():
        return request.is_json or request.path.startswith("/api/") or \
            request.accept_mimetypes.best == "application/json"

    @app.errorhandler(403)
    def forbidden(e):
        if wants_json():
            return jsonify(error="Forbidden"), 403
        return render_template("errors/error.html", code=403, title="Access restricted",
                               message="Your role does not have permission to view this page."), 403

    @app.errorhandler(404)
    def not_found(e):
        if wants_json():
            return jsonify(error="Not found"), 404
        return render_template("errors/error.html", code=404, title="Page not found",
                               message="The requested resource does not exist."), 404

    @app.errorhandler(413)
    def too_large(e):
        msg = f"File exceeds the {app.config['MAX_UPLOAD_MB']} MB upload limit."
        if wants_json() or request.headers.get("X-Requested-With"):
            return jsonify(error=msg), 413
        flash(msg, "danger")
        return redirect(request.referrer or url_for("dashboard.root"))

    @app.errorhandler(CSRFError)
    def csrf_error(e):
        if wants_json() or request.headers.get("X-Requested-With"):
            return jsonify(error="Security token expired. Refresh the page and try again."), 400
        msg = "Security token expired. Please refresh and try again."
        flash(msg, "warning")
        if request.path.startswith("/admin/whatsapp/"):
            session["wa_feedback"] = {"category": "warning", "message": msg}
            return redirect(url_for("dashboard.admin_dashboard") + "#whatsappSettingsSection")
        return redirect(request.referrer or url_for("dashboard.root"))

    @app.errorhandler(500)
    def server_error(e):
        db.session.rollback()
        if wants_json():
            return jsonify(error="Internal server error"), 500
        return render_template("errors/error.html", code=500, title="Something went wrong",
                               message="An unexpected error occurred. The event has been logged."), 500


def _register_cli(app):
    import click

    @app.cli.command("create-user")
    @click.argument("username")
    @click.argument("password")
    @click.option("--role", default="police", type=click.Choice(["admin", "police"]))
    @click.option("--email", default=None)
    def create_user(username, password, role, email):
        """Create an admin or police account."""
        u = User(username=username, email=email or f"{username}@traffix.local", role=role, full_name=username)
        u.set_password(password)
        db.session.add(u)
        db.session.commit()
        click.echo(f"Created {role} user {username}")

    @app.cli.command("import-legacy")
    @click.option("--path", default=None, help="Path to legacy traffic_monitor.db")
    def import_legacy(path):
        """Import roads/users/real-video sessions from the earlier ai_traffic_monitor project (read-only)."""
        from .services.legacy_import import import_legacy_db
        report = import_legacy_db(path or app.config["LEGACY_DB_PATH"])
        for k, v in report.items():
            click.echo(f"{k}: {v}")
