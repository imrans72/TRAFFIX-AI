def register_blueprints(app):
    from .admin import bp as admin_bp
    from .analysis import bp as analysis_bp
    from .analytics import bp as analytics_bp
    from .annotations import bp as annotations_bp
    from .auth import bp as auth_bp
    from .cameras import bp as cameras_bp
    from .dashboard import bp as dashboard_bp
    from .notices import bp as notices_bp
    from .police import bp as police_bp
    from .reports import bp as reports_bp
    from .roads import bp as roads_bp
    from .whatsapp import bp as whatsapp_bp

    for bp in (auth_bp, dashboard_bp, roads_bp, cameras_bp, analysis_bp, annotations_bp, analytics_bp,
               reports_bp, notices_bp, police_bp, admin_bp, whatsapp_bp):
        app.register_blueprint(bp)
