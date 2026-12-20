from flask_login import LoginManager
from flask_socketio import SocketIO
from flask_sqlalchemy import SQLAlchemy
from flask_wtf import CSRFProtect

db = SQLAlchemy()
login_manager = LoginManager()
csrf = CSRFProtect()
socketio = SocketIO(async_mode="threading", cors_allowed_origins="*")

login_manager.login_view = "auth.login"
login_manager.login_message = "Please sign in to access TRAFFIX AI."
login_manager.login_message_category = "warning"
login_manager.session_protection = "strong"
