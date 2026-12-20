"""Authenticated Flask-SocketIO real-time event handlers."""
from flask_login import current_user
from flask_socketio import join_room

from .extensions import socketio


def register_socket_handlers():
    @socketio.on("connect")
    def on_connect():
        if not current_user.is_authenticated:
            return False  # Reject unauthenticated socket connections
        if current_user.is_admin:
            join_room("admin")
        elif current_user.is_police:
            join_room("police")
        return True
