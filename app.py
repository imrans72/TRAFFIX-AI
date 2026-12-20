"""TRAFFIX AI — Entry point.

Run with:
    python app.py
or:
    flask --app app run --debug
"""
import os

# Writable matplotlib & ultralytics caches inside the project
_base_dir = os.path.dirname(os.path.abspath(__file__))
_mpl_dir = os.path.join(_base_dir, "instance", "mplcache")
_yolo_dir = os.path.join(_base_dir, "instance", "ultralytics")
os.makedirs(_mpl_dir, exist_ok=True)
os.makedirs(_yolo_dir, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _mpl_dir)
os.environ.setdefault("YOLO_CONFIG_DIR", _yolo_dir)

from traffix import create_app
from traffix.extensions import socketio

app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    socketio.run(app, host="127.0.0.1", port=port, debug=False, allow_unsafe_werkzeug=True)
