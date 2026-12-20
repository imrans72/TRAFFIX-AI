"""TRAFFIX AI configuration.

All secrets come from environment variables. If SECRET_KEY is not supplied, a
random key is generated once and persisted to ``instance/secret_key`` so that
sessions survive restarts without hard-coding a secret in source control.
"""
import os
import secrets

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
STORAGE_DIR = os.environ.get("TRAFFIX_STORAGE_DIR", os.path.join(BASE_DIR, "storage"))


def _load_secret_key():
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    os.makedirs(INSTANCE_DIR, exist_ok=True)
    key_file = os.path.join(INSTANCE_DIR, "secret_key")
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as fh:
            return fh.read().strip()
    key = secrets.token_hex(32)
    with open(key_file, "w", encoding="utf-8") as fh:
        fh.write(key)
    return key


def _load_whatsapp_api_key():
    """Load shared API key for Flask <-> Node.js WhatsApp service from env or instance secret file."""
    env_key = (os.environ.get("WHATSAPP_API_KEY") or "").strip()
    if env_key:
        return env_key
    os.makedirs(INSTANCE_DIR, exist_ok=True)
    key_file = os.path.join(INSTANCE_DIR, "whatsapp_api.secret")
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as fh:
            existing = fh.read().strip()
            if existing:
                return existing
    key = secrets.token_hex(32)
    with open(key_file, "w", encoding="utf-8") as fh:
        fh.write(key)
    return key


class Config:
    APP_NAME = "TRAFFIX AI"
    TAGLINE = "Intelligent Vision. Smarter Roads. Safer Cities."

    SECRET_KEY = _load_secret_key()
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", "sqlite:///" + os.path.join(INSTANCE_DIR, "traffix.db").replace("\\", "/")
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {"connect_args": {"check_same_thread": False, "timeout": 30}}

    # Storage (files on disk, references in SQLite)
    STORAGE_DIR = STORAGE_DIR
    UPLOAD_DIR = os.path.join(STORAGE_DIR, "uploads")
    PROCESSED_DIR = os.path.join(STORAGE_DIR, "processed")
    FRAMES_DIR = os.path.join(STORAGE_DIR, "frames")
    REPORTS_DIR = os.path.join(STORAGE_DIR, "reports")
    EXPORTS_DIR = os.path.join(STORAGE_DIR, "exports")
    CAMERA_RAW_DIR = os.path.join(STORAGE_DIR, "camera_recordings", "raw")
    CAMERA_ANNOTATED_DIR = os.path.join(STORAGE_DIR, "camera_recordings", "annotated")
    ULTRALYTICS_CONFIG_DIR = os.path.join(INSTANCE_DIR, "ultralytics")

    ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}
    MAX_UPLOAD_MB = int(os.environ.get("TRAFFIX_MAX_UPLOAD_MB", "2048"))
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024

    # AI model
    MODEL_PATH = os.environ.get("TRAFFIX_MODEL_PATH", os.path.join(BASE_DIR, "models", "yolov8n.pt"))
    TRACKER_CONFIG = os.environ.get("TRAFFIX_TRACKER", "bytetrack.yaml")
    INFERENCE_DEVICE = os.environ.get("TRAFFIX_DEVICE", "cpu")
    INFERENCE_IMGSZ = int(os.environ.get("TRAFFIX_IMGSZ", "640"))
    DEFAULT_CONFIDENCE = 0.35
    DEFAULT_IOU = 0.45
    DEFAULT_LINE_POSITION = 0.60

    # Sessions / security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("TRAFFIX_SECURE_COOKIES", "0") == "1"
    REMEMBER_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SAMESITE = "Lax"
    PERMANENT_SESSION_LIFETIME = 60 * 60 * 8
    WTF_CSRF_TIME_LIMIT = None

    # Background worker
    START_WORKER = True

    # Local Node.js WhatsApp Notification Service (whatsapp-web.js + Express)
    WHATSAPP_SERVICE_URL = os.environ.get("WHATSAPP_SERVICE_URL", "http://127.0.0.1:3001").rstrip("/")
    WHATSAPP_API_KEY = _load_whatsapp_api_key()
    WHATSAPP_TIMEOUT_SECONDS = float(os.environ.get("WHATSAPP_TIMEOUT_SECONDS", "12"))
    WHATSAPP_SEND_DELAY_SECONDS = float(os.environ.get("WHATSAPP_SEND_DELAY_SECONDS", "1.5"))

    # Legacy project location (read-only import source)
    LEGACY_DB_PATH = os.environ.get("TRAFFIX_LEGACY_DB", r"D:\ai_traffic_monitor\traffic_monitor.db")


class TestConfig(Config):
    TESTING = True
    WTF_CSRF_ENABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite://"
    START_WORKER = False
    WHATSAPP_SEND_DELAY_SECONDS = 0.0
    WHATSAPP_TIMEOUT_SECONDS = 2.0
