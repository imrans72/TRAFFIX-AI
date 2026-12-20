"""Shared helpers: authorization decorators, audit logging, validation, traffic rules."""
import os
import uuid
from datetime import date, datetime, time
from functools import wraps

import cv2
from flask import abort, request
from flask_login import current_user, login_required
from werkzeug.utils import secure_filename

from .extensions import db
from .models import ROLE_ADMIN, ROLE_POLICE, AuditLog


# ------------------------------------------------------------------ authorization
def role_required(*roles):
    def decorator(view):
        @wraps(view)
        @login_required
        def wrapped(*args, **kwargs):
            if current_user.role not in roles:
                audit("access_denied", "route", None, request.path)
                abort(403)
            return view(*args, **kwargs)
        return wrapped
    return decorator


admin_required = role_required(ROLE_ADMIN)
police_required = role_required(ROLE_POLICE)


def audit(action, entity_type=None, entity_id=None, details=None, user_id=None, commit=True):
    try:
        uid = user_id
        if uid is None and current_user and current_user.is_authenticated:
            uid = current_user.id
        ip = request.remote_addr if request else None
    except RuntimeError:  # outside request context
        ip = None
    entry = AuditLog(user_id=uid, action=action, entity_type=entity_type, entity_id=entity_id,
                     details=(details or "")[:2000], ip_address=ip)
    db.session.add(entry)
    if commit:
        db.session.commit()
    return entry


# ------------------------------------------------------------------ traffic rules
TIME_PERIODS = [
    ("Morning", "6 AM – 12 PM"),
    ("Afternoon", "12 PM – 4 PM"),
    ("Evening", "4 PM – 8 PM"),
    ("Night", "8 PM – 6 AM"),
]
PERIOD_NAMES = [p[0] for p in TIME_PERIODS]


def period_for_hour(hour):
    if hour is None:
        return None
    if 6 <= hour < 12:
        return "Morning"
    if 12 <= hour < 16:
        return "Afternoon"
    if 16 <= hour < 20:
        return "Evening"
    return "Night"


def classify_density(flow_per_minute, low_threshold, high_threshold):
    """Density estimate from observed flow (vehicles / minute) vs road thresholds."""
    if flow_per_minute is None:
        return None
    if flow_per_minute < low_threshold:
        return "Low"
    if flow_per_minute >= high_threshold:
        return "High"
    return "Medium"


def classify_priority(flow_per_minute, low_threshold, high_threshold, critical_threshold=None):
    """Map observed flow (vehicles/min) against configurable thresholds to alert priority."""
    if flow_per_minute is None:
        return "normal"
    crit = critical_threshold if (critical_threshold is not None and critical_threshold > high_threshold) \
        else (high_threshold * 1.5)
    if flow_per_minute >= crit:
        return "critical"
    if flow_per_minute >= high_threshold:
        return "high"
    if flow_per_minute >= low_threshold:
        return "medium"
    return "normal"


def parse_gps_coords(lat_raw, lon_raw):
    """Parse optional latitude/longitude pair. Returns (lat, lon) or (None, None); raises ValueError on invalid input."""
    lat_s = (str(lat_raw).strip() if lat_raw is not None else "")
    lon_s = (str(lon_raw).strip() if lon_raw is not None else "")
    if not lat_s and not lon_s:
        return None, None
    if bool(lat_s) != bool(lon_s):
        raise ValueError("Provide both latitude and longitude, or leave both blank.")
    try:
        lat = round(float(lat_s), 6)
        lon = round(float(lon_s), 6)
    except ValueError as exc:
        raise ValueError("Latitude and longitude must be valid decimal numbers.") from exc
    if not (-90.0 <= lat <= 90.0):
        raise ValueError("Latitude must be between -90 and 90.")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError("Longitude must be between -180 and 180.")
    return lat, lon


def validate_camera_source(source_type, source_url):
    """Validate webcam index or RTSP URL without inventing streams."""
    src = (source_url or "").strip()
    if source_type == "webcam":
        if not src.isdigit() or not (0 <= int(src) <= 16):
            raise ValueError("Webcam device index must be an integer between 0 and 16 (e.g., 0).")
        return str(int(src))
    if source_type == "rtsp":
        low = src.lower()
        if not (low.startswith("rtsp://") or low.startswith("rtsps://") or low.startswith("http://") or low.startswith("https://")):
            raise ValueError("IP Camera stream URL must start with rtsp://, rtsps://, http://, or https://.")
        if len(src) < 10 or " " in src:
            raise ValueError("Enter a valid RTSP/IP camera stream URL without spaces.")
        return src
    raise ValueError("Unsupported camera source type. Choose 'webcam' or 'rtsp'.")


def parse_date(value):
    if not value:
        return None
    if isinstance(value, date):
        return value
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


def parse_time(value):
    if not value:
        return None
    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            return datetime.strptime(value, fmt).time()
        except ValueError:
            continue
    return None


def clamp(value, lo, hi, default):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


# ------------------------------------------------------------------ file validation
def allowed_extension(filename, allowed):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed


def sniff_video_signature(path):
    """Content check based on container magic bytes (MP4/MOV, AVI, MKV/WebM)."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(16)
    except OSError:
        return False
    if len(head) < 12:
        return False
    if head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
        return True  # ISO base media (mp4 / mov)
    if head[:4] == b"RIFF" and head[8:11] == b"AVI":
        return True
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return True  # EBML (mkv / webm)
    return False


def probe_video(path):
    """Return metadata using OpenCV; raises ValueError if unreadable."""
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError("OpenCV could not open the video stream.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame = cap.read()
        if not ok or frame is None or width <= 0 or height <= 0:
            raise ValueError("The video contains no decodable frames.")
        if fps <= 0 or fps > 240:
            fps = 25.0
        return {"fps": round(fps, 3), "total_frames": frames, "width": width, "height": height,
                "duration_seconds": round(frames / fps, 2) if frames else 0, "first_frame": frame}
    finally:
        cap.release()


def unique_stored_name(original):
    base = secure_filename(original) or "video"
    ext = base.rsplit(".", 1)[-1].lower() if "." in base else "mp4"
    return f"{datetime.now():%Y%m%d%H%M%S}_{uuid.uuid4().hex[:10]}.{ext}"


def safe_join_storage(folder, filename):
    """Resolve a stored file name inside a storage folder; abort if it escapes."""
    if not filename:
        abort(404)
    full = os.path.realpath(os.path.join(folder, filename))
    if not full.startswith(os.path.realpath(folder) + os.sep) or not os.path.isfile(full):
        abort(404)
    return full


def human_size(num):
    num = float(num or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024:
            return f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} TB"


def fmt_duration(seconds):
    seconds = int(seconds or 0)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"
