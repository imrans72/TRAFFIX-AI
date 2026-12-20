"""SQLAlchemy data model for TRAFFIX AI.

Large binary assets (videos, frames, PDFs, exports) live on disk under
``storage/``; tables store only file names relative to their storage folder.
"""
import json
from datetime import datetime

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from .extensions import db

VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]
VEHICLE_LABELS = {"car": "Car", "motorcycle": "Motorcycle", "bus": "Bus", "truck": "Truck"}
# COCO ids used by YOLOv8 pretrained weights
COCO_VEHICLE_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
DATASET_CLASS_IDS = {name: i for i, name in enumerate(VEHICLE_CLASSES)}

ROLE_ADMIN = "admin"
ROLE_POLICE = "police"


def now():
    return datetime.now()


class TimestampMixin:
    created_at = db.Column(db.DateTime, default=now, nullable=False, index=True)


# --------------------------------------------------------------------------- users
class User(UserMixin, TimestampMixin, db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    full_name = db.Column(db.String(120))
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default=ROLE_POLICE, index=True)
    badge_number = db.Column(db.String(40))
    station = db.Column(db.String(120))
    phone = db.Column(db.String(30))
    is_active_account = db.Column(db.Boolean, default=True, nullable=False)
    last_login_at = db.Column(db.DateTime)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    @property
    def is_active(self):
        return bool(self.is_active_account)

    @property
    def is_admin(self):
        return self.role == ROLE_ADMIN

    @property
    def is_police(self):
        return self.role == ROLE_POLICE

    @property
    def display_name(self):
        return self.full_name or self.username

    @property
    def initials(self):
        parts = (self.full_name or self.username).split()
        return "".join(p[0] for p in parts[:2]).upper()


# --------------------------------------------------------------------------- roads
class Road(TimestampMixin, db.Model):
    __tablename__ = "roads"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(150), nullable=False, index=True)
    location = db.Column(db.String(200), nullable=False)
    category = db.Column(db.String(60), nullable=False, default="Urban Arterial")
    direction = db.Column(db.String(60))
    lanes = db.Column(db.Integer)
    description = db.Column(db.Text)
    # Thresholds are expressed as vehicles per minute of observed footage.
    low_threshold = db.Column(db.Float, nullable=False, default=10)
    high_threshold = db.Column(db.Float, nullable=False, default=30)
    critical_threshold = db.Column(db.Float, nullable=True)
    status = db.Column(db.String(20), nullable=False, default="active", index=True)
    created_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    updated_at = db.Column(db.DateTime, default=now, onupdate=now)

    sessions = db.relationship("AnalysisSession", back_populates="road", lazy="dynamic")
    cameras = db.relationship("Camera", back_populates="road", lazy="dynamic")

    @property
    def is_active(self):
        return self.status == "active"

    @property
    def effective_critical_threshold(self):
        if self.critical_threshold is not None and self.critical_threshold > self.high_threshold:
            return float(self.critical_threshold)
        return round(float(self.high_threshold or 30.0) * 1.5, 2)


# --------------------------------------------------------------------------- videos
class VideoUpload(TimestampMixin, db.Model):
    __tablename__ = "video_uploads"
    id = db.Column(db.Integer, primary_key=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), index=True)
    original_filename = db.Column(db.String(255), nullable=False)
    stored_filename = db.Column(db.String(255), nullable=False, unique=True)
    file_size = db.Column(db.BigInteger, default=0)
    duration_seconds = db.Column(db.Float, default=0)
    width = db.Column(db.Integer, default=0)
    height = db.Column(db.Integer, default=0)
    fps = db.Column(db.Float, default=0)
    total_frames = db.Column(db.Integer, default=0)
    uploaded_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    source = db.Column(db.String(30), default="upload")  # upload | legacy_import
    uploaded_by = db.relationship("User")
    road = db.relationship("Road")

    @property
    def resolution(self):
        return f"{self.width}x{self.height}" if self.width else "-"


# --------------------------------------------------------------------------- analysis
SESSION_STATES = ["ready", "queued", "processing", "completed", "failed", "cancelled"]
REVIEW_STATES = ["unreviewed", "approved", "rejected"]


class AnalysisSession(TimestampMixin, db.Model):
    __tablename__ = "analysis_sessions"
    id = db.Column(db.Integer, primary_key=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    video_id = db.Column(db.Integer, db.ForeignKey("video_uploads.id"), index=True)
    name = db.Column(db.String(200), nullable=False)

    # Original recording time (NOT processing time)
    recording_date = db.Column(db.Date, index=True)
    recording_start_time = db.Column(db.Time)
    time_period = db.Column(db.String(20))  # Morning / Afternoon / Evening / Night
    time_source = db.Column(db.String(20), default="manual")  # recording | manual

    # Detection configuration
    confidence_threshold = db.Column(db.Float, default=0.35)
    iou_threshold = db.Column(db.Float, default=0.45)
    line_orientation = db.Column(db.String(12), default="horizontal")  # horizontal | vertical
    line_position = db.Column(db.Float, default=0.6)  # ratio of height / width
    count_direction = db.Column(db.String(12), default="both")  # both | forward | reverse
    frame_stride = db.Column(db.Integer, default=1)
    annotation_interval = db.Column(db.Float, default=2.0)  # seconds between captured review frames (0=off)
    lane_notes = db.Column(db.String(200))

    # Processing status
    status = db.Column(db.String(20), default="ready", nullable=False, index=True)
    progress = db.Column(db.Float, default=0)
    frames_processed = db.Column(db.Integer, default=0)
    total_frames = db.Column(db.Integer, default=0)
    processing_fps = db.Column(db.Float, default=0)
    error_message = db.Column(db.Text)
    started_at = db.Column(db.DateTime)
    completed_at = db.Column(db.DateTime)

    # Results
    total_vehicles = db.Column(db.Integer, default=0)  # unique line crossings
    car_count = db.Column(db.Integer, default=0)
    motorcycle_count = db.Column(db.Integer, default=0)
    bus_count = db.Column(db.Integer, default=0)
    truck_count = db.Column(db.Integer, default=0)
    unique_tracks = db.Column(db.Integer, default=0)
    frame_detections = db.Column(db.Integer, default=0)
    flow_per_minute = db.Column(db.Float, default=0)
    density_level = db.Column(db.String(10))
    processed_video = db.Column(db.String(255))
    processed_video_mime = db.Column(db.String(40))
    thumbnail = db.Column(db.String(255))

    # Review / approval
    review_status = db.Column(db.String(20), default="unreviewed", index=True)
    approved_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    approved_at = db.Column(db.DateTime)
    review_notes = db.Column(db.Text)

    # Provenance: traffix | legacy_import  (legacy rows are excluded from analytics)
    source = db.Column(db.String(30), default="traffix", index=True)
    include_in_analytics = db.Column(db.Boolean, default=True, index=True)
    created_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))

    road = db.relationship("Road", back_populates="sessions")
    video = db.relationship("VideoUpload")
    approved_by = db.relationship("User", foreign_keys=[approved_by_id])
    created_by = db.relationship("User", foreign_keys=[created_by_id])
    crossings = db.relationship("CrossingEvent", back_populates="session", lazy="dynamic",
                                cascade="all, delete-orphan")
    tracks = db.relationship("TrackedVehicle", lazy="dynamic", cascade="all, delete-orphan")
    frames = db.relationship("ExtractedFrame", back_populates="session", lazy="dynamic",
                             cascade="all, delete-orphan")
    jobs = db.relationship("ProcessingJob", back_populates="session", lazy="dynamic",
                           cascade="all, delete-orphan")

    @property
    def counts(self):
        return {"car": self.car_count or 0, "motorcycle": self.motorcycle_count or 0,
                "bus": self.bus_count or 0, "truck": self.truck_count or 0}

    @property
    def is_active_job(self):
        return self.status in ("queued", "processing")

    @property
    def is_approved(self):
        return self.review_status == "approved"

    @property
    def recording_label(self):
        if not self.recording_date:
            return "Unknown date"
        s = self.recording_date.strftime("%d %b %Y")
        if self.recording_start_time:
            s += " " + self.recording_start_time.strftime("%H:%M")
        elif self.time_period:
            s += f" ({self.time_period}, manual)"
        return s


class ProcessingJob(TimestampMixin, db.Model):
    __tablename__ = "processing_jobs"
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey("analysis_sessions.id"), nullable=False, index=True)
    status = db.Column(db.String(20), default="queued", index=True)  # queued|running|completed|failed|cancelled
    requested_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    started_at = db.Column(db.DateTime)
    finished_at = db.Column(db.DateTime)
    heartbeat_at = db.Column(db.DateTime)
    error_message = db.Column(db.Text)
    session = db.relationship("AnalysisSession", back_populates="jobs")


class TrackedVehicle(db.Model):
    """One row per unique tracker ID observed in a session (not necessarily counted)."""
    __tablename__ = "tracked_vehicles"
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey("analysis_sessions.id"), nullable=False, index=True)
    track_id = db.Column(db.Integer, nullable=False)
    vehicle_class = db.Column(db.String(20), nullable=False)
    max_confidence = db.Column(db.Float)
    avg_confidence = db.Column(db.Float)
    first_frame = db.Column(db.Integer)
    last_frame = db.Column(db.Integer)
    frames_seen = db.Column(db.Integer)
    crossed_line = db.Column(db.Boolean, default=False)


class CrossingEvent(db.Model):
    """A unique virtual-line crossing (= one counted vehicle)."""
    __tablename__ = "crossing_events"
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey("analysis_sessions.id"), nullable=False, index=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    track_id = db.Column(db.Integer, nullable=False)
    vehicle_class = db.Column(db.String(20), nullable=False, index=True)
    confidence = db.Column(db.Float)
    frame_number = db.Column(db.Integer)
    video_timestamp = db.Column(db.Float)  # seconds from video start
    direction = db.Column(db.String(12))  # down | up | right | left
    event_time = db.Column(db.DateTime, index=True)  # recording start + offset (only if start time known)
    bbox_json = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=now)
    session = db.relationship("AnalysisSession", back_populates="crossings")

    __table_args__ = (db.UniqueConstraint("session_id", "track_id", name="uq_crossing_track"),)


class TrafficStatistic(db.Model):
    """Hourly (or session-level when hour unknown) aggregate derived from crossing events."""
    __tablename__ = "traffic_statistics"
    id = db.Column(db.Integer, primary_key=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    session_id = db.Column(db.Integer, db.ForeignKey("analysis_sessions.id"), index=True)
    date = db.Column(db.Date, index=True)
    hour = db.Column(db.Integer)  # NULL when the recording start time is unknown
    time_period = db.Column(db.String(20))
    time_source = db.Column(db.String(20))
    total_count = db.Column(db.Integer, default=0)
    car_count = db.Column(db.Integer, default=0)
    motorcycle_count = db.Column(db.Integer, default=0)
    bus_count = db.Column(db.Integer, default=0)
    truck_count = db.Column(db.Integer, default=0)
    observed_seconds = db.Column(db.Float, default=0)


# --------------------------------------------------------------------------- annotation
ANNOTATION_STATES = ["pending", "confirmed", "rejected", "needs_correction"]


class ExtractedFrame(TimestampMixin, db.Model):
    __tablename__ = "extracted_frames"
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey("analysis_sessions.id"), nullable=False, index=True)
    frame_number = db.Column(db.Integer, nullable=False)
    video_timestamp = db.Column(db.Float)
    filename = db.Column(db.String(255), nullable=False)
    width = db.Column(db.Integer)
    height = db.Column(db.Integer)
    extraction_method = db.Column(db.String(30))  # live_tracking | interval | timestamp
    review_status = db.Column(db.String(20), default="pending", index=True)
    reviewed_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    reviewed_at = db.Column(db.DateTime)
    session = db.relationship("AnalysisSession", back_populates="frames")
    reviewed_by = db.relationship("User")
    annotations = db.relationship("Annotation", back_populates="frame", lazy="dynamic",
                                  cascade="all, delete-orphan")

    __table_args__ = (db.UniqueConstraint("session_id", "frame_number", name="uq_frame_session"),)


class Annotation(TimestampMixin, db.Model):
    __tablename__ = "annotations"
    id = db.Column(db.Integer, primary_key=True)
    frame_id = db.Column(db.Integer, db.ForeignKey("extracted_frames.id"), nullable=False, index=True)
    vehicle_class = db.Column(db.String(20), nullable=False)
    x1 = db.Column(db.Float, nullable=False)
    y1 = db.Column(db.Float, nullable=False)
    x2 = db.Column(db.Float, nullable=False)
    y2 = db.Column(db.Float, nullable=False)
    confidence = db.Column(db.Float)  # NULL for human-added boxes
    track_id = db.Column(db.Integer)
    source = db.Column(db.String(10), default="ai")  # ai | human
    status = db.Column(db.String(20), default="pending", index=True)
    is_corrected = db.Column(db.Boolean, default=False)
    is_deleted = db.Column(db.Boolean, default=False, index=True)
    reviewed_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    reviewed_at = db.Column(db.DateTime)
    updated_at = db.Column(db.DateTime, default=now, onupdate=now)
    frame = db.relationship("ExtractedFrame", back_populates="annotations")
    history = db.relationship("AnnotationReview", lazy="dynamic", cascade="all, delete-orphan")

    def to_dict(self):
        return {"id": self.id, "vehicle_class": self.vehicle_class,
                "x1": round(self.x1, 1), "y1": round(self.y1, 1), "x2": round(self.x2, 1), "y2": round(self.y2, 1),
                "confidence": None if self.confidence is None else round(self.confidence, 3),
                "track_id": self.track_id, "source": self.source, "status": self.status,
                "is_corrected": bool(self.is_corrected)}


class AnnotationReview(db.Model):
    """Immutable correction / confirmation history."""
    __tablename__ = "annotation_reviews"
    id = db.Column(db.Integer, primary_key=True)
    annotation_id = db.Column(db.Integer, db.ForeignKey("annotations.id"), index=True)
    frame_id = db.Column(db.Integer, db.ForeignKey("extracted_frames.id"), index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    action = db.Column(db.String(30), nullable=False)
    before_json = db.Column(db.Text)
    after_json = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=now, index=True)
    user = db.relationship("User")


# --------------------------------------------------------------------------- police intelligence
PRIORITIES = ["normal", "medium", "high", "critical"]


class TrafficNotice(TimestampMixin, db.Model):
    __tablename__ = "traffic_notices"
    id = db.Column(db.Integer, primary_key=True)
    notice_code = db.Column(db.String(30), unique=True, index=True)
    session_id = db.Column(db.Integer, db.ForeignKey("analysis_sessions.id"), nullable=False, index=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    title = db.Column(db.String(200), nullable=False)
    priority = db.Column(db.String(12), default="normal", index=True)
    density_level = db.Column(db.String(10))
    snapshot_json = db.Column(db.Text)  # counts + distribution frozen at publication
    remarks = db.Column(db.Text)
    include_evidence = db.Column(db.Boolean, default=True)
    status = db.Column(db.String(20), default="published", index=True)  # published | withdrawn
    published_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    published_at = db.Column(db.DateTime, default=now, index=True)
    session = db.relationship("AnalysisSession")
    road = db.relationship("Road")
    published_by = db.relationship("User")
    acknowledgements = db.relationship("NoticeAcknowledgement", back_populates="notice", lazy="dynamic",
                                       cascade="all, delete-orphan")

    @property
    def snapshot(self):
        try:
            return json.loads(self.snapshot_json or "{}")
        except ValueError:
            return {}


class NoticeAcknowledgement(db.Model):
    __tablename__ = "notice_acknowledgements"
    id = db.Column(db.Integer, primary_key=True)
    notice_id = db.Column(db.Integer, db.ForeignKey("traffic_notices.id"), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    remarks = db.Column(db.String(500))
    acknowledged_at = db.Column(db.DateTime, default=now, nullable=False)
    notice = db.relationship("TrafficNotice", back_populates="acknowledgements")
    user = db.relationship("User")
    __table_args__ = (db.UniqueConstraint("notice_id", "user_id", name="uq_ack_notice_user"),)


# --------------------------------------------------------------------------- reports / audit / settings
REPORT_TYPES = {
    1: "Road-Wise Traffic Intelligence Report",
    2: "Time-Based Traffic Analysis Report",
    3: "Vehicle Classification Report",
    4: "Daily, Weekly & Monthly Traffic Trends Report",
    5: "Traffic Density & Congestion Monitoring Report",
}


class GeneratedReport(TimestampMixin, db.Model):
    __tablename__ = "generated_reports"
    id = db.Column(db.Integer, primary_key=True)
    report_type = db.Column(db.Integer, nullable=False, index=True)
    title = db.Column(db.String(200), nullable=False)
    filters_json = db.Column(db.Text)
    filename = db.Column(db.String(255), nullable=False)
    file_size = db.Column(db.Integer, default=0)
    shared_with_police = db.Column(db.Boolean, default=False, index=True)
    generated_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    generated_by = db.relationship("User")

    @property
    def filters(self):
        try:
            return json.loads(self.filters_json or "{}")
        except ValueError:
            return {}


class AuditLog(db.Model):
    __tablename__ = "audit_logs"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), index=True)
    action = db.Column(db.String(60), nullable=False, index=True)
    entity_type = db.Column(db.String(40))
    entity_id = db.Column(db.Integer)
    details = db.Column(db.Text)
    ip_address = db.Column(db.String(45))
    created_at = db.Column(db.DateTime, default=now, index=True)
    user = db.relationship("User")


class Setting(db.Model):
    __tablename__ = "settings"
    key = db.Column(db.String(60), primary_key=True)
    value = db.Column(db.String(500), nullable=False)
    updated_at = db.Column(db.DateTime, default=now, onupdate=now)


DEFAULT_SETTINGS = {
    "default_confidence": "0.35",
    "default_iou": "0.45",
    "default_line_position": "0.60",
    "default_low_threshold": "10",
    "default_high_threshold": "30",
    "default_annotation_interval": "2.0",
    "preview_max_width": "960",
    "live_density_window_seconds": "60",
    "live_alert_cooldown_seconds": "180",
    "whatsapp_alerts_enabled": "1",
    "whatsapp_alert_cooldown_seconds": "180",
    "whatsapp_max_retries": "2",
}


# --------------------------------------------------------------------------- live cameras, GPS, density & alerts
CAMERA_SOURCE_TYPES = ["webcam", "rtsp"]
CAMERA_CONN_STATES = ["offline", "connecting", "online", "reconnecting", "error"]
ALERT_STATUSES = ["active", "acknowledged", "monitoring", "resolved"]
WHATSAPP_LOG_STATUSES = ["PENDING", "SENT", "FAILED", "RETRYING"]
WHATSAPP_DELIVERY_STATES = ["NOT_SUBMITTED", "SUBMITTED", "DELIVERED", "READ"]


def _format_maps_url(lat, lon):
    if lat is None or lon is None:
        return None
    return f"https://www.google.com/maps?q={lat:.6f},{lon:.6f}"


def _format_gps_display(lat, lon):
    if lat is None or lon is None:
        return "Location Not Available"
    return f"{lat:.6f}, {lon:.6f}"


class Camera(TimestampMixin, db.Model):
    """Registered live traffic camera (laptop webcam or IP CCTV RTSP stream) with GPS metadata."""
    __tablename__ = "cameras"
    id = db.Column(db.Integer, primary_key=True)
    camera_code = db.Column(db.String(30), unique=True, index=True)
    name = db.Column(db.String(150), nullable=False)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    source_type = db.Column(db.String(20), nullable=False, default="rtsp")  # webcam | rtsp
    source_url = db.Column(db.String(500), nullable=False)  # device index ('0') or rtsp://...
    location_name = db.Column(db.String(200), nullable=False)
    latitude = db.Column(db.Float, nullable=True)
    longitude = db.Column(db.Float, nullable=True)
    gps_source = db.Column(db.String(30), default="unset")  # manual | browser_geolocation | unset

    # Detection & counting configuration
    confidence_threshold = db.Column(db.Float, default=0.35)
    iou_threshold = db.Column(db.Float, default=0.45)
    line_orientation = db.Column(db.String(12), default="horizontal")
    line_position = db.Column(db.Float, default=0.60)
    count_direction = db.Column(db.String(12), default="both")
    density_window_seconds = db.Column(db.Integer, default=60)
    alert_cooldown_seconds = db.Column(db.Integer, default=180)

    # Operational state
    is_active = db.Column(db.Boolean, default=True, nullable=False, index=True)
    connection_status = db.Column(db.String(20), default="offline", nullable=False, index=True)
    last_error = db.Column(db.Text)
    last_connected_at = db.Column(db.DateTime)
    last_frame_at = db.Column(db.DateTime)
    created_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    updated_at = db.Column(db.DateTime, default=now, onupdate=now)

    road = db.relationship("Road", back_populates="cameras")
    created_by = db.relationship("User")
    monitoring_sessions = db.relationship("LiveMonitoringSession", back_populates="camera", lazy="dynamic")
    recordings = db.relationship("CameraRecording", back_populates="camera", lazy="dynamic")
    alerts = db.relationship("TrafficAlert", back_populates="camera", lazy="dynamic")

    @property
    def has_gps(self):
        return self.latitude is not None and self.longitude is not None

    @property
    def gps_display(self):
        return _format_gps_display(self.latitude, self.longitude)

    @property
    def google_maps_url(self):
        return _format_maps_url(self.latitude, self.longitude)

    @property
    def masked_source(self):
        src = self.source_url or ""
        if self.source_type == "webcam":
            return f"Local Webcam (Device #{src})"
        if "://" in src and "@" in src:
            scheme, rest = src.split("://", 1)
            creds, host = rest.rsplit("@", 1)
            user = creds.split(":", 1)[0]
            return f"{scheme}://{user}:***@{host}"
        return src


class LiveMonitoringSession(TimestampMixin, db.Model):
    """Continuous live camera monitoring run with start/end timestamps, counts, and GPS snapshot."""
    __tablename__ = "live_monitoring_sessions"
    id = db.Column(db.Integer, primary_key=True)
    camera_id = db.Column(db.Integer, db.ForeignKey("cameras.id"), nullable=False, index=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    started_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    status = db.Column(db.String(20), default="running", nullable=False, index=True)  # running|stopped|disconnected|error
    started_at = db.Column(db.DateTime, default=now, nullable=False, index=True)
    ended_at = db.Column(db.DateTime)

    # Snapshot of registered camera location for this session
    location_name = db.Column(db.String(200))
    latitude = db.Column(db.Float, nullable=True)
    longitude = db.Column(db.Float, nullable=True)

    # Counts: clearly separating frame detections, unique tracks, and unique line crossings
    total_vehicles = db.Column(db.Integer, default=0)
    car_count = db.Column(db.Integer, default=0)
    motorcycle_count = db.Column(db.Integer, default=0)
    bus_count = db.Column(db.Integer, default=0)
    truck_count = db.Column(db.Integer, default=0)
    unique_tracks = db.Column(db.Integer, default=0)
    frame_detections = db.Column(db.Integer, default=0)
    frames_processed = db.Column(db.Integer, default=0)
    processing_fps = db.Column(db.Float, default=0.0)

    # Density estimates
    current_flow_per_min = db.Column(db.Float, default=0.0)
    peak_flow_per_min = db.Column(db.Float, default=0.0)
    current_density = db.Column(db.String(10), default="Low")
    peak_density = db.Column(db.String(10), default="Low")
    is_recording = db.Column(db.Boolean, default=False)
    error_message = db.Column(db.Text)

    camera = db.relationship("Camera", back_populates="monitoring_sessions")
    road = db.relationship("Road")
    started_by = db.relationship("User")
    crossings = db.relationship("LiveCrossingEvent", back_populates="session", lazy="dynamic",
                                cascade="all, delete-orphan")
    recordings = db.relationship("CameraRecording", back_populates="session", lazy="dynamic")

    @property
    def counts(self):
        return {"car": self.car_count or 0, "motorcycle": self.motorcycle_count or 0,
                "bus": self.bus_count or 0, "truck": self.truck_count or 0}

    @property
    def gps_display(self):
        return _format_gps_display(self.latitude, self.longitude)

    @property
    def google_maps_url(self):
        return _format_maps_url(self.latitude, self.longitude)


class LiveCrossingEvent(db.Model):
    """Unique vehicle line-crossing event captured during live camera monitoring."""
    __tablename__ = "live_crossing_events"
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey("live_monitoring_sessions.id"), nullable=False, index=True)
    camera_id = db.Column(db.Integer, db.ForeignKey("cameras.id"), nullable=False, index=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    track_id = db.Column(db.Integer, nullable=False)
    vehicle_class = db.Column(db.String(20), nullable=False, index=True)
    confidence = db.Column(db.Float)
    frame_number = db.Column(db.Integer)
    direction = db.Column(db.String(12))
    bbox_json = db.Column(db.Text)
    detected_at = db.Column(db.DateTime, default=now, nullable=False, index=True)

    session = db.relationship("LiveMonitoringSession", back_populates="crossings")
    camera = db.relationship("Camera")
    road = db.relationship("Road")

    __table_args__ = (db.UniqueConstraint("session_id", "track_id", name="uq_live_crossing_track"),)


class CameraRecording(TimestampMixin, db.Model):
    """Live camera recording metadata linking original raw video and annotated YOLOv8 video."""
    __tablename__ = "camera_recordings"
    id = db.Column(db.Integer, primary_key=True)
    camera_id = db.Column(db.Integer, db.ForeignKey("cameras.id"), nullable=False, index=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    session_id = db.Column(db.Integer, db.ForeignKey("live_monitoring_sessions.id"), nullable=True, index=True)
    started_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    status = db.Column(db.String(20), default="recording", nullable=False, index=True)  # recording|finalizing|completed|failed
    started_at = db.Column(db.DateTime, default=now, nullable=False, index=True)
    ended_at = db.Column(db.DateTime)
    duration_seconds = db.Column(db.Float, default=0.0)
    width = db.Column(db.Integer, default=0)
    height = db.Column(db.Integer, default=0)
    fps = db.Column(db.Float, default=0.0)
    frames_recorded = db.Column(db.Integer, default=0)

    location_name = db.Column(db.String(200))
    latitude = db.Column(db.Float, nullable=True)
    longitude = db.Column(db.Float, nullable=True)

    raw_video_path = db.Column(db.String(255))
    raw_file_size = db.Column(db.BigInteger, default=0)
    annotated_video_path = db.Column(db.String(255))
    annotated_file_size = db.Column(db.BigInteger, default=0)
    thumbnail_path = db.Column(db.String(255))

    total_vehicles = db.Column(db.Integer, default=0)
    car_count = db.Column(db.Integer, default=0)
    motorcycle_count = db.Column(db.Integer, default=0)
    bus_count = db.Column(db.Integer, default=0)
    truck_count = db.Column(db.Integer, default=0)
    unique_tracks = db.Column(db.Integer, default=0)
    frame_detections = db.Column(db.Integer, default=0)
    flow_per_minute = db.Column(db.Float, default=0.0)
    density_level = db.Column(db.String(10))
    error_message = db.Column(db.Text)

    camera = db.relationship("Camera", back_populates="recordings")
    road = db.relationship("Road")
    session = db.relationship("LiveMonitoringSession", back_populates="recordings")
    started_by = db.relationship("User")

    @property
    def gps_display(self):
        return _format_gps_display(self.latitude, self.longitude)

    @property
    def google_maps_url(self):
        return _format_maps_url(self.latitude, self.longitude)


class DensityHistory(db.Model):
    """Historical traffic density log & high-density episode tracking per road/camera."""
    __tablename__ = "density_history"
    id = db.Column(db.Integer, primary_key=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    camera_id = db.Column(db.Integer, db.ForeignKey("cameras.id"), nullable=True, index=True)
    session_id = db.Column(db.Integer, db.ForeignKey("live_monitoring_sessions.id"), nullable=True, index=True)
    analysis_session_id = db.Column(db.Integer, db.ForeignKey("analysis_sessions.id"), nullable=True, index=True)
    density_level = db.Column(db.String(10), nullable=False, index=True)  # Low | Medium | High
    flow_per_minute = db.Column(db.Float, default=0.0)
    total_vehicles = db.Column(db.Integer, default=0)
    car_count = db.Column(db.Integer, default=0)
    motorcycle_count = db.Column(db.Integer, default=0)
    bus_count = db.Column(db.Integer, default=0)
    truck_count = db.Column(db.Integer, default=0)
    high_density_started_at = db.Column(db.DateTime, nullable=True)
    normalized_at = db.Column(db.DateTime, nullable=True)
    is_active_episode = db.Column(db.Boolean, default=False, index=True)
    recorded_at = db.Column(db.DateTime, default=now, nullable=False, index=True)

    road = db.relationship("Road")
    camera = db.relationship("Camera")


class TrafficAlert(TimestampMixin, db.Model):
    """Automatic high/critical traffic density alert delivered in real time to Police Dashboard."""
    __tablename__ = "traffic_alerts"
    id = db.Column(db.Integer, primary_key=True)
    alert_code = db.Column(db.String(30), unique=True, index=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=False, index=True)
    camera_id = db.Column(db.Integer, db.ForeignKey("cameras.id"), nullable=True, index=True)
    live_session_id = db.Column(db.Integer, db.ForeignKey("live_monitoring_sessions.id"), nullable=True, index=True)
    analysis_session_id = db.Column(db.Integer, db.ForeignKey("analysis_sessions.id"), nullable=True, index=True)
    recording_id = db.Column(db.Integer, db.ForeignKey("camera_recordings.id"), nullable=True, index=True)
    source_type = db.Column(db.String(20), default="live_camera", nullable=False)  # live_camera | uploaded_video

    # Location snapshot (from registered camera GPS; never invented)
    road_name = db.Column(db.String(150), nullable=False)
    road_location = db.Column(db.String(200), nullable=False)
    camera_code_snapshot = db.Column(db.String(30))
    latitude = db.Column(db.Float, nullable=True)
    longitude = db.Column(db.Float, nullable=True)

    # Traffic metrics at alert trigger/peak
    density_level = db.Column(db.String(10), nullable=False, default="High")
    priority = db.Column(db.String(12), nullable=False, default="high", index=True)  # normal|medium|high|critical
    flow_per_minute = db.Column(db.Float, default=0.0)
    total_vehicles = db.Column(db.Integer, default=0)
    car_count = db.Column(db.Integer, default=0)
    motorcycle_count = db.Column(db.Integer, default=0)
    bus_count = db.Column(db.Integer, default=0)
    truck_count = db.Column(db.Integer, default=0)

    # Lifecycle & deduplication
    status = db.Column(db.String(20), default="active", nullable=False, index=True)  # active|acknowledged|monitoring|resolved
    is_ongoing_episode = db.Column(db.Boolean, default=True, nullable=False, index=True)
    high_density_started_at = db.Column(db.DateTime, default=now)
    normalized_at = db.Column(db.DateTime)
    resolved_at = db.Column(db.DateTime)

    # Evidence link
    evidence_video_path = db.Column(db.String(255))
    evidence_video_type = db.Column(db.String(25))  # camera_recording | analysis_session | None
    notes = db.Column(db.Text)
    acknowledged_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    acknowledged_at = db.Column(db.DateTime)

    road = db.relationship("Road")
    camera = db.relationship("Camera", back_populates="alerts")
    live_session = db.relationship("LiveMonitoringSession")
    analysis_session = db.relationship("AnalysisSession")
    recording = db.relationship("CameraRecording")
    acknowledged_by = db.relationship("User", foreign_keys=[acknowledged_by_id])
    acknowledgements = db.relationship("AlertAcknowledgement", back_populates="alert", lazy="dynamic",
                                       cascade="all, delete-orphan")

    @property
    def has_gps(self):
        return self.latitude is not None and self.longitude is not None

    @property
    def gps_display(self):
        return _format_gps_display(self.latitude, self.longitude)

    @property
    def google_maps_url(self):
        return _format_maps_url(self.latitude, self.longitude)

    @property
    def has_evidence(self):
        if self.evidence_video_path:
            return True
        if self.recording and self.recording.annotated_video_path:
            return True
        if self.analysis_session and self.analysis_session.processed_video:
            return True
        return False

    def to_dict(self):
        return {
            "id": self.id,
            "alert_code": self.alert_code,
            "road_id": self.road_id,
            "road_name": self.road_name,
            "road_location": self.road_location,
            "camera_id": self.camera_id,
            "camera_code": self.camera_code_snapshot or (self.camera.camera_code if self.camera else "UPLOAD"),
            "source_type": self.source_type,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "gps_display": self.gps_display,
            "google_maps_url": self.google_maps_url,
            "density_level": self.density_level,
            "priority": self.priority,
            "flow_per_minute": round(self.flow_per_minute or 0.0, 2),
            "total_vehicles": self.total_vehicles or 0,
            "counts": {
                "car": self.car_count or 0,
                "motorcycle": self.motorcycle_count or 0,
                "bus": self.bus_count or 0,
                "truck": self.truck_count or 0,
            },
            "status": self.status,
            "has_evidence": self.has_evidence,
            "created_at": self.created_at.strftime("%d %b %Y %H:%M:%S") if self.created_at else "-",
            "created_at_iso": self.created_at.isoformat() if self.created_at else None,
            "acknowledged_at": self.acknowledged_at.strftime("%d %b %Y %H:%M") if self.acknowledged_at else None,
            "acknowledged_by": self.acknowledged_by.display_name if self.acknowledged_by else None,
        }


class AlertAcknowledgement(db.Model):
    """History of Police status updates and acknowledgements on live traffic alerts."""
    __tablename__ = "alert_acknowledgements"
    id = db.Column(db.Integer, primary_key=True)
    alert_id = db.Column(db.Integer, db.ForeignKey("traffic_alerts.id"), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    status = db.Column(db.String(20), nullable=False)  # acknowledged | monitoring | resolved
    remarks = db.Column(db.String(500))
    created_at = db.Column(db.DateTime, default=now, nullable=False, index=True)

    alert = db.relationship("TrafficAlert", back_populates="acknowledgements")
    user = db.relationship("User")


def mask_phone_number(phone):
    """Mask middle digits of an international E.164 phone number for dashboard display."""
    s = (phone or "").strip()
    if len(s) <= 7:
        return s
    return s[:4] + ("*" * max(3, len(s) - 8)) + s[-4:]


class WhatsAppRecipient(TimestampMixin, db.Model):
    """Authorized Traffic Police WhatsApp recipients configured by Admin."""
    __tablename__ = "whatsapp_recipients"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    phone_number = db.Column(db.String(25), unique=True, nullable=False, index=True)
    station = db.Column(db.String(120))
    is_active = db.Column(db.Boolean, default=True, nullable=False, index=True)
    created_by_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    updated_at = db.Column(db.DateTime, default=now, onupdate=now)

    created_by = db.relationship("User")

    @property
    def masked_phone(self):
        return mask_phone_number(self.phone_number)


class WhatsAppAlertLog(TimestampMixin, db.Model):
    """Per-recipient WhatsApp traffic alert dispatch history & delivery tracking."""
    __tablename__ = "whatsapp_alert_logs"
    id = db.Column(db.Integer, primary_key=True)
    alert_id = db.Column(db.Integer, db.ForeignKey("traffic_alerts.id"), nullable=True, index=True)
    alert_code = db.Column(db.String(30), index=True)
    road_id = db.Column(db.Integer, db.ForeignKey("roads.id"), nullable=True, index=True)
    road_name = db.Column(db.String(150), nullable=False)
    severity = db.Column(db.String(15), nullable=False, index=True)  # HIGH | CRITICAL | TEST
    vehicle_count = db.Column(db.Integer, default=0)

    recipient_id = db.Column(db.Integer, db.ForeignKey("whatsapp_recipients.id"), nullable=True, index=True)
    recipient_name = db.Column(db.String(120))
    recipient_phone = db.Column(db.String(25), nullable=False)
    message_text = db.Column(db.Text)

    status = db.Column(db.String(20), nullable=False, default="PENDING", index=True)  # PENDING|SENT|FAILED|RETRYING
    delivery_state = db.Column(db.String(25), nullable=False, default="NOT_SUBMITTED")  # NOT_SUBMITTED|SUBMITTED|DELIVERED|READ
    external_message_id = db.Column(db.String(120), nullable=True)
    attempt_count = db.Column(db.Integer, default=0)
    error_details = db.Column(db.Text, nullable=True)
    sent_at = db.Column(db.DateTime, nullable=True)

    alert = db.relationship("TrafficAlert")
    road = db.relationship("Road")
    recipient = db.relationship("WhatsAppRecipient")

    @property
    def masked_phone(self):
        return mask_phone_number(self.recipient_phone)

    def to_dict(self):
        return {
            "id": self.id,
            "alert_id": self.alert_id,
            "alert_code": self.alert_code or "-",
            "road_name": self.road_name,
            "severity": self.severity,
            "vehicle_count": self.vehicle_count or 0,
            "recipient_name": self.recipient_name or "-",
            "masked_phone": self.masked_phone,
            "status": self.status,
            "delivery_state": self.delivery_state,
            "external_message_id": self.external_message_id,
            "attempt_count": self.attempt_count or 0,
            "error_details": self.error_details,
            "sent_at": self.sent_at.strftime("%d %b %Y %H:%M:%S") if self.sent_at else None,
            "created_at": self.created_at.strftime("%d %b %Y %H:%M:%S") if self.created_at else "-",
        }


def get_setting(key, default=None):
    row = db.session.get(Setting, key)
    if row is not None:
        return row.value
    return DEFAULT_SETTINGS.get(key, default)


def set_setting(key, value):
    row = db.session.get(Setting, key)
    if row is None:
        row = Setting(key=key, value=str(value))
        db.session.add(row)
    else:
        row.value = str(value)
