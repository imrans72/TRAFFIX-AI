"""TRAFFIX AI vision engine.

* Real YOLOv8 inference + ByteTrack persistent tracking (Ultralytics, CPU friendly).
* Unique virtual-line crossing counter keyed by tracker ID.
* All overlays (green boxes, labels, confidence, IDs, counting line, HUD) are drawn
  directly onto the video frames with OpenCV.

The detector is injected into :class:`VideoAnalyzer` so unit tests can supply a
deterministic fake detector, while production always uses :class:`YoloByteTracker`.
"""
import os
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import cv2
import numpy as np

from ..models import COCO_VEHICLE_IDS, VEHICLE_LABELS
from ..utils import classify_density

GREEN = (40, 200, 60)           # BGR – successful detection boxes
GREEN_DARK = (20, 120, 30)
LINE_COLOR = (255, 220, 0)      # cyan-ish (BGR) counting line
LINE_FLASH = (60, 255, 60)
NAVY = (42, 23, 15)
WHITE = (255, 255, 255)
DENSITY_COLORS = {
    "Low": (60, 195, 65),       # Green (BGR)
    "Medium": (20, 195, 245),   # Yellow / Amber (BGR)
    "High": (50, 55, 235),      # Red (BGR)
}


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    vehicle_class: str
    confidence: float
    track_id: Optional[int] = None

    @property
    def center(self):
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_list(self):
        return [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1)]


# ---------------------------------------------------------------------------- detector
class YoloByteTracker:
    """Wraps an Ultralytics YOLO model with ByteTrack. One instance per video (fresh tracker state)."""

    def __init__(self, model_path, conf=0.35, iou=0.45, device="cpu", imgsz=640, tracker="bytetrack.yaml"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"YOLO weights not found ({os.path.basename(model_path)}). Place yolov8n.pt in the models folder.")
        # Keep Ultralytics config inside project instance dir so restricted environments work cleanly.
        if not os.environ.get("YOLO_CONFIG_DIR"):
            _u_dir = os.path.abspath(os.path.join(os.path.dirname(model_path), "..", "instance", "ultralytics"))
            os.makedirs(_u_dir, exist_ok=True)
            os.environ["YOLO_CONFIG_DIR"] = _u_dir
        from ultralytics import YOLO  # imported lazily: heavy import
        self.model = YOLO(model_path)
        self.conf, self.iou, self.device, self.imgsz, self.tracker = conf, iou, device, imgsz, tracker
        names = getattr(self.model, "names", {}) or {}
        # Resolve class ids by name so custom models with the same labels also work.
        self.class_map = {}
        for cid, name in (names.items() if isinstance(names, dict) else enumerate(names)):
            if str(name).lower() in VEHICLE_LABELS:
                self.class_map[int(cid)] = str(name).lower()
        if not self.class_map:
            self.class_map = dict(COCO_VEHICLE_IDS)

    def __call__(self, frame) -> List[Detection]:
        results = self.model.track(frame, persist=True, conf=self.conf, iou=self.iou,
                                   classes=list(self.class_map.keys()), device=self.device,
                                   imgsz=self.imgsz, tracker=self.tracker, verbose=False)
        return self._parse(results)

    def predict(self, frame) -> List[Detection]:
        """Single-image detection without tracking (used for on-demand frame extraction)."""
        results = self.model.predict(frame, conf=self.conf, iou=self.iou, classes=list(self.class_map.keys()),
                                     device=self.device, imgsz=self.imgsz, verbose=False)
        return self._parse(results)

    def _parse(self, results):
        out = []
        if not results:
            return out
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.int().cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.int().cpu().numpy() if boxes.id is not None else [None] * len(xyxy)
        for b, c, s, t in zip(xyxy, cls, conf, ids):
            name = self.class_map.get(int(c))
            if name is None:
                continue
            out.append(Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), name, float(s),
                                 None if t is None else int(t)))
        return out


# ---------------------------------------------------------------------------- counting
class LineCrossingCounter:
    """Counts each tracker ID at most once when its centre crosses the virtual line.

    Horizontal line: crossing downward = "down", upward = "up".
    Vertical line:   crossing rightward = "right", leftward = "left".
    ``count_direction``: both | forward (down/right) | reverse (up/left).
    """

    # Fallback for vehicles travelling parallel to the line (e.g. motorcycles moving sideways in a
    # lane that never intersects a horizontal line): a confirmed track is counted once when it has
    # travelled at least ``PARALLEL_MIN_TRAVEL`` of the frame dimension along the line.
    PARALLEL_MIN_TRAVEL = 0.15
    PARALLEL_MIN_OBS = 5

    def __init__(self, orientation, position_px, count_direction="both", frame_size=None):
        self.orientation = orientation
        self.position = float(position_px)
        self.count_direction = count_direction
        self.last_side = {}
        self.counted = set()
        self.frame_size = frame_size  # (width, height) enables the parallel-motion fallback
        self.first_center = {}
        self.obs = {}

    def _coord(self, center):
        return center[1] if self.orientation == "horizontal" else center[0]

    def _parallel_motion(self, track_id, center):
        """Direction if the track moved far enough along the line (without crossing it), else None."""
        if not self.frame_size:
            return None
        first = self.first_center.setdefault(track_id, center)
        self.obs[track_id] = self.obs.get(track_id, 0) + 1
        if self.obs[track_id] < self.PARALLEL_MIN_OBS:
            return None
        w, h = self.frame_size
        if self.orientation == "horizontal":
            delta, span, names = center[0] - first[0], w, ("right", "left")
        else:
            delta, span, names = center[1] - first[1], h, ("down", "up")
        if not span or abs(delta) < self.PARALLEL_MIN_TRAVEL * span:
            return None
        forward = delta > 0
        if (self.count_direction == "forward" and not forward) or (self.count_direction == "reverse" and forward):
            return None
        return names[0] if forward else names[1]

    def update(self, track_id, center):
        """Return crossing direction if this observation completes a new crossing, else None."""
        if track_id is None or track_id in self.counted:
            return None
        value = self._coord(center) - self.position
        side = 0 if value == 0 else (1 if value > 0 else -1)
        prev = self.last_side.get(track_id)
        if side != 0:
            self.last_side[track_id] = side
        parallel = self._parallel_motion(track_id, center)
        if prev is None or side == 0 or prev == side:
            if parallel:
                self.counted.add(track_id)
            return parallel
        forward = side > prev  # moved from negative side to positive side
        if self.orientation == "horizontal":
            direction = "down" if forward else "up"
        else:
            direction = "right" if forward else "left"
        if self.count_direction == "forward" and not forward:
            return None
        if self.count_direction == "reverse" and forward:
            return None
        self.counted.add(track_id)
        return direction


# ---------------------------------------------------------------------------- drawing
def draw_label(frame, text, x, y, bg=GREEN, fg=(10, 25, 10), scale=0.55):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y_top = max(0, y - th - base - 6)
    cv2.rectangle(frame, (x, y_top), (x + tw + 10, y_top + th + base + 6), bg, -1)
    cv2.putText(frame, text, (x + 5, y_top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)


def draw_detection(frame, det: Detection, thickness=2, scale=0.55, counted=False):
    x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, thickness)
    tid = f" | ID: {det.track_id:02d}" if det.track_id is not None else ""
    label = f"{VEHICLE_LABELS.get(det.vehicle_class, det.vehicle_class).upper()} | {det.confidence * 100:.0f}%{tid}"
    draw_label(frame, label, x1, y1, scale=scale)
    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
    cv2.circle(frame, (cx, cy), max(3, thickness + 1), (255, 255, 255) if counted else GREEN, -1)


def draw_counting_line(frame, orientation, pos, flash=False, thickness=2):
    h, w = frame.shape[:2]
    color = LINE_FLASH if flash else LINE_COLOR
    t = thickness * 2 if flash else thickness
    if orientation == "horizontal":
        cv2.line(frame, (0, int(pos)), (w, int(pos)), color, t, cv2.LINE_AA)
        draw_label(frame, "VIRTUAL COUNTING LINE", 12, int(pos) - 4, bg=color, fg=NAVY, scale=0.5)
    else:
        cv2.line(frame, (int(pos), 0), (int(pos), h), color, t, cv2.LINE_AA)
        draw_label(frame, "COUNTING LINE", int(pos) + 6, 110, bg=color, fg=NAVY, scale=0.5)


def draw_hud(frame, counts, total, frame_idx, total_frames, scale=1.0, *,
             road_name=None, camera_label=None, timestamp_str=None, density_level=None, flow_per_min=None):
    """Draw enterprise TRAFFIX AI HUD overlay with road, camera ID, timestamp, counts, and live density."""
    h, w = frame.shape[:2]
    panel_h = int(76 * scale)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), NAVY, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.line(frame, (0, panel_h), (w, panel_h), (255, 200, 40), max(1, int(2 * scale)))

    pad_x = int(14 * scale)
    y1 = int(26 * scale)
    y2 = int(58 * scale)

    # Row 1: TRAFFIX AI branding | Road Name | Camera ID   ...   Recording Date & Timestamp
    cv2.putText(frame, "TRAFFIX AI", (pad_x, y1), cv2.FONT_HERSHEY_DUPLEX, 0.62 * scale,
                (255, 210, 60), 1, cv2.LINE_AA)
    meta_parts = []
    if road_name:
        meta_parts.append(str(road_name)[:34])
    if camera_label:
        meta_parts.append(str(camera_label)[:20])
    if meta_parts:
        meta_txt = " | " + " | ".join(meta_parts)
        cv2.putText(frame, meta_txt, (int(142 * scale), y1), cv2.FONT_HERSHEY_SIMPLEX, 0.50 * scale,
                    (230, 238, 250), 1, cv2.LINE_AA)

    right_top = timestamp_str or (f"Frame {frame_idx}/{total_frames or '?'}" if total_frames else f"LIVE #{frame_idx}")
    if timestamp_str and total_frames:
        right_top = f"{timestamp_str}  |  F:{frame_idx}/{total_frames}"
    (tw_top, _), _ = cv2.getTextSize(right_top, cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, 1)
    cv2.putText(frame, right_top, (max(pad_x, w - tw_top - pad_x), y1), cv2.FONT_HERSHEY_SIMPLEX,
                0.48 * scale, (215, 225, 240), 1, cv2.LINE_AA)

    # Row 2: Total count + category breakdown + Density pill badge (Green/Yellow/Red)
    cv2.putText(frame, f"TOTAL: {total}", (pad_x, y2), cv2.FONT_HERSHEY_DUPLEX, 0.58 * scale,
                WHITE, 1, cv2.LINE_AA)
    cat_text = (f"Car:{counts['car']}  Moto:{counts['motorcycle']}  "
                f"Bus:{counts['bus']}  Truck:{counts['truck']}")
    cv2.putText(frame, cat_text, (int(155 * scale), y2), cv2.FONT_HERSHEY_SIMPLEX, 0.52 * scale,
                (225, 235, 245), 1, cv2.LINE_AA)

    d_level = density_level or "Low"
    d_color = DENSITY_COLORS.get(d_level, DENSITY_COLORS["Low"])
    d_label = f"DENSITY: {d_level.upper()}"
    if flow_per_min is not None:
        d_label += f" ({flow_per_min:.1f}/m)"
    (dw, dh), dbase = cv2.getTextSize(d_label, cv2.FONT_HERSHEY_SIMPLEX, 0.50 * scale, 1)
    bx2 = w - pad_x
    bx1 = max(pad_x, bx2 - dw - int(26 * scale))
    by1 = int(38 * scale)
    by2 = int(66 * scale)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), d_color, -1)
    fg = (15, 20, 30) if d_level == "Medium" else WHITE
    cv2.circle(frame, (bx1 + int(10 * scale), (by1 + by2) // 2), max(3, int(4 * scale)), fg, -1)
    cv2.putText(frame, d_label, (bx1 + int(19 * scale), y2 - int(1 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                0.50 * scale, fg, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------- analyzer
@dataclass
class AnalyzerConfig:
    video_path: str
    output_path: str
    line_orientation: str = "horizontal"
    line_position: float = 0.6
    count_direction: str = "both"
    frame_stride: int = 1
    annotation_interval: float = 2.0
    annotation_dir: Optional[str] = None
    snapshot_dir: Optional[str] = None
    preview_max_width: int = 960
    max_annotation_frames: int = 400
    road_name: Optional[str] = None
    camera_label: Optional[str] = None
    recording_timestamp_str: Optional[str] = None
    recording_start_dt: Optional[object] = None
    low_threshold: float = 10.0
    high_threshold: float = 30.0


@dataclass
class AnalyzerResult:
    fps: float = 0
    width: int = 0
    height: int = 0
    total_frames: int = 0
    frames_processed: int = 0
    duration_seconds: float = 0
    counts: dict = field(default_factory=lambda: {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0})
    frame_detections: int = 0
    crossings: list = field(default_factory=list)
    tracks: dict = field(default_factory=dict)
    annotation_frames: list = field(default_factory=list)
    output_path: str = ""
    thumbnail_path: str = ""
    cancelled: bool = False

    @property
    def total(self):
        return sum(self.counts.values())


class VideoAnalyzer:
    def __init__(self, config: AnalyzerConfig, detector: Callable, on_frame: Callable = None,
                 should_cancel: Callable = None):
        self.cfg = config
        self.detector = detector
        self.on_frame = on_frame or (lambda **kw: None)
        self.should_cancel = should_cancel or (lambda: False)

    def run(self) -> AnalyzerResult:
        cfg = self.cfg
        cap = cv2.VideoCapture(cfg.video_path)
        writer = None
        res = AnalyzerResult()
        try:
            if not cap.isOpened():
                raise RuntimeError("Unable to open the uploaded video with OpenCV.")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            if fps <= 0 or fps > 240:
                fps = 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            stride = max(1, int(cfg.frame_stride or 1))
            res.fps, res.width, res.height, res.total_frames = fps, width, height, total_frames

            line_px = (height if cfg.line_orientation == "horizontal" else width) * float(cfg.line_position)
            counter = LineCrossingCounter(cfg.line_orientation, line_px, cfg.count_direction,
                                          frame_size=(width, height))
            scale = max(0.6, min(2.2, width / 1280.0))
            thickness = max(2, int(round(2 * scale)))

            os.makedirs(os.path.dirname(cfg.output_path), exist_ok=True)
            writer = cv2.VideoWriter(cfg.output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (width, height))
            if not writer.isOpened():
                raise RuntimeError("OpenCV VideoWriter could not be created for the annotated output.")
            for d in (cfg.annotation_dir, cfg.snapshot_dir):
                if d:
                    os.makedirs(d, exist_ok=True)

            class_votes = defaultdict(Counter)
            track_stats = {}
            next_capture_ts = 0.0
            flash = 0
            frame_idx = -1
            t0 = time.time()
            res.thumbnail_path = os.path.splitext(cfg.output_path)[0] + "_thumb.jpg"
            thumb_saved = False

            while True:
                if self.should_cancel():
                    res.cancelled = True
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                if frame_idx % stride:
                    continue
                ts = frame_idx / fps
                raw = frame.copy() if (cfg.annotation_dir and cfg.annotation_interval and ts >= next_capture_ts
                                       and len(res.annotation_frames) < cfg.max_annotation_frames) else None

                detections = self.detector(frame)
                res.frame_detections += len(detections)
                counted_now = set()
                for det in detections:
                    if det.track_id is None:
                        continue
                    class_votes[det.track_id][det.vehicle_class] += det.confidence
                    st = track_stats.setdefault(det.track_id, {"first": frame_idx, "last": frame_idx, "n": 0,
                                                               "sum_conf": 0.0, "max_conf": 0.0})
                    st["last"] = frame_idx
                    st["n"] += 1
                    st["sum_conf"] += det.confidence
                    st["max_conf"] = max(st["max_conf"], det.confidence)
                    # Stable class = confidence-weighted majority vote across the track's history
                    det.vehicle_class = class_votes[det.track_id].most_common(1)[0][0]
                    direction = counter.update(det.track_id, det.center)
                    if direction:
                        res.counts[det.vehicle_class] += 1
                        counted_now.add(det.track_id)
                        flash = 6
                        res.crossings.append({
                            "track_id": det.track_id, "vehicle_class": det.vehicle_class,
                            "confidence": round(det.confidence, 4), "frame_number": frame_idx,
                            "video_timestamp": round(ts, 3), "direction": direction, "bbox": det.as_list()})

                # ---- compute running density from actual detections & configured road thresholds
                obs_min = max(ts, 1.0) / 60.0
                live_flow = res.total / obs_min if ts > 0.2 else 0.0
                live_density = classify_density(live_flow, cfg.low_threshold, cfg.high_threshold) or "Low"
                if cfg.recording_start_dt is not None:
                    from datetime import timedelta
                    ts_str = (cfg.recording_start_dt + timedelta(seconds=ts)).strftime("%Y-%m-%d %H:%M:%S")
                elif cfg.recording_timestamp_str:
                    ts_str = f"{cfg.recording_timestamp_str} +{ts:05.1f}s"
                else:
                    ts_str = f"T+{ts:05.1f}s"

                # ---- render overlays directly on the frame
                draw_counting_line(frame, cfg.line_orientation, line_px, flash=flash > 0, thickness=thickness)
                flash = max(0, flash - 1)
                for det in detections:
                    draw_detection(frame, det, thickness=thickness, scale=0.5 * scale,
                                   counted=det.track_id in counter.counted)
                draw_hud(frame, res.counts, res.total, frame_idx + 1, total_frames, scale=scale,
                         road_name=cfg.road_name, camera_label=cfg.camera_label,
                         timestamp_str=ts_str, density_level=live_density, flow_per_min=live_flow)
                writer.write(frame)
                res.frames_processed += 1

                if not thumb_saved and (detections or frame_idx > fps * 2):
                    cv2.imwrite(res.thumbnail_path, frame)
                    thumb_saved = True

                if raw is not None:
                    name = f"frame_{frame_idx:06d}.jpg"
                    cv2.imwrite(os.path.join(cfg.annotation_dir, name), raw, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if cfg.snapshot_dir:
                        cv2.imwrite(os.path.join(cfg.snapshot_dir, name), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    res.annotation_frames.append({
                        "frame_number": frame_idx, "video_timestamp": round(ts, 3), "filename": name,
                        "width": width, "height": height,
                        "detections": [{"vehicle_class": d.vehicle_class, "confidence": d.confidence,
                                        "track_id": d.track_id, "bbox": d.as_list()} for d in detections]})
                    next_capture_ts = ts + float(cfg.annotation_interval)

                elapsed = time.time() - t0
                self.on_frame(frame=frame, frame_idx=frame_idx + 1, total_frames=total_frames,
                              counts=dict(res.counts), total=res.total,
                              proc_fps=res.frames_processed / elapsed if elapsed > 0 else 0,
                              unique_tracks=len(track_stats), frame_detections=res.frame_detections,
                              video_ts=ts, preview_max_width=cfg.preview_max_width,
                              density=live_density, flow_per_min=round(live_flow, 2))

            if not thumb_saved and res.frames_processed:
                cv2.imwrite(res.thumbnail_path, frame)
            res.duration_seconds = round((frame_idx + 1) / fps, 3) if frame_idx >= 0 else 0
            for tid, st in track_stats.items():
                res.tracks[tid] = {"vehicle_class": class_votes[tid].most_common(1)[0][0],
                                   "max_confidence": round(st["max_conf"], 4),
                                   "avg_confidence": round(st["sum_conf"] / max(1, st["n"]), 4),
                                   "first_frame": st["first"], "last_frame": st["last"], "frames_seen": st["n"],
                                   "crossed_line": tid in counter.counted}
            res.output_path = cfg.output_path
            return res
        finally:
            cap.release()
            if writer is not None:
                writer.release()


# ---------------------------------------------------------------------------- browser playback
def ffmpeg_executable():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def transcode_for_browser(src_path, dst_path):
    """Convert OpenCV's mp4v output into browser-playable H.264 MP4. Returns True on success."""
    exe = ffmpeg_executable()
    if not exe:
        return False
    cmd = [exe, "-y", "-loglevel", "error", "-i", src_path, "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", dst_path]
    try:
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.run(cmd, capture_output=True, timeout=60 * 60, creationflags=flags)
        return proc.returncode == 0 and os.path.exists(dst_path) and os.path.getsize(dst_path) > 0
    except Exception:
        return False


def encode_preview_jpeg(frame, max_width=960, quality=78):
    h, w = frame.shape[:2]
    if w > max_width:
        frame = cv2.resize(frame, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None
