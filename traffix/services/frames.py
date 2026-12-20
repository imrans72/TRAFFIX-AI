"""On-demand frame extraction (interval / timestamps) with real YOLO pre-annotation."""
import os

import cv2

from ..extensions import db
from ..models import Annotation, ExtractedFrame


def extract_frames(app, session, method="interval", interval_seconds=5.0, timestamps=None,
                   max_frames=200, detector=None):
    """Extract frames from the ORIGINAL video and pre-annotate them with YOLO (pending review).

    Returns number of newly created frames.
    """
    video = session.video
    path = os.path.join(app.config["UPLOAD_DIR"], video.stored_filename)
    if not os.path.isfile(path):
        raise RuntimeError("Original video file not found.")
    out_dir = os.path.join(app.config["FRAMES_DIR"], f"session_{session.id}")
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise RuntimeError("Unable to open video.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if method == "timestamp":
            targets = sorted({int(round(float(t) * fps)) for t in (timestamps or []) if float(t) >= 0})
        else:
            step = max(1, int(round(float(interval_seconds) * fps)))
            targets = list(range(0, total, step))
        targets = [t for t in targets if total == 0 or t < total][:max_frames]
        existing = {f.frame_number for f in ExtractedFrame.query.filter_by(session_id=session.id)}

        if detector is None:
            from .detection import YoloByteTracker
            detector = YoloByteTracker(app.config["MODEL_PATH"], conf=session.confidence_threshold,
                                       iou=session.iou_threshold, device=app.config["INFERENCE_DEVICE"],
                                       imgsz=app.config["INFERENCE_IMGSZ"]).predict
        created = 0
        for fn in targets:
            if fn in existing:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
            ok, frame = cap.read()
            if not ok:
                continue
            name = f"frame_{fn:06d}.jpg"
            cv2.imwrite(os.path.join(out_dir, name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            h, w = frame.shape[:2]
            ef = ExtractedFrame(session_id=session.id, frame_number=fn, video_timestamp=round(fn / fps, 3),
                                filename=f"session_{session.id}/{name}", width=w, height=h,
                                extraction_method=method, review_status="pending")
            db.session.add(ef)
            db.session.flush()
            for d in detector(frame):
                db.session.add(Annotation(frame_id=ef.id, vehicle_class=d.vehicle_class, x1=d.x1, y1=d.y1,
                                          x2=d.x2, y2=d.y2, confidence=round(d.confidence, 4),
                                          track_id=d.track_id, source="ai", status="pending"))
            created += 1
        db.session.commit()
        return created
    finally:
        cap.release()
