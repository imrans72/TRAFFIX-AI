"""Dataset export: YOLO format (images/labels/data.yaml) + COCO JSON in a single ZIP."""
import io
import json
import os
import zipfile
from datetime import datetime

from ..models import DATASET_CLASS_IDS, VEHICLE_CLASSES, Annotation, ExtractedFrame


def exportable_annotations(frame, include_pending=False):
    q = frame.annotations.filter(Annotation.is_deleted.is_(False))
    if include_pending:
        q = q.filter(Annotation.status != "rejected")
    else:
        q = q.filter(Annotation.status == "confirmed")
    return q.all()


def build_dataset_zip(app, sessions, include_pending=False):
    """Return (bytes, stats). Only human-confirmed annotations on confirmed frames by default."""
    buf = io.BytesIO()
    coco = {"info": {"description": "TRAFFIX AI vehicle dataset", "date_created": datetime.now().isoformat(),
                     "version": "1.0"},
            "licenses": [], "images": [], "annotations": [],
            "categories": [{"id": i + 1, "name": n, "supercategory": "vehicle"} for i, n in enumerate(VEHICLE_CLASSES)]}
    stats = {"images": 0, "annotations": 0}
    ann_id = 1
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for session in sessions:
            q = ExtractedFrame.query.filter_by(session_id=session.id)
            if not include_pending:
                q = q.filter(ExtractedFrame.review_status == "confirmed")
            for frame in q.order_by(ExtractedFrame.frame_number):
                anns = exportable_annotations(frame, include_pending)
                src = os.path.join(app.config["FRAMES_DIR"], frame.filename)
                if not os.path.isfile(src):
                    continue
                stem = f"s{session.id}_f{frame.frame_number:06d}"
                zf.write(src, f"images/train/{stem}.jpg")
                lines = []
                w, h = float(frame.width), float(frame.height)
                stats["images"] += 1
                image_id = stats["images"]
                coco["images"].append({"id": image_id, "file_name": f"images/train/{stem}.jpg",
                                       "width": frame.width, "height": frame.height})
                for a in anns:
                    x1, y1 = max(0.0, min(a.x1, a.x2)), max(0.0, min(a.y1, a.y2))
                    x2, y2 = min(w, max(a.x1, a.x2)), min(h, max(a.y1, a.y2))
                    bw, bh = x2 - x1, y2 - y1
                    if bw <= 1 or bh <= 1:
                        continue
                    cid = DATASET_CLASS_IDS[a.vehicle_class]
                    lines.append(f"{cid} {(x1 + bw / 2) / w:.6f} {(y1 + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
                    coco["annotations"].append({"id": ann_id, "image_id": image_id, "category_id": cid + 1,
                                                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                                                "area": round(bw * bh, 2), "iscrowd": 0})
                    ann_id += 1
                    stats["annotations"] += 1
                zf.writestr(f"labels/train/{stem}.txt", "\n".join(lines) + ("\n" if lines else ""))
        zf.writestr("classes.txt", "\n".join(VEHICLE_CLASSES) + "\n")
        zf.writestr("data.yaml", "path: .\ntrain: images/train\nval: images/train\n"
                                 f"nc: {len(VEHICLE_CLASSES)}\nnames: {json.dumps(VEHICLE_CLASSES)}\n")
        zf.writestr("annotations_coco.json", json.dumps(coco, indent=1))
        zf.writestr("README.txt",
                    "TRAFFIX AI dataset export\n"
                    f"Generated: {datetime.now():%Y-%m-%d %H:%M}\n"
                    f"Images: {stats['images']}  Annotations: {stats['annotations']}\n"
                    + ("Contains ONLY human-confirmed annotations.\n" if not include_pending else
                       "WARNING: includes unreviewed AI predictions (pending) — not human verified.\n"))
    return buf.getvalue(), stats
