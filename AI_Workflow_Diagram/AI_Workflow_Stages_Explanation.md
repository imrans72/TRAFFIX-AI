# AI WORKFLOW OF TRAFFIX AI

**Project:** TRAFFIX AI — Intelligent Vision. Smarter Roads. Safer Cities.  
**Scope:** Artificial Intelligence & Machine Learning (AI/ML) Lifecycle  
**Core AI Stack:** Ultralytics YOLOv8 (`yolov8n.pt`), ByteTrack (`bytetrack.yaml`), OpenCV (`cv2`), NumPy, and Flask Background Worker (`JobManager`)

---

## Overview

This document explains the **10-stage Artificial Intelligence and Machine Learning (AI/ML) lifecycle** implemented in **TRAFFIX AI**. Rather than describing the general web application, database schema, or user roles, this workflow focuses strictly on how computer vision, deep learning inference, multi-object tracking, virtual-line counting, and human-in-the-loop dataset improvement operate inside the codebase.

---

## Stage-by-Stage AI Lifecycle Explanation

### 1. Problem Identification
- **Traffic Monitoring & Vehicle Detection Problem:** Manual monitoring of urban road corridors via CCTV footage is error-prone and cannot scale to quantify multi-class vehicle volumes or road congestion in real time. Furthermore, simple frame-by-frame object detection counts the same vehicle multiple times across consecutive frames.
- **AI Objective:** Automate vehicle detection across four target classes (**Car, Motorcycle, Bus, and Truck**), maintain persistent vehicle identities across frames, count each vehicle **at most once** when crossing a configurable virtual line, and classify road traffic density (**Low, Medium, High**) from observed vehicle flow per minute.
- **Source Reference:** [`traffix/models.py`](../traffix/models.py), [`traffix/services/detection.py`](../traffix/services/detection.py)

---

### 2. Data Collection
- **Traffic Video Acquisition:** Traffic video recordings in `MP4`, `AVI`, `MOV`, or `MKV` formats (up to `2048 MB`) are collected and uploaded through the analysis upload pipeline (`upload_post()`).
- **Container & Stream Validation:** Before AI processing, `sniff_video_signature()` verifies binary magic bytes (`ftyp`/`moov` for ISO MP4/MOV, `RIFF`/`AVI`, or `EBML` for MKV), and `probe_video()` opens the stream with `cv2.VideoCapture` to extract resolution (`width`, `height`), frame rate (`fps`, defaulting to `25.0` if out of bounds), `total_frames`, `duration_seconds`, and an unannotated preview frame (`config_preview.jpg`) used for positioning the counting line.
- **Source Reference:** [`traffix/utils.py`](../traffix/utils.py), [`traffix/blueprints/analysis.py`](../traffix/blueprints/analysis.py)

---

### 3. Data Preparation
- **Frame Extraction with OpenCV:** During analysis execution (`VideoAnalyzer.run()`), `cv2.VideoCapture.read()` decodes sequential `BGR` frames (`numpy.ndarray`) from the video stream. On-demand frame extraction (`extract_frames()`) also seeks directly to target frames via `cv2.CAP_PROP_POS_FRAMES` using interval or timestamp sampling.
- **Frame Stride Filtering:** A configurable `frame_stride` (`1` to `5`, default `1`) filters frames (`if frame_idx % stride: continue`) to balance temporal resolution against CPU inference speed.
- **YOLOv8 Input Preprocessing:** Each selected frame is passed to the Ultralytics YOLOv8 preprocessing pipeline, which resizes (letterboxes) and normalizes the image to the configured inference resolution `INFERENCE_IMGSZ = 640` (`640x640` tensor).
- **Source Reference:** [`traffix/services/detection.py`](../traffix/services/detection.py), [`traffix/services/frames.py`](../traffix/services/frames.py), [`config.py`](../config.py)

---

### 4. AI Model Development / Selection
- **Pretrained YOLOv8n Architecture:** TRAFFIX AI uses the official **pretrained Ultralytics YOLOv8 Nano (`models/yolov8n.pt`)** single-stage object detection model trained on the MS COCO dataset. **No custom model training from scratch is performed in the application.**
- **Target Vehicle Class Filtering:** The wrapper class `YoloByteTracker` maps and filters predictions strictly to the four COCO vehicle class IDs defined in `COCO_VEHICLE_IDS`:
  - `2`: `car`
  - `3`: `motorcycle`
  - `5`: `bus`
  - `7`: `truck`
- **Multi-Object Tracker Selection:** YOLOv8n is paired with **ByteTrack** (`bytetrack.yaml`) to associate high- and low-confidence bounding boxes across consecutive frames.
- **Source Reference:** [`config.py`](../config.py), [`traffix/models.py`](../traffix/models.py), [`traffix/services/detection.py`](../traffix/services/detection.py)

---

### 5. Model Training / Configuration (Pretrained Model Loading & Configuration)
- **Pretrained Weight Loading:** Since TRAFFIX AI relies on a pretrained YOLOv8n checkpoint, this stage loads `models/yolov8n.pt` via `ultralytics.YOLO(model_path)` inside `YoloByteTracker.__init__()` on the configured `INFERENCE_DEVICE` (`cpu` by default).
- **Inference & Counting Hyperparameters:** Each `AnalysisSession` configures the AI pipeline prior to execution:
  - **Confidence Threshold (`conf`):** Default `0.35` (clamped between `0.05` and `0.95`).
  - **NMS IoU Threshold (`iou`):** Default `0.45` (clamped between `0.10` and `0.95`).
  - **Inference Image Size (`imgsz`):** `640`.
  - **Virtual Counting Line:** `line_orientation` (`horizontal` or `vertical`), `line_position` (default `0.60` of frame height/width), and `count_direction` (`both`, `forward`, or `reverse`).
- **Source Reference:** [`config.py`](../config.py), [`traffix/blueprints/analysis.py`](../traffix/blueprints/analysis.py), [`traffix/services/detection.py`](../traffix/services/detection.py)

---

### 6. Model Testing and Detection
- **Frame-Level YOLOv8 Inference:**
  - For continuous video analysis, `YoloByteTracker.__call__()` runs `self.model.track(frame, persist=True, conf=self.conf, iou=self.iou, classes=list(self.class_map.keys()), device=self.device, imgsz=self.imgsz, tracker=self.tracker, verbose=False)`.
  - For single-frame pre-annotation, `YoloByteTracker.predict()` runs `self.model.predict(...)` without tracking state.
- **Bounding Box & Score Generation:** `YoloByteTracker._parse()` extracts tensor outputs (`boxes.xyxy`, `boxes.cls`, `boxes.conf`, and `boxes.id`) on CPU/NumPy and instantiates structured `Detection(x1, y1, x2, y2, vehicle_class, confidence, track_id)` objects with computed center coordinates `((x1 + x2) / 2, (y1 + y2) / 2)`.
- **Source Reference:** [`traffix/services/detection.py`](../traffix/services/detection.py)

---

### 7. Object Tracking and Analysis
- **Persistent Tracking & Class Stabilization:** ByteTrack assigns a unique `track_id` to each physical vehicle across frames. To prevent class flickering between frames, `VideoAnalyzer` accumulates confidence-weighted votes per `track_id` (`class_votes[track_id][vehicle_class] += confidence`) and assigns the majority-voted class (`most_common(1)`).
- **Unique Virtual-Line Crossing Logic:** `LineCrossingCounter.update(track_id, center)` checks whether a vehicle's center point crosses from one side of the virtual line (`prev_side`) to the opposite side (`side`) matching `count_direction`. It also includes a **parallel-motion fallback** (`_parallel_motion`) that counts confirmed tracks Observed `>= 5` times (`PARALLEL_MIN_OBS = 5`) that travel `>= 15%` (`PARALLEL_MIN_TRAVEL = 0.15`) of the frame span parallel to the counting line. Each `track_id` is added to `self.counted` so no vehicle is ever counted twice.
- **Traffic Flow & Density Classification:** After video completion, `jobs._persist_results()` computes vehicle flow rate (`flow_per_minute = total_vehicles / (duration_seconds / 60.0)`) and calls `classify_density(flow, road.low_threshold, road.high_threshold)` to classify congestion as **Low** (`< low_threshold`, default `10` veh/min), **Medium**, or **High** (`>= high_threshold`, default `30` veh/min).
- **Source Reference:** [`traffix/services/detection.py`](../traffix/services/detection.py), [`traffix/services/jobs.py`](../traffix/services/jobs.py), [`traffix/utils.py`](../traffix/utils.py)

---

### 8. Model Deployment / Integration
- **Flask Background Worker Pipeline:** The AI vision engine is integrated into the Flask application through a single daemon worker thread (`JobManager` in `traffix/services/jobs.py`) that consumes queued `AnalysisSession` IDs sequentially so CPU inference remains stable.
- **OpenCV Visual Rendering & Live MJPEG Streaming:** On every processed frame, OpenCV draws green bounding boxes (`draw_detection`), class/confidence/ID labels (`draw_label`), the virtual counting line with crossing flash (`draw_counting_line`), and the top telemetry HUD bar (`draw_hud`). Annotated frames are encoded via `encode_preview_jpeg()` into the in-memory `LiveRegistry` and streamed live via `/analysis/<session_id>/stream` (`multipart/x-mixed-replace`).
- **Browser Transcoding & Database Persistence:** `cv2.VideoWriter` writes `annotated_raw.mp4` (`mp4v`), which `transcode_for_browser()` converts via FFmpeg (`libx264`, `yuv420p`, `+faststart`) into `annotated.mp4`. All `CrossingEvent`, `TrackedVehicle`, `TrafficStatistic`, `ExtractedFrame`, and AI `Annotation` rows are persisted in SQLite.
- **Source Reference:** [`traffix/services/jobs.py`](../traffix/services/jobs.py), [`traffix/services/detection.py`](../traffix/services/detection.py), [`traffix/blueprints/analysis.py`](../traffix/blueprints/analysis.py)

---

### 9. Monitoring and Optimization
- **Real-Time AI Telemetry Monitoring:** During inference, `on_frame()` computes and publishes real-time performance metrics to `LiveRegistry` and updates SQLite every second (`processing_fps`, `frames_processed`, `progress %`, `unique_tracks`, `frame_detections`, and per-class crossing counts), polled via `/analysis/<session_id>/status` and heartbeat-tracked in `ProcessingJob.heartbeat_at`.
- **Inference & Runtime Optimization:** Administrators optimize throughput and detection accuracy using `frame_stride` (`1–5`) to speed up CPU inference, downscaled live JPEG previews (`preview_max_width = 960`, JPEG quality `78`), and tunable `confidence_threshold` and `iou_threshold` parameters.
- **Result Evaluation & Approval:** Completed AI sessions are evaluated by administrators (`/analysis/<session_id>/approve`) and marked `approved` or `rejected` before analytics or police notices are published.
- **Source Reference:** [`traffix/services/jobs.py`](../traffix/services/jobs.py), [`traffix/blueprints/analysis.py`](../traffix/blueprints/analysis.py)

---

### 10. Repeat / Continuous Improvement
- **Human-in-the-Loop Annotation Verification:** Candidate frames captured during live tracking (`annotation_interval`) or extracted on demand (`extract_frames()`) store YOLOv8 predictions in the `annotations` table with `source="ai"` and `status="pending"`. In the Annotation Workspace (`/annotations`), human reviewers confirm, reject, resize, relabel, or draw missing bounding boxes, recording an immutable audit trail in `AnnotationReview`.
- **Verified Dataset Export (YOLO & COCO Formats):** `build_dataset_zip()` in `traffix/services/dataset.py` packages human-confirmed frames and normalized labels into a downloadable ZIP archive containing **YOLO format** (`images/train/`, `labels/train/`, `classes.txt`, `data.yaml`) and **COCO JSON** (`annotations_coco.json`).
- **Iterative Re-Run & Future Model Fine-Tuning:** Administrators can re-configure thresholds/counting lines and trigger `/analysis/<session_id>/rerun` for immediate improvement, or use the exported YOLO/COCO dataset to fine-tune future custom YOLOv8 weights and load them via `TRAFFIX_MODEL_PATH`, completing the continuous AI improvement cycle.
- **Source Reference:** [`traffix/blueprints/annotations.py`](../traffix/blueprints/annotations.py), [`traffix/services/dataset.py`](../traffix/services/dataset.py), [`traffix/services/frames.py`](../traffix/services/frames.py)
