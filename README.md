# TRAFFIX AI — AI-Powered Traffic Intelligence & Monitoring Platform

**Tagline:** *Intelligent Vision. Smarter Roads. Safer Cities.*

TRAFFIX AI is an enterprise-grade traffic analysis, computer vision, dataset verification, executive reporting, and police intelligence sharing platform built with Python, Flask, SQLAlchemy, Ultralytics YOLOv8 + ByteTrack, OpenCV, Chart.js, Pandas, Matplotlib, and ReportLab.

---

## 1. Key Capabilities

1. **Role-Based Access Control (RBAC)**
   - **Administrator Portal:** Full command center access including Road Intelligence CRUD, Video Upload & Configuration, Live YOLOv8 Processing Monitor, Data Annotation & Human Verification Workspace, Traffic Analytics, Five Executive PDF Reports, Police Notice Publication, Police Account Management, System Settings, and Security Audit Logs.
   - **Police Intelligence Portal:** Dedicated read-only monitoring dashboard for viewing administrator-published traffic notices, approved road-wise traffic counts, vehicle category distributions, density classifications, peak traffic periods, authorized processed-video evidence, shared PDF reports, and officer notice acknowledgements.

2. **Real YOLOv8 + ByteTrack Vehicle Detection & Unique Line-Crossing Engine**
   - Detects and tracks **Car, Motorcycle, Bus, and Truck** classes on CPU using Ultralytics YOLOv8 (`models/yolov8n.pt`) and ByteTrack (`bytetrack.yaml`).
   - Strictly separates **frame-level detections**, **unique tracked vehicles**, and **unique virtual-line crossing counts** so the same vehicle is never counted twice.
   - Draws **green bounding boxes**, vehicle category labels, confidence percentages, persistent tracking IDs, virtual counting line, and HUD telemetry directly onto the video frames using OpenCV.

3. **Live Video Processing Dashboard (`LIVE PROCESSING PREVIEW — UPLOADED TRAFFIC RECORDING`)**
   - Streams backend-rendered annotated frames continuously via a protected MJPEG endpoint (`/analysis/<id>/stream`) while the background worker processes the uploaded video.
   - Updates live telemetry (Total Vehicles, Cars, Motorcycles, Buses, Trucks, Frames Processed, Total Frames, Progress %, Processing FPS, Road, Recording Time, and Status) in real time via `/analysis/<id>/status`.
   - Transcodes the finished annotated video to H.264 MP4 (`yuv420p`, `faststart`) for native browser playback and authorized download.

4. **Data Annotation & Human Verification Workspace**
   - Extracts frames during processing or on demand (by interval or timestamps) and pre-annotates them with YOLOv8 (`pending` status — never auto-verified).
   - Interactive HTML5 canvas editor to confirm/reject annotations, change vehicle classes, resize/move bounding boxes, draw missing vehicles, delete false positives, and inspect the immutable reviewer audit history.
   - Exports human-verified datasets as a ZIP archive containing **YOLO format** (`images/train/`, `labels/train/`, `classes.txt`, `data.yaml`) and **COCO JSON** (`annotations_coco.json`).

5. **Five Branded Executive PDF Reports**
   - **Report 1:** Road-Wise Traffic Intelligence Report
   - **Report 2:** Time-Based Traffic Analysis Report
   - **Report 3:** Vehicle Classification Report
   - **Report 4:** Daily, Weekly & Monthly Traffic Trends Report
   - **Report 5:** Traffic Density & Congestion Monitoring Report

---

## 2. Quick Start (Windows / VS Code / CPU-Only)

```powershell
# 1. Navigate to the workspace
cd D:\Traffixai

# 2. (Optional) Install or verify dependencies
pip install -r requirements.txt

# 3. Run the automated test suite
pytest -v

# 4. Start the TRAFFIX AI server
python app.py
```

Open **`http://127.0.0.1:5000`** in your browser.

### Default Accounts
| Role | Username | Password | Portal |
|---|---|---|---|
| **Administrator** | `admin` | `Admin@123` (or legacy `admin123` if imported) | `/admin/dashboard` |
| **Police Officer** | `police` | `Police@123` | `/police/dashboard` |
