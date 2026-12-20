import os
import math

os.environ["MPLCONFIGDIR"] = os.path.join(os.environ.get("TEMP", "."), "mplconfig")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

out_dir = r"D:\Traffixai\AI_Workflow_Diagram"
os.makedirs(out_dir, exist_ok=True)

# 10 Stages of the AI Lifecycle in TRAFFIX AI (Strictly verified against source code)
stages = [
    {
        "num": "01",
        "circle_lines": ["1. Problem", "Identification"],
        "color": "#1E66C8",       # Professional Blue
        "light_bg": "#F2F7FD",
        "border": "#1E66C8",
        "card_title": "1. Problem Identification",
        "bullets": [
            "Traffic monitoring & congestion problem",
            "Multi-class detection (Car, Moto, Bus, Truck)",
            "Avoid duplicate frame-by-frame counting"
        ]
    },
    {
        "num": "02",
        "circle_lines": ["2. Data", "Collection"],
        "color": "#E67E22",       # Professional Orange
        "light_bg": "#FEF7F0",
        "border": "#E67E22",
        "card_title": "2. Data Collection",
        "bullets": [
            "Upload road footage (MP4, AVI, MOV, MKV)",
            "Validate magic bytes & probe stream",
            "Acquire video frames via cv2.VideoCapture"
        ]
    },
    {
        "num": "03",
        "circle_lines": ["3. Data", "Preparation"],
        "color": "#27AE60",       # Professional Green
        "light_bg": "#F1FAF4",
        "border": "#27AE60",
        "card_title": "3. Data Preparation",
        "bullets": [
            "Decode BGR frames using OpenCV (cv2.read)",
            "Apply configurable frame stride (1 to 5)",
            "Resize & normalize to 640x640 tensor"
        ]
    },
    {
        "num": "04",
        "circle_lines": ["4. AI Model", "Selection"],
        "color": "#8E44AD",       # Professional Purple
        "light_bg": "#F8F3FA",
        "border": "#8E44AD",
        "card_title": "4. AI Model Selection",
        "bullets": [
            "Pretrained Ultralytics YOLOv8n (yolov8n.pt)",
            "COCO vehicle classes: IDs {2, 3, 5, 7}",
            "Paired with ByteTrack (bytetrack.yaml)"
        ]
    },
    {
        "num": "05",
        "circle_lines": ["5. Model", "Configuration"],
        "color": "#455A64",       # Professional Slate Grey
        "light_bg": "#F4F6F7",
        "border": "#455A64",
        "card_title": "5. Model Loading & Configuration",
        "bullets": [
            "Load pretrained weights (no custom training)",
            "Configure Confidence (0.35) & IoU (0.45)",
            "Set virtual counting line (0.60) & CPU device"
        ]
    },
    {
        "num": "06",
        "circle_lines": ["6. Testing", "& Detection"],
        "color": "#1E66C8",       # Professional Blue
        "light_bg": "#F2F7FD",
        "border": "#1E66C8",
        "card_title": "6. Model Testing & Detection",
        "bullets": [
            "Run YOLOv8 inference (model.track / predict)",
            "Detect Car, Motorcycle, Bus & Truck boxes",
            "Extract [x1,y1,x2,y2], class & confidence"
        ]
    },
    {
        "num": "07",
        "circle_lines": ["7. Tracking", "& Analysis"],
        "color": "#E67E22",       # Professional Orange
        "light_bg": "#FEF7F0",
        "border": "#E67E22",
        "card_title": "7. Object Tracking & Analysis",
        "bullets": [
            "Persistent ByteTrack IDs & majority class vote",
            "LineCrossingCounter + parallel fallback (15%)",
            "Compute flow/min & Density (Low/Med/High)"
        ]
    },
    {
        "num": "08",
        "circle_lines": ["8. Model", "Deployment"],
        "color": "#27AE60",       # Professional Green
        "light_bg": "#F1FAF4",
        "border": "#27AE60",
        "card_title": "8. Model Deployment & Integration",
        "bullets": [
            "Integrated in Flask via background JobManager",
            "OpenCV HUD overlays & live MJPEG stream",
            "FFmpeg H.264 MP4 transcoding & SQLite storage"
        ]
    },
    {
        "num": "09",
        "circle_lines": ["9. Monitoring", "& Optimization"],
        "color": "#8E44AD",       # Professional Purple
        "light_bg": "#F8F3FA",
        "border": "#8E44AD",
        "card_title": "9. Monitoring & Optimization",
        "bullets": [
            "Live telemetry (Processing FPS, progress, tracks)",
            "Tune frame stride, Confidence & IoU thresholds",
            "Admin review & approval of detection results"
        ]
    },
    {
        "num": "10",
        "circle_lines": ["10. Repeat /", "Improvement"],
        "color": "#455A64",       # Professional Slate Grey
        "light_bg": "#F4F6F7",
        "border": "#455A64",
        "card_title": "10. Continuous Improvement",
        "bullets": [
            "Human-in-the-loop frame annotation review",
            "Export verified YOLO & COCO JSON datasets",
            "Re-run sessions or fine-tune future models"
        ]
    }
]

fig, ax = plt.subplots(figsize=(22, 16), dpi=300)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

ax.set_xlim(-13.8, 13.8)
ax.set_ylim(-9.8, 10.4)
ax.set_aspect("equal")
ax.axis("off")

# Outer border frame (MCA Documentation Style)
outer_border = FancyBboxPatch(
    (-13.5, -9.5), 27.0, 19.6,
    boxstyle="round,pad=0.05,rounding_size=0.15",
    linewidth=2.2, edgecolor="#1F2937", facecolor="white", zorder=0
)
ax.add_patch(outer_border)

# Header banner line & titles
ax.text(0, 9.55, "AI WORKFLOW OF TRAFFIX AI",
        ha="center", va="center", fontsize=22, fontweight="bold",
        color="#0F172A", fontfamily="DejaVu Sans")
ax.text(0, 9.02, "Artificial Intelligence & Machine Learning Lifecycle (YOLOv8n + ByteTrack + OpenCV Vision Engine)",
        ha="center", va="center", fontsize=12.5, fontweight="bold",
        color="#475569", fontfamily="DejaVu Sans")
ax.plot([-12.8, 12.8], [8.65, 8.65], color="#CBD5E1", linewidth=1.5, zorder=1)

# Center Hub (Cyclic AI Core)
center_y = -0.35
hub_outer = Circle((0, center_y), 2.15, facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=2.0, linestyle="--", zorder=2)
hub_inner = Circle((0, center_y), 1.82, facecolor="#0F172A", edgecolor="#1E66C8", linewidth=3.5, zorder=3)
ax.add_patch(hub_outer)
ax.add_patch(hub_inner)

ax.text(0, center_y + 0.50, "TRAFFIX AI", ha="center", va="center",
        fontsize=15, fontweight="bold", color="#FFFFFF", fontfamily="DejaVu Sans", zorder=4)
ax.text(0, center_y + 0.05, "AI / ML", ha="center", va="center",
        fontsize=12.5, fontweight="bold", color="#38BDF8", fontfamily="DejaVu Sans", zorder=4)
ax.text(0, center_y - 0.32, "LIFECYCLE", ha="center", va="center",
        fontsize=12.5, fontweight="bold", color="#38BDF8", fontfamily="DejaVu Sans", zorder=4)
ax.text(0, center_y - 0.75, "YOLOv8n • ByteTrack • OpenCV", ha="center", va="center",
        fontsize=8.2, fontweight="normal", color="#E2E8F0", fontfamily="DejaVu Sans", zorder=4)

# Circular Node Layout Parameters
R_ring = 4.60
R_node = 1.05

# Subtle dashed guide ring connecting all nodes
guide_ring = Circle((0, center_y), R_ring, facecolor="none", edgecolor="#E2E8F0",
                    linewidth=2.0, linestyle=":", zorder=1)
ax.add_patch(guide_ring)

angles_deg = [90 - i * 36 for i in range(10)]
node_coords = []

for deg in angles_deg:
    rad = math.radians(deg)
    nx = R_ring * math.cos(rad)
    ny = center_y + R_ring * math.sin(rad)
    node_coords.append((nx, ny, deg))

# Draw 10 Colored Circular Nodes
for idx, st in enumerate(stages):
    nx, ny, deg = node_coords[idx]
    
    # Soft drop shadow
    shadow = Circle((nx + 0.06, ny - 0.06), R_node, facecolor="#CBD5E1", edgecolor="none", alpha=0.55, zorder=3)
    ax.add_patch(shadow)
    
    # Main colored circle
    circle = Circle((nx, ny), R_node, facecolor=st["color"], edgecolor="#FFFFFF", linewidth=3.0, zorder=4)
    ax.add_patch(circle)
    
    # Outer accent ring around circle
    ring = Circle((nx, ny), R_node + 0.05, facecolor="none", edgecolor=st["color"], linewidth=1.5, alpha=0.85, zorder=4)
    ax.add_patch(ring)
    
    # Short label inside circle
    lines = st["circle_lines"]
    if len(lines) == 2:
        ax.text(nx, ny + 0.17, lines[0], ha="center", va="center",
                fontsize=9.2, fontweight="bold", color="white", fontfamily="DejaVu Sans", zorder=5)
        ax.text(nx, ny - 0.17, lines[1], ha="center", va="center",
                fontsize=9.2, fontweight="bold", color="white", fontfamily="DejaVu Sans", zorder=5)

# Draw Directional Curved Arrows Between Adjacent Circular Nodes (Continuous Cycle 1 -> 2 -> ... -> 10 -> 1)
for i in range(10):
    j = (i + 1) % 10
    deg_i = angles_deg[i]
    deg_j = angles_deg[j]
    
    # Start slightly after node i along the circle, end slightly before node j
    offset_deg = 14.5
    start_rad = math.radians(deg_i - offset_deg)
    end_rad = math.radians(deg_j + offset_deg)
    
    sx = R_ring * math.cos(start_rad)
    sy = center_y + R_ring * math.sin(start_rad)
    ex = R_ring * math.cos(end_rad)
    ey = center_y + R_ring * math.sin(end_rad)
    
    arrow = FancyArrowPatch(
        (sx, sy), (ex, ey),
        connectionstyle="arc3,rad=-0.10",
        arrowstyle="-|>,head_length=8,head_width=5.5",
        color="#1E293B",
        linewidth=2.3,
        zorder=6
    )
    ax.add_patch(arrow)

# Callout Box Coordinates for Each Stage (Carefully placed around the circle with zero overlap)
card_w = 5.30
card_h = 1.62

# Custom (center_x, center_y) for each stage's callout card
card_positions = [
    (0.0,   7.45),   # 01: Top (90 deg)
    (8.85,  5.55),   # 02: Top-Right Upper (54 deg)
    (9.90,  1.65),   # 03: Right Upper (18 deg)
    (9.90, -2.35),   # 04: Right Lower (-18 deg)
    (8.85, -6.25),   # 05: Bottom-Right Lower (-54 deg)
    (0.0,  -7.98),   # 06: Bottom (-90 deg)
    (-8.85, -6.25),  # 07: Bottom-Left Lower (-126 deg)
    (-9.90, -2.35),  # 08: Left Lower (-162 deg)
    (-9.90,  1.65),  # 09: Left Upper (162 deg)
    (-8.85,  5.55),  # 10: Top-Left Upper (126 deg)
]

for idx, st in enumerate(stages):
    nx, ny, deg = node_coords[idx]
    cx, cy = card_positions[idx]
    
    # Connector line from circle outer edge to card edge
    rad = math.radians(deg)
    edge_x = nx + (R_node + 0.08) * math.cos(rad)
    edge_y = ny + (R_node + 0.08) * math.sin(rad)
    
    # Determine anchor point on card
    if idx == 0:
        anchor_x, anchor_y = cx, cy - card_h / 2.0
    elif idx == 5:
        anchor_x, anchor_y = cx, cy + card_h / 2.0
    elif idx in (1, 2, 3, 4):
        anchor_x, anchor_y = cx - card_w / 2.0, cy
    else:
        anchor_x, anchor_y = cx + card_w / 2.0, cy
        
    ax.plot([edge_x, anchor_x], [edge_y, anchor_y],
            color=st["color"], linewidth=1.6, linestyle="--", alpha=0.85, zorder=2)
    
    # Draw Callout Card
    card_x = cx - card_w / 2.0
    card_y = cy - card_h / 2.0
    card_patch = FancyBboxPatch(
        (card_x, card_y), card_w, card_h,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        linewidth=1.8, edgecolor=st["border"], facecolor=st["light_bg"], zorder=3
    )
    ax.add_patch(card_patch)
    
    # Left color accent bar inside card
    accent_bar = FancyBboxPatch(
        (card_x + 0.02, card_y + 0.04), 0.12, card_h - 0.08,
        boxstyle="round,pad=0.01,rounding_size=0.04",
        linewidth=0, facecolor=st["color"], zorder=4
    )
    ax.add_patch(accent_bar)
    
    # Card Title
    ax.text(card_x + 0.25, card_y + card_h - 0.28, st["card_title"],
            ha="left", va="center", fontsize=10.0, fontweight="bold",
            color=st["color"], fontfamily="DejaVu Sans", zorder=5)
    
    # Card Bullets
    for b_idx, bullet in enumerate(st["bullets"]):
        by = card_y + card_h - 0.64 - b_idx * 0.34
        ax.text(card_x + 0.27, by, f"• {bullet}",
                ha="left", va="center", fontsize=8.3, fontweight="normal",
                color="#1E293B", fontfamily="DejaVu Sans", zorder=5)

# Footer Legend / Color Key
ax.plot([-12.8, 12.8], [-8.95, -8.95], color="#CBD5E1", linewidth=1.2, zorder=1)
legend_items = [
    ("#1E66C8", "Blue: Problem & Inference (Stages 1, 6)"),
    ("#E67E22", "Orange: Data & Tracking (Stages 2, 7)"),
    ("#27AE60", "Green: Prep & Deployment (Stages 3, 8)"),
    ("#8E44AD", "Purple: Model & Monitoring (Stages 4, 9)"),
    ("#455A64", "Grey: Config & Improvement (Stages 5, 10)"),
]
start_lx = -12.3
for l_color, l_text in legend_items:
    dot = Circle((start_lx, -9.23), 0.11, facecolor=l_color, edgecolor="none", zorder=4)
    ax.add_patch(dot)
    ax.text(start_lx + 0.20, -9.23, l_text, ha="left", va="center",
            fontsize=8.3, fontweight="bold", color="#334155", fontfamily="DejaVu Sans")
    start_lx += 5.05

png_path = os.path.join(out_dir, "AI_Workflow_Diagram.png")
svg_path = os.path.join(out_dir, "AI_Workflow_Diagram.svg")

plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved PNG and SVG successfully.")
