# full_updated_fire_dashboard_final.py
import streamlit as st
import cv2
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from pathlib import Path
from ultralytics import YOLO
import tempfile
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import os
from datetime import datetime
import time
from sklearn.metrics import precision_recall_curve, roc_curve, auc, average_precision_score, roc_auc_score
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

plt.rcParams.update({'figure.max_open_warning': 0})

# -------------------------- CONFIG --------------------------
st.set_page_config(page_title="🔥 Fire Detection Dashboard", layout="wide")
st.title("🔥 Fire Detection Dashboard - YOLO & Faster R-CNN Comparison")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Use the same paths you used previously (kept unchanged)
# --- Use the same paths you used previously (kept unchanged)
MODEL_FRCNN_PATH = Path(r"C:\Users\Lenovo\OneDrive\Desktop\FireDetectionDashboard\models\fasterrcnn_fire.pth")
MODEL_YOLO_PATH = "models/yolo_fire.pt"
INSTANCES_TEST_JSON = Path(r"C:\Users\Lenovo\OneDrive\Desktop\FireDetectionDashboard\fire_dataset_faster_rcnn\annotations\instances_test.json")
FFMPEG_PATH = r"C:\Users\Lenovo\OneDrive\Desktop\ffmpeg-2025-10-01-git-1a02412170-essentials_build\bin\ffmpeg.exe"
BASE_DIR = Path(__file__).resolve().parent

# -------------------------- UTILS --------------------------
def reencode_video(video_path: Path) -> Path:
    fixed_path = video_path.with_name(video_path.stem + "_streamlit.mp4")
    command = [
        FFMPEG_PATH, "-y", "-i", str(video_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-movflags", "+faststart", str(fixed_path)
    ]
    subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return fixed_path

def seconds_to_time(f, fps):
    return f"{int(f//fps):02d}:{int(f%fps):02d}"

def compute_fire_metrics(frames_fire_percent, fire_events, fps):
    avg_fire = float(np.mean(frames_fire_percent)) if frames_fire_percent else 0.0
    intervals = [(seconds_to_time(start, fps), seconds_to_time(end, fps), (end - start + 1) / fps) for start, end in fire_events]
    return avg_fire, intervals

# ---------- Plot helpers (they will optionally save to disk when save_path provided) ----------
def plot_fire_line_chart(yolo_percent, rcnn_percent, save_path: str = None):
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(yolo_percent, label='YOLO Fire %', color='#FFA726')
    ax.plot(rcnn_percent, label='Faster R-CNN Fire %', color='#66BB6A')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Fire Coverage %')
    ax.set_title('🔥 Fire Coverage Comparison Over Frames')
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig

def plot_fire_frame_pie(total_frames, fire_frames, model_name, save_path=None):
    fig, ax = plt.subplots(figsize=(4, 4))
    labels = [f"🔥 Fire Frames ({fire_frames})", f"🟢 No Fire Frames ({total_frames - fire_frames})"]
    sizes = [fire_frames, total_frames - fire_frames]
    colors = ['#FF7043', '#C8E6C9']
    ax.pie(sizes, labels=labels, colors=colors, startangle=90, autopct=lambda p: f"{p:.1f}%")
    ax.set_title(f"{model_name}: Fire vs Non-Fire Frames")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig

def plot_fire_interval_chart(intervals_yolo, intervals_rcnn, save_path: str = None):
    yolo_durations = [dur for _,_,dur in intervals_yolo]
    rcnn_durations = [dur for _,_,dur in intervals_rcnn]
    max_len = max(len(yolo_durations), len(rcnn_durations), 1)
    x = np.arange(max_len)
    fig, ax = plt.subplots(figsize=(10,4))
    if yolo_durations:
        ax.plot(x[:len(yolo_durations)], yolo_durations, label='YOLO Fire Duration (s)', color='#FFA726', marker='o')
    if rcnn_durations:
        ax.plot(x[:len(rcnn_durations)], rcnn_durations, label='Faster R-CNN Fire Duration (s)', color='#66BB6A', marker='o')
    ax.set_xlabel('Fire Event Index')
    ax.set_ylabel('Duration (s)')
    ax.set_title('🔥 Fire Interval Duration Comparison')
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig

def plot_performance_bar(yolo_metrics, rcnn_metrics, save_path: str = None):
    labels = ['Precision', 'Recall', 'mAP@0.5', 'mAP@0.5:0.95']
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8,5))
    ax.bar(x - width/2, yolo_metrics, width, label='YOLO', color='#FF9800')
    ax.bar(x + width/2, rcnn_metrics, width, label='Faster R-CNN', color='#4CAF50')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0,1)
    ax.set_ylabel('Score')
    ax.set_title('📊 Model Performance Comparison')
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig

# -------------------- Timeline (binary) --------------------
def plot_fire_timeline(fire_percent_yolo, fire_percent_rcnn, fps, save_path=None):
    total_frames = max(len(fire_percent_yolo), len(fire_percent_rcnn))
    time_axis = np.arange(total_frames) / fps
    yolo_binary = (np.array(fire_percent_yolo) > 0).astype(int)
    rcnn_binary = (np.array(fire_percent_rcnn) > 0).astype(int)
    fig, ax = plt.subplots(figsize=(10,3.5))
    ax.step(time_axis[:len(yolo_binary)], yolo_binary, where='post', label='YOLO', linewidth=1.5, color='#FFA726')
    ax.step(time_axis[:len(rcnn_binary)], rcnn_binary, where='post', label='Faster R-CNN', linewidth=1.5, color='#66BB6A')
    ax.set_xlabel("Time (s)")
    ax.set_yticks([0,1]); ax.set_yticklabels(['No Fire','Fire'])
    ax.set_title("🔥 Fire Detection Timeline (per frame)")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig

# -------------------- PR & ROC plotting --------------------
def plot_pr_curve(y_true, y_scores, label, save_path=None):
    if len(np.unique(y_true)) < 2:
        return None
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)
    fig, ax = plt.subplots(figsize=(6,5))
    ax.plot(recall, precision, label=f"{label} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve - {label}")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig, ap

def plot_roc_curve(y_true, y_scores, label, save_path=None):
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6,5))
    ax.plot(fpr, tpr, label=f"{label} (AUC={roc_auc:.3f})")
    ax.plot([0,1],[0,1], linestyle='--', alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve - {label}")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig, roc_auc

# -------------------- FPS & Inference Time Bar Chart --------------------
def plot_time_fps_bar(yolo_avg_time, rcnn_avg_time, save_path=None):
    labels = ['Avg Inference Time (s)', 'FPS (approx)']
    fig, ax = plt.subplots(figsize=(8,4))
    x = np.arange(2)
    widths = 0.35
    ax.bar(x - widths/2, [yolo_avg_time, 1.0/yolo_avg_time if yolo_avg_time>0 else 0], widths, label='YOLO', color='#FF9800')
    ax.bar(x + widths/2, [rcnn_avg_time, 1.0/rcnn_avg_time if rcnn_avg_time>0 else 0], widths, label='Faster R-CNN', color='#4CAF50')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_title('⚡ Avg Inference Time & FPS Comparison')
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig

# -------------------------- PDF Report Generator (reportlab) --------------------------
def generate_pdf_report(video_name, avg_fire_yolo, avg_fire_rcnn, intervals_yolo, intervals_rcnn,
                        yolo_vals, rcnn_vals, line_chart_path, pie_yolo_path, pie_rcnn_path,
                        interval_chart_path, perf_chart_path, timeline_chart_path,
                        pr_yolo_path, pr_rcnn_path, roc_yolo_path, roc_rcnn_path,
                        time_fps_path, summary_table_data, save_path):
    doc = SimpleDocTemplate(save_path, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    # Header
    elements.append(Paragraph("<b>🔥 Fire Detection Dashboard Report</b>", styles["Title"]))
    elements.append(Spacer(1, 8))
    elements.append(Paragraph(f"<b>Video File:</b> {video_name}", styles["Normal"]))
    elements.append(Paragraph(f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]))
    elements.append(Spacer(1, 8))

    # Summary statistics
    elements.append(Paragraph("<b>Summary</b>", styles["Heading2"]))
    elements.append(Paragraph(f"YOLO Avg Fire Coverage: {avg_fire_yolo:.2f} %", styles["Normal"]))
    elements.append(Paragraph(f"Faster R-CNN Avg Fire Coverage: {avg_fire_rcnn:.2f} %", styles["Normal"]))
    elements.append(Spacer(1, 8))

    # Summary table (as provided)
    elements.append(Paragraph("<b>📊 Summary Table</b>", styles["Heading2"]))
    summary_table = Table(summary_table_data, colWidths=[180, 120, 120])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
        ('GRID', (0,0), (-1,-1), 0.5, colors.black),
        ('ALIGN', (0,0), (-1,-1), 'CENTER')
    ]))
    elements.append(summary_table)
    elements.append(Spacer(1, 12))

    # Performance table
    elements.append(Paragraph("<b>📊 Model Performance Metrics</b>", styles["Heading2"]))
    data = [
        ["Metric", "YOLO", "Faster R-CNN"],
        ["Precision", f"{yolo_vals[0]:.3f}", f"{rcnn_vals[0]:.3f}"],
        ["Recall", f"{yolo_vals[1]:.3f}", f"{rcnn_vals[1]:.3f}"],
        ["mAP@0.5", f"{yolo_vals[2]:.3f}", f"{rcnn_vals[2]:.3f}"],
        ["mAP@0.5:0.95", f"{yolo_vals[3]:.3f}", f"{rcnn_vals[3]:.3f}"]
    ]
    table = Table(data, colWidths=[140, 100, 100])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
        ('GRID', (0,0), (-1,-1), 0.5, colors.black),
        ('ALIGN', (0,0), (-1,-1), 'CENTER')
    ]))
    elements.append(table)
    elements.append(Spacer(1, 12))

    # Insert charts (check existence before adding)
    for title, path in [
        ("🔥 Fire Coverage Comparison (line)", line_chart_path),
        ("🔥 YOLO Pie - Fire vs Non-Fire", pie_yolo_path),
        ("🔥 Faster R-CNN Pie - Fire vs Non-Fire", pie_rcnn_path),
        ("🔥 Fire Interval Duration Comparison", interval_chart_path),
        ("🔥 Fire Detection Timeline", timeline_chart_path),
        ("📊 Model Performance Comparison", perf_chart_path),
        ("📈 Precision-Recall: YOLO", pr_yolo_path),
        ("📈 Precision-Recall: Faster R-CNN", pr_rcnn_path),
        ("📈 ROC: YOLO", roc_yolo_path),
        ("📈 ROC: Faster R-CNN", roc_rcnn_path),
        ("⚡ Inference Time & FPS Comparison", time_fps_path),
    ]:
        if path and os.path.exists(path):
            elements.append(Paragraph(f"<b>{title}</b>", styles["Heading3"]))
            elements.append(Image(path, width=420, height=240))
            elements.append(Spacer(1, 8))

    doc.build(elements)
    return save_path

# -------------------------- UPLOAD VIDEO & MAIN FLOW --------------------------
uploaded_file = st.file_uploader("Upload a video file", type=["mp4","avi","mov"])
if uploaded_file:
    tmp_dir = Path("temp_videos")
    tmp_dir.mkdir(exist_ok=True)
    video_path = tmp_dir / uploaded_file.name
    with open(video_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.info("Video uploaded! Starting detection...")

    # -------------------------- YOLO Detection --------------------------
    st.subheader("1️⃣ YOLO Fire Detection")
    yolo_model = YOLO(MODEL_YOLO_PATH)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width, height = int(cap.get(3)), int(cap.get(4))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    yolo_out_path = tmp_dir / f"yolo_{video_path.stem}_raw.avi"
    out_yolo = cv2.VideoWriter(str(yolo_out_path), cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))

    FRAME_STRIDE = 2
    CONF_THRESH = 0.5
    frame_idx = 0
    fire_percentages_yolo = []
    fire_events_yolo = []
    fire_active = False
    min_gap_frames = int(0.5 * fps)

    # NEW: measure inference times & collect per-frame max score for per-frame label arrays if needed
    yolo_times = []
    yolo_frame_scores = []  # per processed frame, max score (0 if none)

    progress_yolo = st.progress(0, text="🚀 YOLO Inference...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % FRAME_STRIDE != 0:
            continue

        t0 = time.time()
        results = yolo_model.predict(frame, conf=CONF_THRESH, verbose=False)
        t1 = time.time()
        yolo_times.append(t1 - t0)

        detections = results[0].boxes.xyxy.cpu().numpy() if len(results) > 0 and len(results[0].boxes) > 0 else []
        scores = results[0].boxes.conf.cpu().numpy() if len(results) > 0 and len(results[0].boxes) > 0 else np.array([])

        # Draw detections
        for x1, y1, x2, y2 in detections:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.putText(frame, "Fire", (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Fire area %
        frame_area = width * height
        fire_area = sum([(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in detections])
        fire_percentages_yolo.append((fire_area / frame_area) * 100)

        # per-frame max score (0 if none)
        yolo_frame_scores.append(float(scores.max()) if scores.size > 0 else 0.0)

        # Fire events detection
        fire_detected = len(detections) > 0
        if fire_detected:
            if not fire_active:
                fire_active = True
                start_frame = frame_idx
            last_fire_frame = frame_idx
        else:
            if fire_active and (frame_idx - last_fire_frame > min_gap_frames):
                fire_active = False
                fire_events_yolo.append((start_frame, last_fire_frame))

        out_yolo.write(frame)
        progress_yolo.progress(int((frame_idx / total_frames) * 100))

    if fire_active:
        fire_events_yolo.append((start_frame, last_fire_frame))

    cap.release()
    out_yolo.release()
    progress_yolo.empty()
    yolo_playable = reencode_video(yolo_out_path)
    avg_fire_yolo, intervals_yolo = compute_fire_metrics(fire_percentages_yolo, fire_events_yolo, fps)
    st.success(f"🔥 YOLO Avg Fire Coverage: {avg_fire_yolo:.2f}%")
    st.markdown("**Fire Intervals (YOLO):**")
    for start, end, dur in intervals_yolo:
        st.write(f"- {start} to {end} ({dur:.2f} sec)")

    # -------------------------- Faster R-CNN Detection --------------------------
    st.subheader("2️⃣ Faster R-CNN Fire Detection")
    model_rcnn = fasterrcnn_resnet50_fpn(num_classes=2)
    model_rcnn.load_state_dict(torch.load(MODEL_FRCNN_PATH, map_location=DEVICE))
    model_rcnn.to(DEVICE).eval()

    cap = cv2.VideoCapture(str(video_path))
    rcnn_out_path = tmp_dir / f"frcnn_{video_path.stem}_raw.avi"
    out_rcnn = cv2.VideoWriter(str(rcnn_out_path), cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))

    frame_idx = 0
    fire_percentages_rcnn = []
    fire_events_rcnn = []
    fire_active = False
    transform = T.ToTensor()

    # NEW: measure inference times & per-frame max score
    rcnn_times = []
    rcnn_frame_scores = []

    progress_rcnn = st.progress(0, text="🚀 Faster R-CNN Inference...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % FRAME_STRIDE != 0:
            continue

        img_tensor = transform(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).to(DEVICE).unsqueeze(0)
        t0 = time.time()
        with torch.no_grad():
            outputs = model_rcnn(img_tensor)
        t1 = time.time()
        rcnn_times.append(t1 - t0)

        boxes = outputs[0]['boxes'].cpu()
        scores = outputs[0]['scores'].cpu()
        valid_mask = scores >= CONF_THRESH
        valid_boxes = boxes[valid_mask]
        valid_scores = scores[valid_mask].numpy() if valid_mask.numel() > 0 else np.array([])

        # Draw detections
        for box in valid_boxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, "Fire", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        frame_area = width * height
        fire_area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in valid_boxes)
        fire_percentages_rcnn.append((fire_area / frame_area) * 100)

        rcnn_frame_scores.append(float(valid_scores.max()) if valid_scores.size > 0 else 0.0)

        fire_detected = len(valid_boxes) > 0
        if fire_detected:
            if not fire_active:
                fire_active = True
                start_frame = frame_idx
            last_fire_frame = frame_idx
        else:
            if fire_active and (frame_idx - last_fire_frame > min_gap_frames):
                fire_active = False
                fire_events_rcnn.append((start_frame, last_fire_frame))

        out_rcnn.write(frame)
        progress_rcnn.progress(int((frame_idx / total_frames) * 100))

    if fire_active:
        fire_events_rcnn.append((start_frame, last_fire_frame))

    cap.release()
    out_rcnn.release()
    progress_rcnn.empty()
    rcnn_playable = reencode_video(rcnn_out_path)
    avg_fire_rcnn, intervals_rcnn = compute_fire_metrics(fire_percentages_rcnn, fire_events_rcnn, fps)
    st.success(f"🔥 Faster R-CNN Avg Fire Coverage: {avg_fire_rcnn:.2f}%")
    st.markdown("**Fire Intervals (Faster R-CNN):**")
    for start, end, dur in intervals_rcnn:
        st.write(f"- {start} to {end} ({dur:.2f} sec)")

    # -------------------- Display videos side by side --------------------
    st.subheader("🎥 Output Video Comparison")
    col1, col2 = st.columns(2)
    with col1:
        st.video(str(yolo_playable))
        st.caption("YOLO Output Video")
    with col2:
        st.video(str(rcnn_playable))
        st.caption("Faster R-CNN Output Video")

    # -------------------- Charts Section --------------------
    st.subheader("📊 Fire Analytics Dashboard")

    # Save charts to temp files inside tmp_dir so PDF can include them
    line_chart_path = str(tmp_dir / "line_chart.png")
    pie_yolo_path = str(tmp_dir / "pie_yolo.png")
    pie_rcnn_path = str(tmp_dir / "pie_rcnn.png")
    interval_chart_path = str(tmp_dir / "interval_chart.png")
    perf_chart_path = str(tmp_dir / "perf_chart.png")
    timeline_chart_path = str(tmp_dir / "timeline_chart.png")
    pr_yolo_path = str(tmp_dir / "pr_yolo.png")
    pr_rcnn_path = str(tmp_dir / "pr_rcnn.png")
    roc_yolo_path = str(tmp_dir / "roc_yolo.png")
    roc_rcnn_path = str(tmp_dir / "roc_rcnn.png")
    time_fps_path = str(tmp_dir / "time_fps.png")

    # Line chart (saved + shown)
    fig_line = plot_fire_line_chart(fire_percentages_yolo, fire_percentages_rcnn, save_path=line_chart_path)
    st.image(line_chart_path, caption="Fire Coverage Over Frames", use_container_width=True)

    # Pie charts (side-by-side)
    total_frames_processed = max(len(fire_percentages_yolo), len(fire_percentages_rcnn), 1)
    fire_frames_yolo = int(sum(np.array(fire_percentages_yolo) > 0)) if fire_percentages_yolo else 0
    fire_frames_rcnn = int(sum(np.array(fire_percentages_rcnn) > 0)) if fire_percentages_rcnn else 0

    fig_pie_y = plot_fire_frame_pie(total_frames_processed, fire_frames_yolo, "YOLO", save_path=pie_yolo_path)
    fig_pie_r = plot_fire_frame_pie(total_frames_processed, fire_frames_rcnn, "Faster R-CNN", save_path=pie_rcnn_path)

    col1, col2 = st.columns(2)
    with col1:
        st.image(pie_yolo_path, caption="YOLO: Fire vs Non-Fire Frames", use_container_width=True)
    with col2:
        st.image(pie_rcnn_path, caption="Faster R-CNN: Fire vs Non-Fire Frames", use_container_width=True)

    # Interval chart
    fig_interval = plot_fire_interval_chart(intervals_yolo, intervals_rcnn, save_path=interval_chart_path)
    st.image(interval_chart_path, caption="Fire Interval Duration Comparison", use_container_width=True)

    # Timeline chart
    fig_timeline = plot_fire_timeline(fire_percentages_yolo, fire_percentages_rcnn, fps, save_path=timeline_chart_path)
    st.image(timeline_chart_path, caption="Fire Detection Timeline (YOLO vs Faster R-CNN)", use_container_width=True)

    # -------------------- Performance Metrics --------------------
    st.subheader("📌 Model Performance Metrics (Dataset Evaluation)")

    # YOLO metrics from ultralytics validation
    data_yaml = BASE_DIR / "fire_dataset_yolo11m" / "data.yaml"
    metrics_yolo = None
    yolo_vals = [0.0, 0.0, 0.0, 0.0]  # precision, recall, mAP50, mAP50-95
    try:
        metrics_yolo = yolo_model.val(data=str(data_yaml))
        yolo_vals = [
            float(metrics_yolo.results_dict.get('metrics/precision(B)', 0.0)),
            float(metrics_yolo.results_dict.get('metrics/recall(B)', 0.0)),
            float(metrics_yolo.results_dict.get('metrics/mAP50(B)', 0.0)),
            float(metrics_yolo.results_dict.get('metrics/mAP50-95(B)', 0.0)),
        ]
    except Exception as e:
        st.warning(f"YOLO validation failed (or took too long): {e}")

    # Faster R-CNN metrics using COCOeval (approximate mapping)
    rcnn_vals = [0.0, 0.0, 0.0, 0.0]  # precision, recall, mAP50, mAP50-95

    # We'll also build per-image binary GT and per-image max predicted score arrays
    yolo_image_scores = []
    rcnn_image_scores = []
    image_gt_labels = []

    try:
        coco_gt = COCO(str(INSTANCES_TEST_JSON))
        results_rcnn = []
        for img_id in coco_gt.imgs.keys():
            file_name = coco_gt.imgs[img_id]['file_name']
            img_path = INSTANCES_TEST_JSON.parent.parent / 'images' / 'test' / file_name
            gt_annos = coco_gt.imgToAnns.get(img_id, [])
            gt_positive = 1 if len(gt_annos) > 0 else 0
            image_gt_labels.append(gt_positive)

            if not img_path.exists():
                rcnn_image_scores.append(0.0)
                yolo_image_scores.append(0.0)
                continue

            img = cv2.imread(str(img_path))
            img_tensor = transform(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                preds = model_rcnn(img_tensor)[0]
            max_score_rcnn = float(preds['scores'].max().cpu()) if preds['scores'].numel() > 0 else 0.0
            rcnn_image_scores.append(max_score_rcnn)

            # YOLO predictions (low conf to collect scores)
            try:
                yolo_res = yolo_model.predict(img, conf=0.001, verbose=False)
                if len(yolo_res) > 0 and len(yolo_res[0].boxes) > 0:
                    max_score_yolo = float(yolo_res[0].boxes.conf.cpu().max())
                else:
                    max_score_yolo = 0.0
            except Exception:
                max_score_yolo = 0.0
            yolo_image_scores.append(max_score_yolo)

            for box, score in zip(preds['boxes'], preds['scores']):
                x1, y1, x2, y2 = box.tolist()
                results_rcnn.append({
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(score)
                })

        if results_rcnn:
            coco_dt = coco_gt.loadRes(results_rcnn)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate(); coco_eval.accumulate(); coco_eval.summarize()
            map50_95 = float(coco_eval.stats[0]) if coco_eval.stats is not None else 0.0
            map50 = float(coco_eval.stats[1]) if coco_eval.stats is not None else 0.0
            recall_rcnn = float(coco_eval.stats[8]) if coco_eval.stats is not None else 0.0
            precision_rcnn = map50 if map50 else 0.0
            rcnn_vals = [precision_rcnn, recall_rcnn, map50, map50_95]
    except Exception as e:
        st.warning(f"Faster R-CNN evaluation failed: {e}")
        if not image_gt_labels:
            image_gt_labels = []
        if not rcnn_image_scores:
            rcnn_image_scores = []
        if not yolo_image_scores:
            yolo_image_scores = []

    # show numeric metrics
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("📌 YOLO Performance Metrics")
        st.write(f"Precision: {yolo_vals[0]:.3f}")
        st.write(f"Recall: {yolo_vals[1]:.3f}")
        st.write(f"mAP@0.5: {yolo_vals[2]:.3f}")
        st.write(f"mAP@0.5:0.95: {yolo_vals[3]:.3f}")
    with col2:
        st.subheader("📌 Faster R-CNN Performance Metrics")
        st.write(f"Precision (proxy AP@0.5): {rcnn_vals[0]:.3f}")
        st.write(f"Recall (AR): {rcnn_vals[1]:.3f}")
        st.write(f"mAP@0.5: {rcnn_vals[2]:.3f}")
        st.write(f"mAP@0.5:0.95: {rcnn_vals[3]:.3f}")

    # Performance bar chart (saved + shown)
    fig_perf = plot_performance_bar(yolo_vals, rcnn_vals, save_path=perf_chart_path)
    st.image(perf_chart_path, caption="Performance Comparison", use_container_width=True)

    # -------------------- PR & ROC curves (using per-image max scores) --------------------
    pr_yolo_ap = None
    pr_rcnn_ap = None
    roc_yolo_auc = None
    roc_rcnn_auc = None

    if image_gt_labels and (len(image_gt_labels) == len(yolo_image_scores) == len(rcnn_image_scores)):
        # YOLO PR & ROC
        try:
            pr_res = plot_pr_curve(image_gt_labels, yolo_image_scores, "YOLO", save_path=pr_yolo_path)
            if pr_res:
                fig_pr_yolo, pr_yolo_ap = pr_res
                st.image(pr_yolo_path, caption="YOLO Precision-Recall (per-image)", use_container_width=True)
        except Exception as e:
            st.warning(f"YOLO PR plotting failed: {e}")

        try:
            roc_res = plot_roc_curve(image_gt_labels, yolo_image_scores, "YOLO", save_path=roc_yolo_path)
            if roc_res:
                fig_roc_yolo, roc_yolo_auc = roc_res
                st.image(roc_yolo_path, caption=f"YOLO ROC Curve (AUC={roc_yolo_auc:.3f})", use_container_width=True)
        except Exception as e:
            st.warning(f"YOLO ROC plotting failed: {e}")

        # R-CNN PR & ROC
        try:
            pr_res2 = plot_pr_curve(image_gt_labels, rcnn_image_scores, "Faster R-CNN", save_path=pr_rcnn_path)
            if pr_res2:
                fig_pr_rcnn, pr_rcnn_ap = pr_res2
                st.image(pr_rcnn_path, caption="Faster R-CNN Precision-Recall (per-image)", use_container_width=True)
        except Exception as e:
            st.warning(f"Faster R-CNN PR plotting failed: {e}")

        try:
            roc_res2 = plot_roc_curve(image_gt_labels, rcnn_image_scores, "Faster R-CNN", save_path=roc_rcnn_path)
            if roc_res2:
                fig_roc_rcnn, roc_rcnn_auc = roc_res2
                st.image(roc_rcnn_path, caption=f"Faster R-CNN ROC Curve (AUC={roc_rcnn_auc:.3f})", use_container_width=True)
        except Exception as e:
            st.warning(f"Faster R-CNN ROC plotting failed: {e}")

        # show side-by-side AP/AUC metrics
        st.markdown("**Model-level AP / AUC (per-image binary presence)**")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("YOLO AP (PR)", f"{pr_yolo_ap:.3f}" if pr_yolo_ap is not None else "N/A")
        with col2:
            st.metric("YOLO AUC (ROC)", f"{roc_yolo_auc:.3f}" if roc_yolo_auc is not None else "N/A")
        with col3:
            st.metric("R-CNN AP (PR)", f"{pr_rcnn_ap:.3f}" if pr_rcnn_ap is not None else "N/A")
        with col4:
            st.metric("R-CNN AUC (ROC)", f"{roc_rcnn_auc:.3f}" if roc_rcnn_auc is not None else "N/A")
    else:
        st.info("Not enough dataset images / GT labels to compute PR/ROC curves. Ensure INSTANCES_TEST_JSON & test images exist.")

    # -------------------- FPS & inference time summary (displayed) --------------------
    yolo_avg_time = float(np.mean(yolo_times)) if yolo_times else 0.0
    rcnn_avg_time = float(np.mean(rcnn_times)) if rcnn_times else 0.0
    yolo_fps_est = 1.0 / yolo_avg_time if yolo_avg_time > 0 else 0.0
    rcnn_fps_est = 1.0 / rcnn_avg_time if rcnn_avg_time > 0 else 0.0

    st.subheader("⏱️ Inference Time & FPS")
    st.write(f"YOLO avg inference time per processed frame: {yolo_avg_time:.4f} s (≈ {yolo_fps_est:.2f} FPS)")
    st.write(f"Faster R-CNN avg inference time per processed frame: {rcnn_avg_time:.4f} s (≈ {rcnn_fps_est:.2f} FPS)")

    fig_timefps = plot_time_fps_bar(yolo_avg_time, rcnn_avg_time, save_path=time_fps_path)
    st.image(time_fps_path, caption="Inference Time & FPS Comparison", use_container_width=True)

    # Also show separate simpler bars for clarity
    col1, col2 = st.columns(2)
    with col1:
        fig_fps, ax_fps = plt.subplots(figsize=(5,4))
        ax_fps.bar(['YOLO','Faster R-CNN'], [yolo_fps_est, rcnn_fps_est], color=['#FFA726', '#66BB6A'])
        ax_fps.set_ylabel("FPS")
        ax_fps.set_title("FPS Comparison")
        for i, v in enumerate([yolo_fps_est, rcnn_fps_est]):
            ax_fps.text(i, v + 0.02 * max(1.0, v), f"{v:.2f}", ha='center')
        fig_fps.tight_layout()
        st.pyplot(fig_fps, use_container_width=True)
    with col2:
        fig_inf, ax_inf = plt.subplots(figsize=(5,4))
        ax_inf.bar(['YOLO','Faster R-CNN'], [yolo_avg_time*1000, rcnn_avg_time*1000], color=['#FFA726', '#66BB6A'])
        ax_inf.set_ylabel("Avg Inference Time (ms)")
        ax_inf.set_title("Avg Inference Time per Frame")
        for i, v in enumerate([yolo_avg_time*1000, rcnn_avg_time*1000]):
            ax_inf.text(i, v + 2, f"{v:.1f} ms", ha='center')
        fig_inf.tight_layout()
        st.pyplot(fig_inf, use_container_width=True)

    # -------------------- SUMMARY TABLE --------------------
    st.subheader("📋 Overall Summary")
    summary_data = [
        ["Metric", "YOLO", "Faster R-CNN"],
        ["Avg Fire Coverage (%)", f"{avg_fire_yolo:.2f}", f"{avg_fire_rcnn:.2f}"],
        ["# Fire Events (detected)", f"{len(intervals_yolo)}", f"{len(intervals_rcnn)}"],
        ["Avg Inference Time (s)", f"{yolo_avg_time:.4f}", f"{rcnn_avg_time:.4f}"],
        ["Estimated FPS", f"{yolo_fps_est:.2f}", f"{rcnn_fps_est:.2f}"],
        ["mAP@0.5", f"{yolo_vals[2]:.3f}", f"{rcnn_vals[2]:.3f}"],
        ["mAP@0.5:0.95", f"{yolo_vals[3]:.3f}", f"{rcnn_vals[3]:.3f}"],
        ["AP (PR, per-image)", f"{pr_yolo_ap:.3f}" if pr_yolo_ap is not None else "N/A", f"{pr_rcnn_ap:.3f}" if pr_rcnn_ap is not None else "N/A"],
        ["AUC (ROC, per-image)", f"{roc_yolo_auc:.3f}" if roc_yolo_auc is not None else "N/A", f"{roc_rcnn_auc:.3f}" if roc_rcnn_auc is not None else "N/A"],
    ]

    df_summary = pd.DataFrame({
        "Metric": [r[0] for r in summary_data[1:]],
        "YOLO": [r[1] for r in summary_data[1:]],
        "Faster R-CNN": [r[2] for r in summary_data[1:]]
    })
    st.dataframe(df_summary, use_container_width=True)

    # -------------------- Generate Dynamic PDF Report --------------------
    report_name = f"Fire_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    report_path = tmp_dir / report_name

    # save any figures not already saved (some functions already saved)
    # line_chart, pies, interval, perf, timeline, pr/roc, time_fps were saved during plotting
    # but ensure any remaining figure objects are saved in tmp_dir for PDF
    # (our plot functions already saved; but ensure double-safety)
    try:
        # regenerate + save (safe if earlier files exist)
        plot_fire_line_chart(fire_percentages_yolo, fire_percentages_rcnn, save_path=line_chart_path)
        plot_fire_frame_pie(total_frames_processed, fire_frames_yolo, "YOLO", save_path=pie_yolo_path)
        plot_fire_frame_pie(total_frames_processed, fire_frames_rcnn, "Faster R-CNN", save_path=pie_rcnn_path)
        plot_fire_interval_chart(intervals_yolo, intervals_rcnn, save_path=interval_chart_path)
        plot_performance_bar(yolo_vals, rcnn_vals, save_path=perf_chart_path)
        plot_fire_timeline(fire_percentages_yolo, fire_percentages_rcnn, fps, save_path=timeline_chart_path)
        if image_gt_labels and (len(image_gt_labels) == len(yolo_image_scores) == len(rcnn_image_scores)):
            plot_pr_curve(image_gt_labels, yolo_image_scores, "YOLO", save_path=pr_yolo_path)
            plot_pr_curve(image_gt_labels, rcnn_image_scores, "Faster R-CNN", save_path=pr_rcnn_path)
            plot_roc_curve(image_gt_labels, yolo_image_scores, "YOLO", save_path=roc_yolo_path)
            plot_roc_curve(image_gt_labels, rcnn_image_scores, "Faster R-CNN", save_path=roc_rcnn_path)
        plot_time_fps_bar(yolo_avg_time, rcnn_avg_time, save_path=time_fps_path)
    except Exception:
        pass

    # prepare summary table for PDF (list of lists)
    summary_table_pdf = summary_data

    generate_pdf_report(
        video_name=uploaded_file.name,
        avg_fire_yolo=avg_fire_yolo,
        avg_fire_rcnn=avg_fire_rcnn,
        intervals_yolo=intervals_yolo,
        intervals_rcnn=intervals_rcnn,
        yolo_vals=yolo_vals,
        rcnn_vals=rcnn_vals,
        line_chart_path=line_chart_path,
        pie_yolo_path=pie_yolo_path,
        pie_rcnn_path=pie_rcnn_path,
        interval_chart_path=interval_chart_path,
        perf_chart_path=perf_chart_path,
        timeline_chart_path=timeline_chart_path,
        pr_yolo_path=pr_yolo_path,
        pr_rcnn_path=pr_rcnn_path,
        roc_yolo_path=roc_yolo_path,
        roc_rcnn_path=roc_rcnn_path,
        time_fps_path=time_fps_path,
        summary_table_data=summary_table_pdf,
        save_path=str(report_path)
    )

    st.success(f"✅ PDF Report Generated: {report_name}")
    with open(report_path, "rb") as f:
        st.download_button("📥 Download PDF Report", data=f, file_name=report_name, mime="application/pdf")