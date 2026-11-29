import base64
import glob
import os
import tempfile

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

# ---------------------------------------------------------
# 1. PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="Deep Learning-Based Library Occupancy Monitoring & 2D Floor Mapping",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 2. LOAD UNIFIED 3-CLASS TRAINED MODEL (RUN_09)
# ---------------------------------------------------------
MODEL_OPTIONS = {
    "Run_09: Unified 3-Class (yolo11s, 960px — 83.3% mAP@50)": "runs/detect/runs/detect/runs/exp_09_yolo11s_135f_960px_3class/weights/best.pt",
    "Run_08: 2-Class High-Res (yolo11s, 960px — 80.4% mAP@50)": "runs/detect/runs/exp_08_yolo11s_135f_960px_aug/weights/best.pt",
    "Run_06: Fast Real-Time (yolo11n, 640px — 84.6% Prec, 87.6ms)": "runs/detect/runs/exp_06_yolo11n_135f_640px/weights/best.pt"
}

st.sidebar.title("Control Panel")
selected_model_label = st.sidebar.selectbox("1. Select Trained Model", list(MODEL_OPTIONS.keys()))
MODEL_PATH = MODEL_OPTIONS[selected_model_label]

@st.cache_resource
def load_model(custom_path):
    exists = os.path.exists(custom_path)
    return YOLO(custom_path if exists else "yolo11n.pt"), exists

model, is_custom = load_model(MODEL_PATH)
if is_custom:
    st.sidebar.success("Loaded Custom Trained Weights")
else:
    st.sidebar.warning("Fallback: Base yolo11n.pt")

# ---------------------------------------------------------
# 3. MODE, CAPACITY & INPUT CONTROLS
# ---------------------------------------------------------
show_empty_chairs = st.sidebar.checkbox("2. Mark Detected Empty Chairs (Green Icon)", value=True)
chair_conf = 0.22
if show_empty_chairs:
    chair_conf = st.sidebar.slider("Empty Chair Confidence Threshold", 0.08, 0.55, 0.22, 0.01)

capacity_mode = st.sidebar.radio(
    "3. Room Capacity Mode",
    ["Auto-Detected (Occupied + Free)", "Manual Room Capacity"]
)
manual_capacity = 32
if capacity_mode == "Manual Room Capacity":
    manual_capacity = st.sidebar.number_input(
        "Enter Total Room Seats",
        min_value=4,
        max_value=200,
        value=32,
        step=1
    )

input_type = st.sidebar.radio(
    "4. Input Source",
    ["Upload Image / Video", "Saved Project Videos", "Webcam (Live)"]
)

uploaded_file = None
selected_source = None

if input_type == "Upload Image / Video":
    uploaded_file = st.sidebar.file_uploader(
        "Upload Classroom, Library, or Study Photo/Video",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"]
    )
elif input_type == "Saved Project Videos":
    video_files = sorted(glob.glob("raw_videos/*.mp4") + glob.glob("raw_videos/*.avi") + glob.glob("raw_videos/*.mov"))
    selected_source = st.sidebar.selectbox("Select Video Feed", video_files if video_files else ["No videos found"])
else:
    selected_source = "Webcam (Live)"

st.sidebar.markdown("---")
conf_thresh = st.sidebar.slider("Person Detection Confidence", 0.15, 0.85, 0.28, 0.05)
frame_slider = st.sidebar.slider("Scrub Video Frame (%)", 0, 99, 20, 1)
line_sharpness = st.sidebar.slider("2D Architectural Line Crispness", 1, 5, 4, 1)
privacy_mode = st.sidebar.checkbox("Blur Camera Feed (Privacy)", value=False)

# ---------------------------------------------------------
# 4. CUSTOM 3D-SHADED SILHOUETTE ICON SVG BUILDER (BLUE & GREEN)
# ---------------------------------------------------------
def svg_defs():
    return (
        '<defs>'
        '<radialGradient id="gradBlue" cx="35%" cy="30%" r="70%">'
        '<stop offset="0%" stop-color="#38bdf8" />'
        '<stop offset="55%" stop-color="#0284c7" />'
        '<stop offset="100%" stop-color="#0369a1" />'
        '</radialGradient>'
        '<radialGradient id="gradGreen" cx="35%" cy="30%" r="70%">'
        '<stop offset="0%" stop-color="#4ade80" />'
        '<stop offset="55%" stop-color="#16a34a" />'
        '<stop offset="100%" stop-color="#14532d" />'
        '</radialGradient>'
        '</defs>'
    )

def render_silhouette_icon(cx, cy, radius, grad_id, shadow_color):
    head_r = radius * 0.44
    head_cy = -radius * 0.36
    sh_w = radius * 0.78
    sh_top = radius * 0.12
    sh_bot = radius * 0.88
    ctrl_y = radius * 0.02
    return (
        f'<g transform="translate({int(cx)}, {int(cy)})">'
        f'<circle cx="0" cy="{radius*0.12:.1f}" r="{radius*1.08:.1f}" fill="#ffffff" fill-opacity="0.88" stroke="#cbd5e1" stroke-width="1" />'
        f'<path d="M -{sh_w:.1f} {sh_bot*0.65:.1f} '
        f'C -{sh_w:.1f} {ctrl_y:.1f}, {sh_w:.1f} {ctrl_y:.1f}, {sh_w:.1f} {sh_bot*0.65:.1f} '
        f'Q {sh_w:.1f} {sh_bot:.1f}, 0 {sh_bot:.1f} '
        f'Q -{sh_w:.1f} {sh_bot:.1f}, -{sh_w:.1f} {sh_bot*0.65:.1f} Z" '
        f'fill="url(#{grad_id})" />'
        f'<ellipse cx="0" cy="{sh_top:.1f}" rx="{head_r*0.75:.1f}" ry="{head_r*0.28:.1f}" fill="{shadow_color}" fill-opacity="0.45" />'
        f'<circle cx="0" cy="{head_cy:.1f}" r="{head_r:.1f}" fill="url(#{grad_id})" stroke="#ffffff" stroke-width="1.5" />'
        f'</g>'
    )

# ---------------------------------------------------------
# 5. GEOMETRY DEDUPLICATION & 2D ARCHITECTURAL SVG RENDERER
# ---------------------------------------------------------
def compute_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    a1 = max((box_a[2] - box_a[0]) * (box_a[3] - box_a[1]), 1)
    a2 = max((box_b[2] - box_b[0]) * (box_b[3] - box_b[1]), 1)
    return inter / float(a1 + a2 - inter)

def deduplicate_persons(detections):
    detections.sort(key=lambda d: d["conf"], reverse=True)
    unique = []
    for det in detections:
        bx1, by1, bx2, by2 = det["box"]
        bw = max(bx2 - bx1, 1)
        is_dup = False
        for kept in unique:
            kx1, ky1, kx2, ky2 = kept["box"]
            kw = max(kx2 - kx1, 1)
            if compute_iou(det["box"], kept["box"]) > 0.35:
                is_dup = True
                break
            ix1, iy1 = max(bx1, kx1), max(by1, ky1)
            ix2, iy2 = min(bx2, kx2), min(by2, ky2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            smaller_area = min(bw * max(by2 - by1, 1), kw * max(ky2 - ky1, 1))
            if (inter / float(smaller_area)) > 0.55:
                is_dup = True
                break
            if np.hypot(det["cx"] - kept["cx"], det["cy"] - kept["cy"]) < min(bw, kw) * 0.45:
                is_dup = True
                break
        if not is_dup:
            unique.append(det)
    return unique

def is_chair_taken(chair_box, taken_boxes):
    cx1, cy1, cx2, cy2 = chair_box
    ccx, ccy = (cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0
    c_area = max((cx2 - cx1) * (cy2 - cy1), 1)
    for (tx1, ty1, tx2, ty2) in taken_boxes:
        pw, ph = tx2 - tx1, ty2 - ty1
        exp_x1, exp_x2 = tx1 - pw * 0.12, tx2 + pw * 0.12
        exp_y1, exp_y2 = ty1 - ph * 0.05, ty2 + ph * 0.32
        if exp_x1 <= ccx <= exp_x2 and exp_y1 <= ccy <= exp_y2:
            return True
        ix1, iy1 = max(cx1, exp_x1), max(cy1, exp_y1)
        ix2, iy2 = min(cx2, exp_x2), min(cy2, exp_y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if (inter / c_area) > 0.20:
            return True
    return False

def build_architectural_2d_svg(frame_bgr, occupied_list, empty_chairs, sharpness=4):
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    blur_ref = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5)
    sharpened = cv2.addWeighted(gray, 1.65, blur_ref, -0.65, 0)
    smooth = cv2.bilateralFilter(sharpened, d=5, sigmaColor=45, sigmaSpace=45)

    block_sz = 11 if sharpness >= 3 else 15
    c_offset = 11 - sharpness
    adapt = cv2.adaptiveThreshold(
        smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_sz, max(c_offset, 4)
    )
    canny = cv2.Canny(smooth, 55, 145)
    combined = cv2.bitwise_or(255 - adapt, canny)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
    clean_lines = np.zeros_like(combined)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= 14:
            clean_lines[labels == lbl] = 255

    bw_canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    bw_canvas[clean_lines > 0] = (15, 23, 42)

    _, buf = cv2.imencode(".png", bw_canvas)
    bg_b64 = base64.b64encode(buf).decode("utf-8")
    icon_r = max(int(w * 0.017), 18)

    svg = [
        '<div style="background:#ffffff; padding:12px; border-radius:12px; border:2px solid #0f172a; width:100%;">',
        f'<svg viewBox="0 0 {w} {h}" style="width:100%; height:auto; display:block;">',
        svg_defs(),
        f'<image href="data:image/png;base64,{bg_b64}" x="0" y="0" width="{w}" height="{h}" />'
    ]

    for ch in empty_chairs:
        svg.append(render_silhouette_icon(ch["cx"], ch["cy"], icon_r * 0.92, "gradGreen", "#052e16"))

    for p in occupied_list:
        svg.append(render_silhouette_icon(p["cx"], p["cy"], icon_r, "gradBlue", "#0c4a6e"))

    svg.append('</svg></div>')
    return "".join(svg)

# ---------------------------------------------------------
# 6. FRAME INGESTION (IMAGE, VIDEO, OR WEBCAM)
# ---------------------------------------------------------
def get_active_frame():
    if input_type == "Upload Image / Video":
        if uploaded_file is None:
            return None
        ext = os.path.splitext(uploaded_file.name)[1].lower()
        if ext in [".jpg", ".jpeg", ".png"]:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
        tfile.write(uploaded_file.read())
        tfile.close()
        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((frame_slider / 100.0) * max(total_frames - 1, 1)))
        ret, frm = cap.read()
        cap.release()
        os.unlink(tfile.name)
        return frm if ret else None

    if input_type == "Webcam (Live)":
        cap = cv2.VideoCapture(0)
        ret, frm = cap.read()
        cap.release()
        return frm if ret else None

    if not selected_source or not os.path.exists(selected_source):
        return None
    cap = cv2.VideoCapture(selected_source)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int((frame_slider / 100.0) * max(total_frames - 1, 1)))
    ret, frm = cap.read()
    cap.release()
    return frm if ret else None

frame = get_active_frame()

st.title("Deep Learning-Based Library Occupancy Monitoring and 2D Floor Mapping")
st.caption("Crisp 2D black-and-white architectural schematic with Blue (Occupied) and Green (Empty) silhouette icons.")

if frame is None:
    st.info("Upload any photo/video or pick a saved project video in the left sidebar to generate its 2D architectural schematic.")
    st.stop()

annotated_frame = cv2.GaussianBlur(frame, (51, 51), 0) if privacy_mode else frame.copy()

# ---------------------------------------------------------
# 7. SINGLE-PASS INFERENCE (RUN_09: 0=belonging, 1=empty_chair, 2=person)
# ---------------------------------------------------------
is_run09 = "Run_09" in selected_model_label and is_custom
infer_size = 960 if ("Run_09" in selected_model_label or "Run_08" in selected_model_label) else 640

# Run_09 alphabetical class IDs from Roboflow: 0=belonging, 1=empty_chair, 2=person
# Legacy Run_08/Run_06 class IDs: 0=person, 1=belonging
target_classes = [1, 2] if is_run09 else [0]
person_cls_id = 2 if is_run09 else 0
chair_cls_id = 1 if is_run09 else -1

results = model(
    frame,
    conf=min(conf_thresh, chair_conf),
    iou=0.45,
    imgsz=infer_size,
    classes=target_classes,
    verbose=False
)[0]

raw_persons, raw_chairs = [], []
for det in results.boxes:
    cls_id = int(det.cls[0])
    conf = float(det.conf[0])
    x1, y1, x2, y2 = map(int, det.xyxy[0])
    if cls_id == person_cls_id and conf >= conf_thresh:
        raw_persons.append({
            "box": (x1, y1, x2, y2),
            "cx": (x1 + x2) / 2.0,
            "cy": (y1 + y2) / 2.0,
            "conf": conf
        })
    elif cls_id == chair_cls_id and conf >= chair_conf and show_empty_chairs:
        raw_chairs.append({
            "box": (x1, y1, x2, y2),
            "cx": (x1 + x2) / 2.0,
            "cy": (y1 + y2) / 2.0,
            "conf": conf
        })

occupied_list = deduplicate_persons(raw_persons)
for p in occupied_list:
    x1, y1, x2, y2 = p["box"]
    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 100, 0), 2)
    cv2.putText(annotated_frame, f"person {p['conf']:.2f}", (x1, max(y1 - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 2)

taken_boxes = [item["box"] for item in occupied_list]
empty_chairs = [c for c in raw_chairs if not is_chair_taken(c["box"], taken_boxes)]

for ch in empty_chairs:
    cx1, cy1, cx2, cy2 = ch["box"]
    cv2.rectangle(annotated_frame, (cx1, cy1), (cx2, cy2), (34, 197, 94), 2)
    cv2.putText(annotated_frame, "free", (cx1, max(cy1 - 5, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (34, 197, 94), 2)

occ_count = len(occupied_list)
detected_free_count = len(empty_chairs)

if capacity_mode == "Auto-Detected (Occupied + Free)":
    effective_capacity = occ_count + detected_free_count
    free_count = detected_free_count
else:
    effective_capacity = max(manual_capacity, occ_count)
    free_count = max(effective_capacity - occ_count, 0)

svg_html = build_architectural_2d_svg(
    frame, occupied_list, empty_chairs, sharpness=line_sharpness
)

# ---------------------------------------------------------
# 8. SIDE-BY-SIDE TWO-COLUMN DISPLAY
# ---------------------------------------------------------
m1, m2, m3 = st.columns(3)
m1.metric("Total Capacity", effective_capacity)
m2.metric("Occupied (Humans)", occ_count)
m3.metric("Available (Free)", free_count)

st.divider()

col_left, col_right = st.columns(2, gap="medium")

with col_left:
    st.subheader("1. Input Camera Feed")
    st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), width="stretch")
    caption_left = "Blue Box: Person" + (" | Green Box: Empty Chair" if show_empty_chairs else "")
    st.caption(caption_left)

with col_right:
    st.subheader("2. 2D Architectural Floor Map")
    st.markdown(svg_html, unsafe_allow_html=True)
    st.caption("Blue Icon: Occupied (Human)" + (" | Green Icon: Empty Chair" if show_empty_chairs else ""))