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
    page_title="Smart Campus Occupancy & 2D Architectural Designer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 2. LOAD CUSTOM TRAINED MODEL + HIGH-RES CHAIR DETECTOR
# ---------------------------------------------------------
MODEL_OPTIONS = {
    "Run_08: Best Accuracy (yolo11s, 960px — 80.4% mAP@50)": "runs/detect/runs/exp_08_yolo11s_135f_960px_aug/weights/best.pt",
    "Run_06: Fast Real-Time (yolo11n, 640px — 84.6% Prec, 87ms)": "runs/detect/runs/exp_06_yolo11n_135f_640px/weights/best.pt"
}

st.sidebar.title("Control Panel")
selected_model_label = st.sidebar.selectbox("1. Select Trained Model", list(MODEL_OPTIONS.keys()))
MODEL_PATH = MODEL_OPTIONS[selected_model_label]

@st.cache_resource
def load_models(custom_path):
    custom = YOLO(custom_path) if os.path.exists(custom_path) else YOLO("yolo11n.pt")
    chair_weights = "yolo11s.pt" if os.path.exists("yolo11s.pt") else "yolo11n.pt"
    chair_detector = YOLO(chair_weights)
    return custom, chair_detector, os.path.exists(custom_path)

model, chair_model, is_custom = load_models(MODEL_PATH)
if is_custom:
    st.sidebar.success("Loaded Custom Trained Weights")
else:
    st.sidebar.warning("Fallback: Base yolo11n.pt")

# ---------------------------------------------------------
# 3. MODE & INPUT CONTROLS
# ---------------------------------------------------------
show_empty_chairs = st.sidebar.checkbox("2. Mark Detected Empty Chairs (Green Icon)", value=True)
chair_conf = 0.10
if show_empty_chairs:
    chair_conf = st.sidebar.slider("Empty Chair Sensitivity (Lower = More Chairs)", 0.04, 0.40, 0.10, 0.01)

total_capacity = st.sidebar.number_input(
    "3. Room Seating Capacity",
    min_value=4,
    max_value=150,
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
        "Upload Any Classroom, Library, or Study Photo/Video",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"]
    )
elif input_type == "Saved Project Videos":
    video_files = sorted(glob.glob("raw_videos/*.mp4") + glob.glob("raw_videos/*.avi") + glob.glob("raw_videos/*.mov"))
    selected_source = st.sidebar.selectbox("Select Video Feed", video_files if video_files else ["No videos found"])
else:
    selected_source = "Webcam (Live)"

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
# 5. GEOMETRY DEDUPLICATION, UNIVERSAL PYRAMID CHAIR DETECTOR & 2D RENDERER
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
    """Prevents one person from being counted twice when head and torso produce overlapping boxes."""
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
            dist = np.hypot(det["cx"] - kept["cx"], det["cy"] - kept["cy"])
            if dist < min(bw, kw) * 0.45:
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
        pad_x = (tx2 - tx1) * 0.14
        pad_y = (ty2 - ty1) * 0.14
        if (tx1 - pad_x) <= ccx <= (tx2 + pad_x) and (ty1 - pad_y) <= ccy <= (ty2 + pad_y):
            return True
        ix1, iy1 = max(cx1, tx1), max(cy1, ty1)
        ix2, iy2 = min(cx2, tx2), min(cy2, ty2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if (inter / c_area) > 0.24:
            return True
    return False

def generate_pyramid_tiles(w, h, grid_n, overlap=0.22):
    """Generates overlapping sliding-window tiles uniformly across the entire image."""
    tiles = []
    step_x = w / float(grid_n)
    step_y = h / float(grid_n)
    pad_x = step_x * overlap
    pad_y = step_y * overlap
    for r in range(grid_n):
        for c in range(grid_n):
            x1 = max(int(c * step_x - pad_x), 0)
            y1 = max(int(r * step_y - pad_y), 0)
            x2 = min(int((c + 1) * step_x + pad_x), w)
            y2 = min(int((r + 1) * step_y + pad_y), h)
            tiles.append((x1, y1, x2, y2))
    return tiles

def detect_unoccupied_chairs(frame_bgr, taken_boxes, conf_val):
    """
    Universal Multi-Scale Sliding Window Detector (SAHI-style Pyramid):
    - Level 1 (1x1 at 1280px): Detects large foreground seats.
    - Level 2 (2x2 at 960px): Magnifies all 4 quadrants 2x for mid-distance seats.
    - Level 3 (3x3 at 960px): Magnifies all 9 sub-regions 3x so tiny chairs in ANY corner
      or back edge (left, right, or center) are detected without knowing room geometry ahead of time.
    """
    h, w = frame_bgr.shape[:2]
    raw_preds = []

    # Level 1: Full image (1x1)
    res_full = chair_model(frame_bgr, conf=conf_val, iou=0.45, imgsz=1280, classes=[56, 57], verbose=False)[0]
    for b in res_full.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        raw_preds.append((x1, y1, x2, y2, float(b.conf[0])))

    # Level 2 (2x2 quadrants) + Level 3 (3x3 fine sliding windows across every corner/edge)
    pyramid_tiles = generate_pyramid_tiles(w, h, grid_n=2, overlap=0.20) + generate_pyramid_tiles(w, h, grid_n=3, overlap=0.25)

    for (tx1, ty1, tx2, ty2) in pyramid_tiles:
        # Skip pure ceiling strip (top 6% of image) to save speed
        if ty2 < h * 0.08:
            continue
        tile = frame_bgr[ty1:ty2, tx1:tx2]
        if tile.size == 0:
            continue
        res_tile = chair_model(tile, conf=conf_val, iou=0.45, imgsz=960, classes=[56, 57], verbose=False)[0]
        for b in res_tile.boxes:
            bx1, by1, bx2, by2 = map(int, b.xyxy[0])
            raw_preds.append((bx1 + tx1, by1 + ty1, bx2 + tx1, by2 + ty1, float(b.conf[0])))

    candidates = []
    for (x1, y1, x2, y2, conf) in raw_preds:
        bw, bh = x2 - x1, y2 - y1
        cy = (y1 + y2) / 2.0
        if cy < h * 0.08 or bw < 8 or bh < 10:
            continue
        if bw > w * 0.25 or bh > h * 0.35:
            continue
        aspect = bw / float(max(bh, 1))
        if aspect < 0.26 or aspect > 2.5:
            continue
        candidates.append((x1, y1, x2, y2, conf))

    # Global NMS + center proximity suppression across all 14 multi-scale passes
    candidates.sort(key=lambda x: x[4], reverse=True)
    empty_chairs = []
    for cand in candidates:
        cbox = cand[:4]
        if any(compute_iou(cbox, k["box"]) > 0.35 for k in empty_chairs):
            continue
        ccx, ccy = (cbox[0] + cbox[2]) / 2.0, (cbox[1] + cbox[3]) / 2.0
        cbw = max(cbox[2] - cbox[0], 1)
        if any(np.hypot(ccx - k["cx"], ccy - k["cy"]) < cbw * 0.42 for k in empty_chairs):
            continue
        if not is_chair_taken(cbox, taken_boxes):
            empty_chairs.append({
                "box": cbox,
                "cx": ccx,
                "cy": ccy
            })
    return empty_chairs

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

st.title("Smart Library & Classroom Occupancy System")
st.caption("Crisp 2D black-and-white architectural schematic with Blue (Occupied) and Green (Empty) silhouette icons.")

if frame is None:
    st.info("Upload any photo/video or pick a saved project video in the left sidebar to generate its 2D architectural schematic.")
    st.stop()

annotated_frame = cv2.GaussianBlur(frame, (51, 51), 0) if privacy_mode else frame.copy()

# ---------------------------------------------------------
# 7. RUN CUSTOM YOLOV11 DETECTOR (WITH DEDUPLICATION) + PYRAMID CHAIR DETECTOR
# ---------------------------------------------------------
infer_size = 960 if "Run_08" in selected_model_label else 640
results = model(frame, conf=conf_thresh, iou=0.45, imgsz=infer_size, classes=[0], verbose=False)[0]

raw_persons = []
for det in results.boxes:
    conf = float(det.conf[0])
    x1, y1, x2, y2 = map(int, det.xyxy[0])
    raw_persons.append({
        "box": (x1, y1, x2, y2),
        "cx": (x1 + x2) / 2.0,
        "cy": (y1 + y2) / 2.0,
        "conf": conf
    })

occupied_list = deduplicate_persons(raw_persons)

for p in occupied_list:
    x1, y1, x2, y2 = p["box"]
    conf = p["conf"]
    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 123, 0), 2)
    cv2.putText(annotated_frame, f"person {conf:.2f}", (x1, max(y1 - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 123, 0), 2)

taken_boxes = [item["box"] for item in occupied_list]
empty_chairs = detect_unoccupied_chairs(frame, taken_boxes, chair_conf) if show_empty_chairs else []

for ch in empty_chairs:
    cx1, cy1, cx2, cy2 = ch["box"]
    cv2.rectangle(annotated_frame, (cx1, cy1), (cx2, cy2), (34, 197, 94), 2)
    cv2.putText(annotated_frame, "free", (cx1, max(cy1 - 5, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (34, 197, 94), 2)

occ_count = len(occupied_list)
effective_capacity = max(total_capacity, occ_count)
free_count = max(effective_capacity - occ_count, 0)

svg_html = build_architectural_2d_svg(frame, occupied_list, empty_chairs, sharpness=line_sharpness)

# ---------------------------------------------------------
# 8. VERTICAL STACKED FULL-WIDTH DISPLAY (ONE BELOW THE OTHER)
# ---------------------------------------------------------
st.subheader("1. Input Camera Feed")
st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
st.caption("Blue Box: Person" + (" | Green Box: Empty Chair" if show_empty_chairs else ""))

st.divider()

st.subheader("2. Generated 2D Architectural Schematic")
m1, m2, m3 = st.columns(3)
m1.metric("Total Capacity", effective_capacity)
m2.metric("Occupied (Humans)", occ_count)
m3.metric("Available (Free)", free_count)

st.markdown(svg_html, unsafe_allow_html=True)
st.caption("Blue Icon: Occupied (Human)" + (" | Green Icon: Empty Chair" if show_empty_chairs else ""))