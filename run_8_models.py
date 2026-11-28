import os
import glob
import json
import shutil
import random
import time
import cv2
from ultralytics import YOLO
from experiment_logger import evaluate_and_log, JSON_FILE

# ---------------------------------------------------------
# 1. HELPER: CHECK WHICH RUNS ARE ALREADY LOGGED
# ---------------------------------------------------------
def get_completed_runs():
    if not os.path.exists(JSON_FILE):
        return set()
    with open(JSON_FILE, "r") as f:
        return {entry["run_id"] for entry in json.load(f)}

# ---------------------------------------------------------
# 2. PREPARE 135-FRAME DATASET (15 FRAMES PER VIDEO)
# ---------------------------------------------------------
def ensure_135_dataset():
    if os.path.exists("data_135.yaml") and len(glob.glob("yolo_dataset_135/train/images/*.jpg")) >= 80:
        return len(glob.glob("dataset_images_135/*.jpg"))

    img_dir, lbl_dir, ds_dir = "dataset_images_135", "dataset_labels_135", "yolo_dataset_135"
    for d in [img_dir, lbl_dir, ds_dir]:
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    videos = sorted(glob.glob("raw_videos/*.mp4") + glob.glob("raw_videos/*.avi") + glob.glob("raw_videos/*.mov"))
    for vp in videos:
        cap = cv2.VideoCapture(vp)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        base = os.path.splitext(os.path.basename(vp))[0]
        if total > 0:
            step = max(total // 16, 1)
            for idx in range(1, 16):
                fno = min(idx * step, total - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
                ret, frame = cap.read()
                if ret:
                    cv2.imwrite(f"{img_dir}/{base}_f{fno:05d}.jpg", frame)
        cap.release()

    all_imgs = sorted(glob.glob(f"{img_dir}/*.jpg"))
    teacher = YOLO("yolo11n.pt")
    for p in all_imgs:
        res = teacher(p, classes=[0, 24, 26, 28, 39, 63, 67, 73], conf=0.12, imgsz=1280, verbose=False)[0]
        lines = [
            f"{0 if int(b.cls[0]) == 0 else 1} {b.xywhn[0][0]:.6f} {b.xywhn[0][1]:.6f} {b.xywhn[0][2]:.6f} {b.xywhn[0][3]:.6f}"
            for b in res.boxes
        ]
        stem = os.path.splitext(os.path.basename(p))[0]
        with open(f"{lbl_dir}/{stem}.txt", "w") as f:
            f.write("\n".join(lines))

    for split in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            os.makedirs(f"{ds_dir}/{split}/{sub}", exist_ok=True)

    random.seed(42)
    random.shuffle(all_imgs)
    n = len(all_imgs)
    t1, t2 = int(0.70 * n), int(0.85 * n)
    for i, p in enumerate(all_imgs):
        split = "train" if i < t1 else ("val" if i < t2 else "test")
        shutil.copy(p, f"{ds_dir}/{split}/images/")
        stem = os.path.splitext(os.path.basename(p))[0]
        shutil.copy(f"{lbl_dir}/{stem}.txt", f"{ds_dir}/{split}/labels/")

    with open("data_135.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(ds_dir)}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: person\n  1: belonging\n")
    return n

# Ensure original 54-frame yaml exists
if not os.path.exists("data_54.yaml") and os.path.exists("data.yaml"):
    shutil.copy("data.yaml", "data_54.yaml")

frames_135 = ensure_135_dataset()

# ---------------------------------------------------------
# 3. DEFINE ALL 8 EXPERIMENT CONFIGURATIONS
# ---------------------------------------------------------
EXPERIMENTS = [
    {
        "run_id": "Run_02",
        "name": "exp_02_yolo11n_54f_1280px",
        "desc": "Resolution Upgrade: yolo11n, 54 frames, imgsz=1280",
        "weights": "yolo11n.pt",
        "yaml": "data_54.yaml",
        "frames": 54,
        "imgsz": 1280,
        "epochs": 25,
        "batch": 4,
        "mixup": 0.0
    },
    {
        "run_id": "Run_03",
        "name": "exp_03_yolov8n_54f_640px",
        "desc": "Cross-Gen Architecture: yolov8n (3.2M), 54 frames, imgsz=640",
        "weights": "yolov8n.pt",
        "yaml": "data_54.yaml",
        "frames": 54,
        "imgsz": 640,
        "epochs": 25,
        "batch": 8,
        "mixup": 0.0
    },
    {
        "run_id": "Run_04",
        "name": "exp_04_yolov8s_54f_640px",
        "desc": "YOLOv8 Small: yolov8s (11.2M), 54 frames, imgsz=640",
        "weights": "yolov8s.pt",
        "yaml": "data_54.yaml",
        "frames": 54,
        "imgsz": 640,
        "epochs": 25,
        "batch": 8,
        "mixup": 0.0
    },
    {
        "run_id": "Run_05",
        "name": "exp_05_yolo11s_54f_640px",
        "desc": "YOLOv11 Small: yolo11s (9.4M), 54 frames, imgsz=640",
        "weights": "yolo11s.pt",
        "yaml": "data_54.yaml",
        "frames": 54,
        "imgsz": 640,
        "epochs": 25,
        "batch": 8,
        "mixup": 0.0
    },
    {
        "run_id": "Run_06",
        "name": "exp_06_yolo11n_135f_640px",
        "desc": f"Dataset Expansion: yolo11n, {frames_135} frames (15/vid), imgsz=640",
        "weights": "yolo11n.pt",
        "yaml": "data_135.yaml",
        "frames": frames_135,
        "imgsz": 640,
        "epochs": 30,
        "batch": 8,
        "mixup": 0.0
    },
    {
        "run_id": "Run_07",
        "name": "exp_07_yolo11s_135f_640px_aug",
        "desc": f"Scale + Data + Aug: yolo11s, {frames_135} frames, 640px, Mosaic+MixUp",
        "weights": "yolo11s.pt",
        "yaml": "data_135.yaml",
        "frames": frames_135,
        "imgsz": 640,
        "epochs": 35,
        "batch": 8,
        "mixup": 0.15
    },
    {
        "run_id": "Run_08",
        "name": "exp_08_yolo11s_135f_960px_aug",
        "desc": f"High-Res + Scale + Data: yolo11s, {frames_135} frames, 960px, Mosaic+MixUp",
        "weights": "yolo11s.pt",
        "yaml": "data_135.yaml",
        "frames": frames_135,
        "imgsz": 960,
        "epochs": 35,
        "batch": 4,
        "mixup": 0.15
    }
]

# ---------------------------------------------------------
# 4. EXECUTE ALL REMAINING EXPERIMENTS SEQUENTIALLY
# ---------------------------------------------------------
completed = get_completed_runs()
print(f"Already completed runs: {sorted(completed)}")

for exp in EXPERIMENTS:
    if exp["run_id"] in completed:
        print(f"Skipping {exp['run_id']} (already recorded).")
        continue

    print(f"\n==========================================")
    print(f"Starting {exp['run_id']}: {exp['desc']}")
    print(f"==========================================")

    shutil.copy(exp["yaml"], "data.yaml")
    model = YOLO(exp["weights"])

    t_train_start = time.time()
    model.train(
        data="data.yaml",
        epochs=exp["epochs"],
        imgsz=exp["imgsz"],
        batch=exp["batch"],
        mosaic=1.0,
        mixup=exp["mixup"],
        project="runs",
        name=exp["name"],
        exist_ok=True
    )
    train_minutes = (time.time() - t_train_start) / 60.0

    weights_out = f"runs/detect/runs/{exp['name']}/weights/best.pt"
    evaluate_and_log(
        run_id=exp["run_id"],
        experiment_name=exp["name"],
        change_applied=exp["desc"],
        base_weights=exp["weights"],
        dataset_frames=exp["frames"],
        imgsz=exp["imgsz"],
        epochs=exp["epochs"],
        weights_path=weights_out,
        train_time_min=train_minutes
    )

print("\nAll 8 ablation combinations finished! Open 'ablation_report_table.md' to view your complete report tables.")