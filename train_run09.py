import csv
import os
import time
from ultralytics import YOLO

DATA_YAML = os.path.abspath("yolo_dataset_v3/data.yaml")
RUN09_NAME = "exp_09_yolo11s_135f_960px_3class"
CSV_LOG_PATH = "experiment_history.csv"

def train_run09():
    if not os.path.exists(DATA_YAML):
        raise FileNotFoundError(
            f"Could not find {DATA_YAML}. Extract your Roboflow YOLOv11 export into 'yolo_dataset_v3/' first."
        )

    weights_path = os.path.join("runs", "detect", "runs", RUN09_NAME, "weights", "best.pt")
    if os.path.exists(weights_path):
        print(f"[SKIP] {RUN09_NAME} already trained at {weights_path}")
        return

    print(f"[START] Skipping Runs 01-08 -> Starting Run_09 ({RUN09_NAME}) on cleaned 3-class dataset...")
    t0 = time.time()

    model = YOLO("yolo11s.pt")
    model.train(
        data=DATA_YAML,
        epochs=35,
        imgsz=960,
        batch=8,
        project="runs/detect/runs",
        name=RUN09_NAME,
        mosaic=1.0,
        mixup=0.15,
        scale=0.5,
        seed=42,
        exist_ok=True
    )
    train_mins = (time.time() - t0) / 60.0

    # Evaluate on unseen test split
    best_model = YOLO(weights_path)
    metrics = best_model.val(data=DATA_YAML, split="test", imgsz=960)
    test_p = float(metrics.box.mp) * 100.0
    test_r = float(metrics.box.mr) * 100.0
    test_map50 = float(metrics.box.map50) * 100.0
    speed_ms = float(metrics.speed["inference"])

    print(
        f"\n[DONE] Run_09 Finished in {train_mins:.1f} min | "
        f"Precision: {test_p:.1f}% | Recall: {test_r:.1f}% | "
        f"mAP@50: {test_map50:.1f}% | Speed: {speed_ms:.1f} ms/frame"
    )

    file_exists = os.path.exists(CSV_LOG_PATH)
    with open(CSV_LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Run_ID", "Model", "Frames", "ImgSz", "Epochs", "Train_Min", "Precision", "Recall", "mAP50", "Speed_ms"])
        writer.writerow(["Run_09", "yolo11s (3-class)", 135, 960, 35, f"{train_mins:.1f}", f"{test_p:.1f}%", f"{test_r:.1f}%", f"{test_map50:.1f}%", f"{speed_ms:.1f}"])

if __name__ == "__main__":
    train_run09()