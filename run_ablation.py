from ultralytics import YOLO
from experiment_logger import evaluate_and_log

# Run 02: Isolate High-Resolution Training (imgsz=1280) on the exact same 54-frame split
model = YOLO("yolo11n.pt")
model.train(
    data="data.yaml",
    epochs=25,
    imgsz=1280,
    batch=4,
    project="runs",
    name="occupancy_model_run02_1280px",
    exist_ok=True
)

weights_path = "runs/detect/runs/occupancy_model_run02_1280px/weights/best.pt"

evaluate_and_log(
    run_id="Run_02",
    experiment_name="occupancy_model_run02_1280px",
    change_applied="Resolution Upgrade: imgsz 640 -> 1280 (same 54 frames, yolo11n)",
    base_weights="yolo11n.pt",
    dataset_frames=54,
    imgsz=1280,
    epochs=25,
    weights_path=weights_path
)