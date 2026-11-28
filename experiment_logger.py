import os
import json
import csv
import time
from datetime import datetime
from ultralytics import YOLO

CSV_FILE = "experiment_history.csv"
JSON_FILE = "experiment_history.json"
MD_FILE = "ablation_report_table.md"
EPOCHS_CSV_FILE = "all_epochs_history.csv"
EPOCHS_JSON_FILE = "all_epochs_history.json"

FIELDNAMES = [
    "run_id",
    "timestamp",
    "experiment_name",
    "change_applied",
    "base_weights",
    "dataset_frames",
    "imgsz",
    "epochs",
    "train_time_min",
    "test_time_sec",
    "val_precision",
    "val_recall",
    "val_map50",
    "test_all_precision",
    "test_all_recall",
    "test_all_map50",
    "test_person_precision",
    "test_person_recall",
    "test_person_map50",
    "test_belonging_precision",
    "test_belonging_recall",
    "test_belonging_map50",
    "inference_ms",
    "weights_path"
]

EPOCH_FIELDNAMES = [
    "run_id",
    "experiment_name",
    "epoch",
    "train_box_loss",
    "train_cls_loss",
    "train_dfl_loss",
    "val_precision",
    "val_recall",
    "val_map50",
    "val_map50_95",
    "val_box_loss",
    "val_cls_loss"
]


def harvest_epoch_metrics(run_id: str, experiment_name: str, results_csv_path: str):
    """Reads Ultralytics results.csv and appends all epochs for this run into master CSV/JSON."""
    if not os.path.exists(results_csv_path):
        print(f"Warning: {results_csv_path} not found for {run_id}.")
        return

    new_rows = []
    with open(results_csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean = {k.strip(): v.strip() for k, v in row.items() if k}
            new_rows.append({
                "run_id": run_id,
                "experiment_name": experiment_name,
                "epoch": int(float(clean.get("epoch", 0))),
                "train_box_loss": round(float(clean.get("train/box_loss", 0)), 4),
                "train_cls_loss": round(float(clean.get("train/cls_loss", 0)), 4),
                "train_dfl_loss": round(float(clean.get("train/dfl_loss", 0)), 4),
                "val_precision": round(float(clean.get("metrics/precision(B)", 0)) * 100, 2),
                "val_recall": round(float(clean.get("metrics/recall(B)", 0)) * 100, 2),
                "val_map50": round(float(clean.get("metrics/mAP50(B)", 0)) * 100, 2),
                "val_map50_95": round(float(clean.get("metrics/mAP50-95(B)", 0)) * 100, 2),
                "val_box_loss": round(float(clean.get("val/box_loss", 0)), 4),
                "val_cls_loss": round(float(clean.get("val/cls_loss", 0)), 4)
            })

    all_epochs = []
    if os.path.exists(EPOCHS_JSON_FILE):
        with open(EPOCHS_JSON_FILE, "r") as f:
            all_epochs = [r for r in json.load(f) if r["run_id"] != run_id]

    all_epochs.extend(new_rows)

    with open(EPOCHS_JSON_FILE, "w") as f:
        json.dump(all_epochs, f, indent=2)

    with open(EPOCHS_CSV_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EPOCH_FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_epochs)

    print(f"Saved {len(new_rows)} epochs for {run_id} into {EPOCHS_CSV_FILE} and {EPOCHS_JSON_FILE}.")


def save_experiment_record(record: dict):
    """Appends best-model summary to CSV, JSON, and updates the Markdown report table."""
    history = []
    if os.path.exists(JSON_FILE):
        with open(JSON_FILE, "r") as f:
            history = json.load(f)

    history = [h for h in history if h["run_id"] != record["run_id"]]
    history.append(record)

    with open(JSON_FILE, "w") as f:
        json.dump(history, f, indent=2)

    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(history)

    with open(MD_FILE, "w") as f:
        f.write("# Experimental Ablation Study — Custom YOLO Occupancy Models\n\n")
        f.write("## Table 1: Overall Unseen Holdout Test Performance & Timing Across Iterations\n\n")
        f.write("| Run | Change Applied | Model | Frames | ImgSz | Epochs | Train Time | Test Time | Test Precision | Test Recall | Test mAP@50 | Speed (ms) |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for r in history:
            f.write(
                f"| **{r['run_id']}** | {r['change_applied']} | `{r['base_weights']}` | {r['dataset_frames']} | "
                f"{r['imgsz']} | {r['epochs']} | {r.get('train_time_min', 0)} min | {r.get('test_time_sec', 0)} s | "
                f"**{r['test_all_precision']}%** | **{r['test_all_recall']}%** | "
                f"**{r['test_all_map50']}%** | {r['inference_ms']} |\n"
            )

        f.write("\n## Table 2: Per-Class Test Breakdown (`person` vs. `belonging`)\n\n")
        f.write("| Run | Change Applied | Person P | Person R | Person mAP@50 | Belonging P | Belonging R | Belonging mAP@50 |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for r in history:
            f.write(
                f"| **{r['run_id']}** | {r['change_applied']} | {r['test_person_precision']}% | {r['test_person_recall']}% | "
                f"{r['test_person_map50']}% | {r['test_belonging_precision']}% | {r['test_belonging_recall']}% | "
                f"{r['test_belonging_map50']}% |\n"
            )
    print(f"Saved {record['run_id']} summary to {CSV_FILE}, {JSON_FILE}, and {MD_FILE}.")


def evaluate_and_log(run_id, experiment_name, change_applied, base_weights, dataset_frames, imgsz, epochs, weights_path, train_time_min=0.0):
    """Logs all epochs, evaluates val/test splits on best weights, and records timings."""
    results_csv = f"runs/detect/runs/{experiment_name}/results.csv"
    harvest_epoch_metrics(run_id, experiment_name, results_csv)

    model = YOLO(weights_path)
    val_res = model.val(data="data.yaml", split="val", imgsz=imgsz, verbose=False)

    t_test_start = time.time()
    test_res = model.val(data="data.yaml", split="test", imgsz=imgsz, project="runs", name=f"eval_{run_id}", exist_ok=True, verbose=False)
    test_time_sec = round(time.time() - t_test_start, 2)

    p_cls = test_res.box.p
    r_cls = test_res.box.r
    map50_cls = test_res.box.ap50

    record = {
        "run_id": run_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "experiment_name": experiment_name,
        "change_applied": change_applied,
        "base_weights": base_weights,
        "dataset_frames": dataset_frames,
        "imgsz": imgsz,
        "epochs": epochs,
        "train_time_min": round(train_time_min, 2),
        "test_time_sec": test_time_sec,
        "val_precision": round(float(val_res.box.mp) * 100, 1),
        "val_recall": round(float(val_res.box.mr) * 100, 1),
        "val_map50": round(float(val_res.box.map50) * 100, 1),
        "test_all_precision": round(float(test_res.box.mp) * 100, 1),
        "test_all_recall": round(float(test_res.box.mr) * 100, 1),
        "test_all_map50": round(float(test_res.box.map50) * 100, 1),
        "test_person_precision": round(float(p_cls[0]) * 100, 1),
        "test_person_recall": round(float(r_cls[0]) * 100, 1),
        "test_person_map50": round(float(map50_cls[0]) * 100, 1),
        "test_belonging_precision": round(float(p_cls[1]) * 100, 1),
        "test_belonging_recall": round(float(r_cls[1]) * 100, 1),
        "test_belonging_map50": round(float(map50_cls[1]) * 100, 1),
        "inference_ms": round(float(test_res.speed["inference"]), 1),
        "weights_path": weights_path
    }
    save_experiment_record(record)
    return record


if __name__ == "__main__":
    # 1. Harvest all 25 epochs each from already-completed Run_01 and Run_02
    harvest_epoch_metrics("Run_01", "occupancy_model", "runs/detect/runs/occupancy_model/results.csv")
    harvest_epoch_metrics("Run_02", "occupancy_model_run02_1280px", "runs/detect/runs/occupancy_model_run02_1280px/results.csv")

    # 2. Backfill train/test timing onto Run_01 and Run_02 summary records
    if os.path.exists(JSON_FILE):
        with open(JSON_FILE, "r") as f:
            existing = json.load(f)
        for item in existing:
            if item["run_id"] == "Run_01":
                item.setdefault("train_time_min", 9.6)
                item.setdefault("test_time_sec", 0.9)
            elif item["run_id"] == "Run_02":
                item.setdefault("train_time_min", 38.1)
                item.setdefault("test_time_sec", 4.4)
            save_experiment_record(item)