import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

RUN09_RESULTS_CSV = os.path.join(
    "runs", "detect", "runs", "detect", "runs",
    "exp_09_yolo11s_135f_960px_3class", "results.csv"
)

# ---------------------------------------------------------
# 0. DELETE PREVIOUS GRAPH FILES
# ---------------------------------------------------------
old_files = [
    "fig_5_1_model_comparison.png",
    "fig_5_2_speed_vs_accuracy.png",
    "fig_5_3_per_class_map.png",
    "fig_5_4_run08_convergence.png",
    "fig_5_4_run09_convergence.png",
    "ablation_learning_curves.png",
    "ablation_learning_curves.jpg",
]
for f in old_files:
    if os.path.exists(f):
        os.remove(f)
        print(f"[CLEAN] Removed old graph: {f}")

# ---------------------------------------------------------
# FIGURE 5.1: Clustered Bar Chart (All 9 Model Configurations)
# ---------------------------------------------------------
runs_labels = [
    "Run 01\n(YOLO11n\n54f, 640px)",
    "Run 02\n(YOLO11n\n54f, 1280px)",
    "Run 03\n(YOLOv8n\n54f, 640px)",
    "Run 04\n(YOLOv8s\n54f, 640px)",
    "Run 05\n(YOLO11s\n54f, 640px)",
    "Run 06\n(YOLO11n\n135f, 640px)",
    "Run 07\n(YOLO11s\n135f, Aug)",
    "Run 08\n(YOLO11s\n135f, 960px)",
    "Run 09\n(YOLO11s\n3-Class 960px)"
]

precision = [55.6, 72.6, 72.9, 58.1, 57.4, 84.6, 75.8, 79.9, 85.9]
recall    = [58.6, 58.8, 53.0, 64.5, 54.0, 66.2, 75.1, 74.7, 75.8]
map50     = [57.2, 66.8, 60.9, 61.4, 54.5, 73.8, 77.5, 80.4, 83.3]

x = np.arange(len(runs_labels))
width = 0.27

fig, ax = plt.subplots(figsize=(12.2, 5.4), dpi=300)
r1 = ax.bar(x - width, precision, width, label="Test Precision (%)", color="#1e3a8a", edgecolor="black", linewidth=0.6)
r2 = ax.bar(x,         recall,    width, label="Test Recall (%)",    color="#0d9488", edgecolor="black", linewidth=0.6)
r3 = ax.bar(x + width, map50,     width, label="Test mAP@50 (%)",    color="#d97706", edgecolor="black", linewidth=0.6)

for rects in [r1, r2, r3]:
    for rect in rects:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

ax.set_ylabel("Performance Score (%)", fontsize=11, fontweight="bold")
ax.set_title("Unseen Holdout Test Performance Comparison Across All 9 Model Configurations", fontsize=12.5, fontweight="bold", pad=14)
ax.set_xticks(x)
ax.set_xticklabels(runs_labels, fontsize=8.2)
ax.set_ylim(0, 98)
ax.yaxis.grid(True, linestyle="--", alpha=0.45)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5, loc="upper left", ncol=3)
plt.tight_layout()
plt.savefig("fig_5_1_model_comparison.png", dpi=300)
plt.close()
print("[1/5] Saved fig_5_1_model_comparison.png")

# ---------------------------------------------------------
# FIGURE 5.2: Speed vs. Accuracy Trade-Off Scatter Plot (All 9 Runs)
# ---------------------------------------------------------
short_runs = ["Run 01", "Run 02", "Run 03", "Run 04", "Run 05", "Run 06", "Run 07", "Run 08", "Run 09"]
latency    = [71.9, 319.7, 81.4, 214.9, 225.9, 87.6, 203.7, 463.8, 387.4]
colors     = ["#64748b", "#64748b", "#94a3b8", "#94a3b8", "#64748b", "#0d9488", "#2563eb", "#d97706", "#dc2626"]

fig, ax = plt.subplots(figsize=(9.0, 5.0), dpi=300)
ax.scatter(latency, map50, c=colors, s=140, edgecolors="black", linewidth=0.9, zorder=3)

offsets = {
    "Run 01": (8, -10),
    "Run 02": (8, -4),
    "Run 03": (8, 4),
    "Run 04": (8, 4),
    "Run 05": (8, -8),
    "Run 06": (10, -2),
    "Run 07": (10, -4),
    "Run 08": (-145, -14),
    "Run 09": (-165, 8)
}
labels_extra = {
    "Run 06": "Run 06 (Fast Real-Time: 87.6 ms)",
    "Run 08": "Run 08 (2-Class Best: 80.4%)",
    "Run 09": "Run 09 (Unified 3-Class Best: 83.3%)"
}

for i, txt in enumerate(short_runs):
    label = labels_extra.get(txt, txt)
    dx, dy = offsets[txt]
    ax.annotate(label, (latency[i], map50[i]), xytext=(dx, dy), textcoords="offset points",
                fontsize=8.5, fontweight="bold" if txt in labels_extra else "normal")

ax.axvline(x=100, color="#0d9488", linestyle="--", alpha=0.55, label="Real-Time CPU Threshold (~100 ms)")
ax.set_xlabel("CPU Inference Latency (ms / frame) — Lower is Faster", fontsize=10.5, fontweight="bold")
ax.set_ylabel("Unseen Test mAP@50 (%) — Higher is Better", fontsize=10.5, fontweight="bold")
ax.set_title("Accuracy vs. Inference Latency Trade-Off Across All 9 Models", fontsize=12, fontweight="bold", pad=12)
ax.set_xlim(40, 530)
ax.set_ylim(50, 89)
ax.grid(True, linestyle="--", alpha=0.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("fig_5_2_speed_vs_accuracy.png", dpi=300)
plt.close()
print("[2/5] Saved fig_5_2_speed_vs_accuracy.png")

# ---------------------------------------------------------
# FIGURE 5.3: Per-Class Detection Comparison (Runs 01, 06, 08, 09)
# ---------------------------------------------------------
stage_labels = [
    "Run 01\n(Baseline Nano)",
    "Run 06\n(Expanded Nano)",
    "Run 08\n(2-Class Small)",
    "Run 09\n(Unified 3-Class Small)"
]
person_map    = [77.5, 91.1, 93.5, 93.4]
belonging_map = [36.9, 56.5, 67.2, 66.1]
chair_map     = [0.0,  0.0,  0.0,  90.3]  # Class 2 introduced in Run 09

x3 = np.arange(len(stage_labels))
w3 = 0.26

fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=300)
b1 = ax.bar(x3 - w3, person_map,    w3, label="Class 0: Person mAP@50 (%)",      color="#1e3a8a", edgecolor="black", linewidth=0.6)
b2 = ax.bar(x3,      belonging_map, w3, label="Class 1: Belonging mAP@50 (%)",   color="#f59e0b", edgecolor="black", linewidth=0.6)
b3 = ax.bar(x3 + w3, chair_map,     w3, label="Class 2: Empty Chair mAP@50 (%)", color="#16a34a", edgecolor="black", linewidth=0.6)

for bars in [b1, b2, b3]:
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold")

ax.set_xticks(x3)
ax.set_xticklabels(stage_labels, fontsize=9.2, fontweight="bold")
ax.set_ylabel("Unseen Test mAP@50 (%)", fontsize=10.5, fontweight="bold")
ax.set_title("Per-Class Detection Performance Across Key Architectural Milestones", fontsize=11.5, fontweight="bold", pad=12)
ax.set_ylim(0, 108)
ax.yaxis.grid(True, linestyle="--", alpha=0.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(fontsize=8.8, loc="upper left")
plt.tight_layout()
plt.savefig("fig_5_3_per_class_map.png", dpi=300)
plt.close()
print("[3/5] Saved fig_5_3_per_class_map.png")

# ---------------------------------------------------------
# FIGURE 5.4: Run 09 Epoch-by-Epoch Training Convergence
# ---------------------------------------------------------
if os.path.exists(RUN09_RESULTS_CSV):
    df_r9 = pd.read_csv(RUN09_RESULTS_CSV)
    df_r9.columns = df_r9.columns.str.strip()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)
    ax1.plot(df_r9["epoch"], df_r9["train/box_loss"], label="Train Box Loss", color="#1e3a8a", linewidth=2)
    ax1.plot(df_r9["epoch"], df_r9["val/box_loss"],   label="Val Box Loss",   color="#0d9488", linestyle="--", linewidth=2)
    ax1.set_title("Run 09 (3-Class) Bounding-Box Loss Convergence", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Box Loss", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=9)

    val_map50_r9 = df_r9["metrics/mAP50(B)"].astype(float) * 100.0
    ax2.plot(df_r9["epoch"], val_map50_r9, label="Validation mAP@50 (%)", color="#dc2626", linewidth=2.2)
    ax2.set_title("Run 09 (3-Class) Validation mAP@50 Progression", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("mAP@50 (%)", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=9, loc="lower right")

    plt.tight_layout()
    plt.savefig("fig_5_4_run09_convergence.png", dpi=300)
    plt.close()
    print("[4/5] Saved fig_5_4_run09_convergence.png")
else:
    print(f"[4/5] Warning: {RUN09_RESULTS_CSV} not found.")

# ---------------------------------------------------------
# FIGURE 5.5: Multi-Run Ablation Learning Curves (Runs 01-09)
# ---------------------------------------------------------
if os.path.exists("all_epochs_history.csv"):
    df_all = pd.read_csv("all_epochs_history.csv")

    if os.path.exists(RUN09_RESULTS_CSV):
        df_r9 = pd.read_csv(RUN09_RESULTS_CSV)
        df_r9.columns = df_r9.columns.str.strip()
        r9_formatted = pd.DataFrame({
            "run_id": "Run_09",
            "epoch": df_r9["epoch"],
            "val_precision": df_r9["metrics/precision(B)"].astype(float) * 100.0,
            "val_recall": df_r9["metrics/recall(B)"].astype(float) * 100.0,
            "val_map50": df_r9["metrics/mAP50(B)"].astype(float) * 100.0
        })
        df_all = pd.concat([df_all[df_all["run_id"] != "Run_09"], r9_formatted], ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=300)
    metrics = [
        ("val_precision", "Validation Precision (%)"),
        ("val_recall", "Validation Recall (%)"),
        ("val_map50", "Validation mAP@50 (%)")
    ]

    for ax, (col, title) in zip(axes, metrics):
        for run_id, grp in df_all.groupby("run_id"):
            lw = 2.4 if run_id == "Run_09" else 1.5
            ms = 3.5 if run_id == "Run_09" else 2.5
            ax.plot(grp["epoch"], grp[col], marker="o", markersize=ms, linewidth=lw, label=run_id)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10, fontweight="bold")
        ax.set_ylabel("Percentage (%)", fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8, ncol=2)

    plt.tight_layout()
    plt.savefig("ablation_learning_curves.png", dpi=300)
    plt.close()
    print("[5/5] Saved ablation_learning_curves.png successfully!")
else:
    print("[5/5] Warning: all_epochs_history.csv not found.")