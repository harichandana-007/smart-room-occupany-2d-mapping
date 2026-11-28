import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

# ---------------------------------------------------------
# FIGURE 5.1: Clustered Bar Chart (Best Results Across All 8 Models)
# ---------------------------------------------------------
runs_labels = [
    "Run 01\n(YOLO11n\n54f, 640px)",
    "Run 02\n(YOLO11n\n54f, 1280px)",
    "Run 03\n(YOLOv8n\n54f, 640px)",
    "Run 04\n(YOLOv8s\n54f, 640px)",
    "Run 05\n(YOLO11s\n54f, 640px)",
    "Run 06\n(YOLO11n\n135f, 640px)",
    "Run 07\n(YOLO11s\n135f, Aug)",
    "Run 08\n(YOLO11s\n135f, 960px)"
]

precision = [55.6, 72.6, 72.9, 58.1, 57.4, 84.6, 75.8, 79.9]
recall    = [58.6, 58.8, 53.0, 64.5, 54.0, 66.2, 75.1, 74.7]
map50     = [57.2, 66.8, 60.9, 61.4, 54.5, 73.8, 77.5, 80.4]

x = np.arange(len(runs_labels))
width = 0.26

fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
r1 = ax.bar(x - width, precision, width, label="Test Precision (%)", color="#1e3a8a", edgecolor="black", linewidth=0.6)
r2 = ax.bar(x,         recall,    width, label="Test Recall (%)",    color="#0d9488", edgecolor="black", linewidth=0.6)
r3 = ax.bar(x + width, map50,     width, label="Test mAP@50 (%)",    color="#d97706", edgecolor="black", linewidth=0.6)

for rects in [r1, r2, r3]:
    for rect in rects:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

ax.set_ylabel("Performance Score (%)", fontsize=11, fontweight="bold")
ax.set_title("Unseen Holdout Test Performance Comparison Across All 8 Model Configurations", fontsize=12.5, fontweight="bold", pad=14)
ax.set_xticks(x)
ax.set_xticklabels(runs_labels, fontsize=8.5)
ax.set_ylim(0, 96)
ax.yaxis.grid(True, linestyle="--", alpha=0.45)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5, loc="upper left", ncol=3)
plt.tight_layout()
plt.savefig("fig_5_1_model_comparison.png", dpi=300)
plt.close()
print("[1/4] Saved fig_5_1_model_comparison.png")

# ---------------------------------------------------------
# FIGURE 5.2: Speed vs. Accuracy Trade-Off Scatter Plot
# ---------------------------------------------------------
short_runs = ["Run 01", "Run 02", "Run 03", "Run 04", "Run 05", "Run 06", "Run 07", "Run 08"]
latency    = [71.9, 319.7, 81.4, 214.9, 225.9, 87.6, 203.7, 463.8]
colors     = ["#64748b", "#64748b", "#94a3b8", "#94a3b8", "#64748b", "#0d9488", "#2563eb", "#d97706"]

fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
ax.scatter(latency, map50, c=colors, s=135, edgecolors="black", linewidth=0.9, zorder=3)

offsets = {
    "Run 01": (8, -10), "Run 02": (8, -4), "Run 03": (8, 4), "Run 04": (8, 4),
    "Run 05": (8, -8),  "Run 06": (10, -2), "Run 07": (10, -4), "Run 08": (-135, -14)
}
labels_extra = {
    "Run 06": "Run 06 (Fast Real-Time: 87.6 ms)",
    "Run 08": "Run 08 (Peak Accuracy: 80.4%)"
}

for i, txt in enumerate(short_runs):
    label = labels_extra.get(txt, txt)
    dx, dy = offsets[txt]
    ax.annotate(label, (latency[i], map50[i]), xytext=(dx, dy), textcoords="offset points",
                fontsize=8.5, fontweight="bold" if txt in labels_extra else "normal")

ax.axvline(x=100, color="#0d9488", linestyle="--", alpha=0.55, label="Real-Time CPU Threshold (~100 ms)")
ax.set_xlabel("CPU Inference Latency (ms / frame) — Lower is Faster", fontsize=10.5, fontweight="bold")
ax.set_ylabel("Unseen Test mAP@50 (%) — Higher is Better", fontsize=10.5, fontweight="bold")
ax.set_title("Accuracy vs. Inference Latency Trade-Off Across All 8 Models", fontsize=12, fontweight="bold", pad=12)
ax.set_xlim(40, 520)
ax.set_ylim(50, 86)
ax.grid(True, linestyle="--", alpha=0.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("fig_5_2_speed_vs_accuracy.png", dpi=300)
plt.close()
print("[2/4] Saved fig_5_2_speed_vs_accuracy.png")

# ---------------------------------------------------------
# FIGURE 5.3: Per-Class Comparison (Person vs. Belonging)
# ---------------------------------------------------------
try:
    df_exp = pd.read_csv("experiment_history.csv")
    id_col = [c for c in df_exp.columns if "run" in c.lower()][0]
    sub = df_exp[df_exp[id_col].astype(str).str.contains("01|06|08")].copy()
    p_col = [c for c in df_exp.columns if "person" in c.lower() and "map" in c.lower()][0]
    b_col = [c for c in df_exp.columns if "belong" in c.lower() and "map" in c.lower()][0]

    p_vals = sub[p_col].astype(float) * (100 if sub[p_col].astype(float).max() <= 1.0 else 1)
    b_vals = sub[b_col].astype(float) * (100 if sub[b_col].astype(float).max() <= 1.0 else 1)

    x3 = np.arange(len(sub))
    w3 = 0.32
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=300)
    b1 = ax.bar(x3 - w3/2, p_vals, w3, label="Class 0: Person mAP@50 (%)", color="#1e3a8a", edgecolor="black", linewidth=0.6)
    b2 = ax.bar(x3 + w3/2, b_vals, w3, label="Class 1: Belonging mAP@50 (%)", color="#f59e0b", edgecolor="black", linewidth=0.6)
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels(["Run 01 (Baseline)", "Run 06 (Expanded Nano)", "Run 08 (Champion Small)"][:len(sub)], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Test mAP@50 (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Per-Class Detection Performance: Human Occupants vs. Desk Belongings", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_ylim(0, 108)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.savefig("fig_5_3_per_class_map.png", dpi=300)
    plt.close()
    print("[3/4] Saved fig_5_3_per_class_map.png")
except Exception as e:
    print("[3/4] Skipped per-class chart:", e)

# ---------------------------------------------------------
# FIGURE 5.4: Run 08 Epoch-by-Epoch Training Convergence
# ---------------------------------------------------------
try:
    df_ep = pd.read_csv("all_epochs_history.csv")
    id_col = [c for c in df_ep.columns if "run" in c.lower()][0]
    r8 = df_ep[df_ep[id_col].astype(str).str.contains("08")].sort_values("epoch")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=300)
    loss_col = [c for c in r8.columns if "train" in c.lower() and "box" in c.lower()][0]
    ax1.plot(r8["epoch"], r8[loss_col], label="Train Box Loss", color="#1e3a8a", linewidth=2)
    val_loss_cols = [c for c in r8.columns if "val" in c.lower() and "box" in c.lower()]
    if val_loss_cols:
        ax1.plot(r8["epoch"], r8[val_loss_cols[0]], label="Val Box Loss", color="#0d9488", linestyle="--", linewidth=2)
    ax1.set_title("Run 08 Bounding-Box Loss Convergence", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Box Loss", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=9)

    map_col = [c for c in r8.columns if "map50" in c.lower() and "95" not in c.lower()][0]
    vals = r8[map_col].astype(float) * (100 if r8[map_col].astype(float).max() <= 1.0 else 1)
    ax2.plot(r8["epoch"], vals, label="Validation mAP@50 (%)", color="#d97706", linewidth=2.2)
    ax2.set_title("Run 08 Validation mAP@50 Progression", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("mAP@50 (%)", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=9, loc="lower right")

    plt.tight_layout()
    plt.savefig("fig_5_4_run08_convergence.png", dpi=300)
    plt.close()
    print("[4/4] Saved fig_5_4_run08_convergence.png")
except Exception as e:
    print("[4/4] Skipped convergence chart:", e)
