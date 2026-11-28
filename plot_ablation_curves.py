import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("all_epochs_history.csv")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)
metrics = [
    ("val_precision", "Validation Precision (%)"),
    ("val_recall", "Validation Recall (%)"),
    ("val_map50", "Validation mAP@50 (%)")
]

for ax, (col, title) in zip(axes, metrics):
    for run_id, grp in df.groupby("run_id"):
        ax.plot(grp["epoch"], grp[col], marker="o", markersize=3, linewidth=1.6, label=run_id)
    ax.set_title(title, fontname="Times New Roman", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", fontname="Times New Roman", fontsize=10)
    ax.set_ylabel("Percentage (%)", fontname="Times New Roman", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("ablation_learning_curves.png")
print("Saved ablation_learning_curves.png successfully!")