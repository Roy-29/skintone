from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

XAI_DIR = ROOT / "reports" / "xai"
FIG_DIR = XAI_DIR / "figures"

FIG_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# LOAD OVERALL RESULTS
# ============================================================

grad_overall = pd.read_csv(
    XAI_DIR / "gradcam_overall_metrics.csv"
)

swin_overall = pd.read_csv(
    XAI_DIR /
    "swin_attention_rollout_overall_metrics.csv"
)

overall = pd.concat(
    [
        grad_overall[
            [
                "model",
                "images",
                "accuracy",
                "mean_dice",
                "median_dice",
                "mean_iou",
                "median_iou",
                "mean_confidence",
            ]
        ],
        swin_overall[
            [
                "model",
                "images",
                "accuracy",
                "mean_dice",
                "median_dice",
                "mean_iou",
                "median_iou",
                "mean_confidence",
            ]
        ],
    ],
    ignore_index=True
)

# ============================================================
# LOAD PER-CLASS RESULTS
# ============================================================

grad_class = pd.read_csv(
    XAI_DIR /
    "gradcam_per_class_metrics.csv"
)

swin_class = pd.read_csv(
    XAI_DIR /
    "swin_attention_rollout_per_class_metrics.csv"
)

per_class = pd.concat(
    [
        grad_class[
            [
                "model",
                "true_label",
                "images",
                "accuracy",
                "mean_dice",
                "median_dice",
                "mean_iou",
                "median_iou",
            ]
        ],
        swin_class[
            [
                "model",
                "true_label",
                "images",
                "accuracy",
                "mean_dice",
                "median_dice",
                "mean_iou",
                "median_iou",
            ]
        ],
    ],
    ignore_index=True
)

# ============================================================
# LOAD CORRECT VS WRONG
# ============================================================

grad_correct_wrong = pd.read_csv(
    XAI_DIR /
    "gradcam_correct_vs_wrong.csv"
)

swin_correct_wrong = pd.read_csv(
    XAI_DIR /
    "swin_attention_rollout_correct_vs_wrong.csv"
)

correct_wrong = pd.concat(
    [
        grad_correct_wrong,
        swin_correct_wrong,
    ],
    ignore_index=True
)

# ============================================================
# SAVE COMBINED CSVs
# ============================================================

overall_path = (
    XAI_DIR /
    "final_xai_overall_comparison.csv"
)

per_class_path = (
    XAI_DIR /
    "final_xai_per_class_comparison.csv"
)

correct_wrong_path = (
    XAI_DIR /
    "final_xai_correct_vs_wrong.csv"
)

overall.to_csv(
    overall_path,
    index=False
)

per_class.to_csv(
    per_class_path,
    index=False
)

correct_wrong.to_csv(
    correct_wrong_path,
    index=False
)

# ============================================================
# PRINT TABLE
# ============================================================

print("=" * 80)
print("FINAL XAI COMPARISON")
print("=" * 80)

print(
    overall.to_string(
        index=False
    )
)

print("\nPER-CLASS XAI")
print("=" * 80)

print(
    per_class.to_string(
        index=False
    )
)

# ============================================================
# FIGURE 1
# OVERALL DICE
# ============================================================

plt.figure(
    figsize=(9, 6)
)

sns.barplot(
    data=overall,
    x="model",
    y="mean_dice"
)

plt.title(
    "Mean Dice Score of Explanation Maps"
)

plt.xlabel("Model")
plt.ylabel("Mean Dice")

plt.ylim(
    0,
    min(
        1.0,
        overall["mean_dice"].max() + 0.15
    )
)

plt.tight_layout()

plt.savefig(
    FIG_DIR /
    "xai_mean_dice_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# FIGURE 2
# OVERALL IOU
# ============================================================

plt.figure(
    figsize=(9, 6)
)

sns.barplot(
    data=overall,
    x="model",
    y="mean_iou"
)

plt.title(
    "Mean IoU of Explanation Maps"
)

plt.xlabel("Model")
plt.ylabel("Mean IoU")

plt.ylim(
    0,
    min(
        1.0,
        overall["mean_iou"].max() + 0.15
    )
)

plt.tight_layout()

plt.savefig(
    FIG_DIR /
    "xai_mean_iou_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# FIGURE 3
# XAI ACCURACY
# ============================================================

plt.figure(
    figsize=(9, 6)
)

sns.barplot(
    data=overall,
    x="model",
    y="accuracy"
)

plt.title(
    "Classification Accuracy on XAI Evaluation Subset"
)

plt.xlabel("Model")
plt.ylabel("Accuracy")

plt.ylim(
    0,
    1
)

plt.tight_layout()

plt.savefig(
    FIG_DIR /
    "xai_subset_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# FIGURE 4
# PER-CLASS DICE HEATMAP
# ============================================================

dice_pivot = per_class.pivot(
    index="true_label",
    columns="model",
    values="mean_dice"
)

plt.figure(
    figsize=(10, 6)
)

sns.heatmap(
    dice_pivot,
    annot=True,
    fmt=".3f",
    cmap="viridis",
    vmin=0,
    vmax=1
)

plt.title(
    "Per-Class Explanation Dice"
)

plt.xlabel("Model")
plt.ylabel("Skin Lesion Class")

plt.tight_layout()

plt.savefig(
    FIG_DIR /
    "xai_per_class_dice_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# FIGURE 5
# PER-CLASS IOU HEATMAP
# ============================================================

iou_pivot = per_class.pivot(
    index="true_label",
    columns="model",
    values="mean_iou"
)

plt.figure(
    figsize=(10, 6)
)

sns.heatmap(
    iou_pivot,
    annot=True,
    fmt=".3f",
    cmap="viridis",
    vmin=0,
    vmax=1
)

plt.title(
    "Per-Class Explanation IoU"
)

plt.xlabel("Model")
plt.ylabel("Skin Lesion Class")

plt.tight_layout()

plt.savefig(
    FIG_DIR /
    "xai_per_class_iou_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# FIGURE 6
# CORRECT VS WRONG DICE
# ============================================================

correct_wrong["status"] = (
    correct_wrong["correct"]
    .map(
        {
            True: "Correct",
            False: "Wrong",
            1: "Correct",
            0: "Wrong",
        }
    )
)

plt.figure(
    figsize=(10, 6)
)

sns.barplot(
    data=correct_wrong,
    x="model",
    y="mean_dice",
    hue="status"
)

plt.title(
    "Explanation Dice for Correct vs Wrong Predictions"
)

plt.xlabel("Model")
plt.ylabel("Mean Dice")

plt.ylim(
    0,
    1
)

plt.legend(
    title="Prediction"
)

plt.tight_layout()

plt.savefig(
    FIG_DIR /
    "xai_correct_vs_wrong_dice.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ============================================================
# PRINT OUTPUT
# ============================================================

print("\nSaved CSV files:")
print(overall_path)
print(per_class_path)
print(correct_wrong_path)

print("\nSaved figures:")
for p in sorted(FIG_DIR.glob("*.png")):
    print(p)

print("\nFINAL XAI COMPARISON COMPLETE")