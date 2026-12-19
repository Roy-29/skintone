from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(r"D:\SkinLesionResearch")
REPORT_DIR = ROOT / "reports" / "DDI"

PRED_PATH = REPORT_DIR / "ddi_all_model_predictions.csv"

COMMON_CLASSES = [
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

TONE_ORDER = [
    "Fitzpatrick I-II",
    "Fitzpatrick III-IV",
    "Fitzpatrick V-VI",
]

print("=" * 75)
print("DDI COMMON-CLASS SKIN-TONE ANALYSIS")
print("=" * 75)

pred = pd.read_csv(PRED_PATH)

print("\nTotal prediction rows:", len(pred))

# ------------------------------------------------------------
# Map skin tone
# ------------------------------------------------------------

tone_map = {
    "12": "Fitzpatrick I-II",
    "34": "Fitzpatrick III-IV",
    "56": "Fitzpatrick V-VI",
}

pred["skin_tone_group"] = (
    pred["skin_tone"]
    .astype(str)
    .map(tone_map)
)

# ------------------------------------------------------------
# Restrict TRUE classes to common classes
# ------------------------------------------------------------

common = pred[
    pred["true_class"].isin(COMMON_CLASSES)
].copy()

print("\nCommon-class samples:", len(common))

print("\nClass distribution:")
print(
    common["true_class"]
    .value_counts()
    .reindex(COMMON_CLASSES)
    .fillna(0)
    .astype(int)
)

print("\nSkin-tone distribution:")
print(
    common["skin_tone_group"]
    .value_counts()
    .reindex(TONE_ORDER)
)

# ------------------------------------------------------------
# Overall common-class metrics
# ------------------------------------------------------------

overall_rows = []

for model in common["model"].unique():

    temp = common[
        common["model"] == model
    ]

    y_true = temp["true_class"]
    y_pred = temp["pred_class"]

    row = {
        "model": model,
        "n": len(temp),
        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        ),
        "macro_f1_common5": f1_score(
            y_true,
            y_pred,
            labels=COMMON_CLASSES,
            average="macro",
            zero_division=0
        ),
        "macro_precision_common5": precision_score(
            y_true,
            y_pred,
            labels=COMMON_CLASSES,
            average="macro",
            zero_division=0
        ),
        "macro_recall_common5": recall_score(
            y_true,
            y_pred,
            labels=COMMON_CLASSES,
            average="macro",
            zero_division=0
        ),
    }

    overall_rows.append(row)

overall = pd.DataFrame(overall_rows)

overall.to_csv(
    REPORT_DIR / "ddi_common5_overall_metrics.csv",
    index=False
)

print("\n" + "=" * 75)
print("COMMON-5 OVERALL RESULTS")
print("=" * 75)

print(
    overall.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# ------------------------------------------------------------
# Skin-tone subgroup metrics
# ------------------------------------------------------------

tone_rows = []

for model in common["model"].unique():

    model_df = common[
        common["model"] == model
    ]

    for tone in TONE_ORDER:

        temp = model_df[
            model_df["skin_tone_group"] == tone
        ]

        if len(temp) == 0:
            continue

        y_true = temp["true_class"]
        y_pred = temp["pred_class"]

        row = {
            "model": model,
            "skin_tone_group": tone,
            "n": len(temp),
            "accuracy": accuracy_score(
                y_true,
                y_pred
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_true,
                y_pred
            ),
            "macro_f1_common5": f1_score(
                y_true,
                y_pred,
                labels=COMMON_CLASSES,
                average="macro",
                zero_division=0
            ),
            "macro_precision_common5": precision_score(
                y_true,
                y_pred,
                labels=COMMON_CLASSES,
                average="macro",
                zero_division=0
            ),
            "macro_recall_common5": recall_score(
                y_true,
                y_pred,
                labels=COMMON_CLASSES,
                average="macro",
                zero_division=0
            ),
        }

        tone_rows.append(row)

tone_df = pd.DataFrame(tone_rows)

tone_df.to_csv(
    REPORT_DIR / "ddi_common5_skin_tone_metrics.csv",
    index=False
)

print("\n" + "=" * 75)
print("COMMON-5 SKIN-TONE RESULTS")
print("=" * 75)

print(
    tone_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# ------------------------------------------------------------
# Per-class recall by tone
# ------------------------------------------------------------

recall_rows = []

for model in common["model"].unique():

    model_df = common[
        common["model"] == model
    ]

    for tone in TONE_ORDER:

        temp = model_df[
            model_df["skin_tone_group"] == tone
        ]

        for cls in COMMON_CLASSES:

            cls_temp = temp[
                temp["true_class"] == cls
            ]

            support = len(cls_temp)

            if support == 0:
                recall = np.nan
            else:
                recall = (
                    cls_temp["pred_class"] == cls
                ).mean()

            recall_rows.append({
                "model": model,
                "skin_tone_group": tone,
                "class": cls,
                "support": support,
                "recall": recall,
            })

recall_df = pd.DataFrame(recall_rows)

recall_df.to_csv(
    REPORT_DIR / "ddi_common5_per_class_recall_by_tone.csv",
    index=False
)

# ------------------------------------------------------------
# Skin-tone gaps
# ------------------------------------------------------------

gap_rows = []

for model in tone_df["model"].unique():

    temp = tone_df[
        tone_df["model"] == model
    ]

    f1_max = temp["macro_f1_common5"].max()
    f1_min = temp["macro_f1_common5"].min()

    acc_max = temp["accuracy"].max()
    acc_min = temp["accuracy"].min()

    ba_max = temp["balanced_accuracy"].max()
    ba_min = temp["balanced_accuracy"].min()

    gap_rows.append({
        "model": model,
        "macro_f1_max": f1_max,
        "macro_f1_min": f1_min,
        "macro_f1_gap": f1_max - f1_min,
        "accuracy_max": acc_max,
        "accuracy_min": acc_min,
        "accuracy_gap": acc_max - acc_min,
        "balanced_accuracy_max": ba_max,
        "balanced_accuracy_min": ba_min,
        "balanced_accuracy_gap": ba_max - ba_min,
    })

gap_df = pd.DataFrame(gap_rows)

gap_df.to_csv(
    REPORT_DIR / "ddi_common5_skin_tone_gaps.csv",
    index=False
)

print("\n" + "=" * 75)
print("SKIN-TONE PERFORMANCE GAPS")
print("=" * 75)

print(
    gap_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# ------------------------------------------------------------
# Final
# ------------------------------------------------------------

print("\nReports saved to:")
print(REPORT_DIR)

print("\nCOMMON-CLASS ANALYSIS COMPLETE.")