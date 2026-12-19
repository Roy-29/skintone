from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

REPORT_DIR = ROOT / "reports"
FINAL_DIR = REPORT_DIR / "FINAL_RESULTS"

THESIS_DIR = FINAL_DIR / "THESIS_TABLES"
FIG_DIR = THESIS_DIR / "FIGURES"

THESIS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CLASSES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

MODELS = [
    "ResNet-50",
    "EfficientNet-B0",
    "Swin-Tiny",
]


# ============================================================
# HELPERS
# ============================================================

def load_csv(filename):
    path = FINAL_DIR / filename

    if not path.exists():
        print(f"[WARNING] Missing: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)

    print(
        f"[OK] {filename}: {len(df)} rows"
    )

    return df


def save_table(df, filename):
    path = THESIS_DIR / filename

    df.to_csv(
        path,
        index=False,
    )

    print(f"[TABLE] {path}")

    return path


def format_numeric(df, decimals=4):
    result = df.copy()

    for col in result.columns:
        if pd.api.types.is_numeric_dtype(
            result[col]
        ):
            result[col] = result[col].round(
                decimals
            )

    return result


def safe_model_order(df):

    if "model" not in df.columns:
        return df

    order = [
        x for x in MODELS
        if x in df["model"].unique()
    ]

    df = df.copy()

    df["model"] = pd.Categorical(
        df["model"],
        categories=order,
        ordered=True,
    )

    return df.sort_values(
        "model"
    ).reset_index(
        drop=True
    )


# ============================================================
# LOAD MASTER DATA
# ============================================================

print("=" * 80)
print("THESIS RESULTS TABLES + FIGURES")
print("=" * 80)

master_model = load_csv(
    "master_model_results.csv"
)

master_external = load_csv(
    "master_external_results.csv"
)

generalization = load_csv(
    "master_generalization.csv"
)

per_class_generalization = load_csv(
    "master_per_class_generalization.csv"
)

internal_per_class = load_csv(
    "master_internal_per_class.csv"
)

xai = load_csv(
    "master_xai.csv"
)

xai_per_class = load_csv(
    "master_xai_per_class.csv"
)

calibration = load_csv(
    "master_calibration.csv"
)

calibration_per_class = load_csv(
    "master_calibration_per_class.csv"
)

robustness = load_csv(
    "master_robustness.csv"
)

robustness_corruption = load_csv(
    "master_robustness_by_corruption.csv"
)

robustness_worst = load_csv(
    "master_robustness_worst_cases.csv"
)

failure = load_csv(
    "master_failure_analysis.csv"
)

failure_pairs = load_csv(
    "master_failure_confusion_pairs.csv"
)

high_confidence = load_csv(
    "master_high_confidence_errors.csv"
)

bootstrap = load_csv(
    "master_paired_bootstrap.csv"
)

mcnemar = load_csv(
    "master_mcnemar.csv"
)


# ============================================================
# TABLE 1
# INTERNAL MODEL PERFORMANCE
# ============================================================

print("\nCreating Table 1...")

if not master_model.empty:

    cols = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
    ]

    cols = [
        c for c in cols
        if c in master_model.columns
    ]

    table1 = (
        master_model[cols]
        .copy()
    )

    table1 = safe_model_order(
        table1
    )

    table1 = table1.rename(
        columns={
            "model": "Model",
            "accuracy": "Accuracy",
            "balanced_accuracy":
                "Balanced Accuracy",
            "macro_f1": "Macro-F1",
            "macro_precision":
                "Macro Precision",
            "macro_recall":
                "Macro Recall",
        }
    )

    table1 = format_numeric(
        table1
    )

    save_table(
        table1,
        "Table_1_Internal_Model_Performance.csv",
    )


# ============================================================
# TABLE 2
# INTERNAL PER-CLASS PERFORMANCE
# ============================================================

print("\nCreating Table 2...")

if not internal_per_class.empty:

    table2 = (
        internal_per_class
        .copy()
    )

    table2 = table2[
        [
            "model",
            "class",
            "support",
            "precision",
            "recall",
            "f1",
        ]
    ]

    table2 = safe_model_order(
        table2
    )

    table2 = table2.rename(
        columns={
            "model": "Model",
            "class": "Class",
            "support": "Support",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
        }
    )

    table2 = format_numeric(
        table2
    )

    save_table(
        table2,
        "Table_2_PerClass_Internal_Performance.csv",
    )


# ============================================================
# TABLE 3
# STATISTICAL MODEL COMPARISON
# ============================================================

print("\nCreating Table 3...")

frames = []

if not bootstrap.empty:

    temp = bootstrap.copy()

    temp["analysis"] = (
        "Paired Bootstrap Macro-F1"
    )

    frames.append(
        temp
    )

if not mcnemar.empty:

    temp = mcnemar.copy()

    temp["analysis"] = (
        "McNemar Test"
    )

    frames.append(
        temp
    )

if frames:

    table3 = pd.concat(
        frames,
        ignore_index=True,
    )

    table3 = format_numeric(
        table3
    )

    save_table(
        table3,
        "Table_3_Statistical_Model_Comparison.csv",
    )


# ============================================================
# TABLE 4
# CROSS-DATASET GENERALIZATION
# ============================================================

print("\nCreating Table 4...")

if not generalization.empty:

    cols = [
        "model",

        "internal_accuracy",
        "external_accuracy",
        "accuracy_gap",

        "internal_balanced_accuracy",
        "external_balanced_accuracy",
        "balanced_accuracy_gap",

        "internal_macro_f1",
        "external_macro_f1",
        "macro_f1_gap",

        "internal_macro_auroc",
        "external_macro_auroc",
        "macro_auroc_gap",
    ]

    cols = [
        c for c in cols
        if c in generalization.columns
    ]

    table4 = (
        generalization[cols]
        .copy()
    )

    table4 = safe_model_order(
        table4
    )

    table4 = table4.rename(
        columns={
            "model": "Model",

            "internal_accuracy":
                "Internal Accuracy",

            "external_accuracy":
                "External Accuracy",

            "accuracy_gap":
                "Accuracy Gap",

            "internal_balanced_accuracy":
                "Internal Balanced Accuracy",

            "external_balanced_accuracy":
                "External Balanced Accuracy",

            "balanced_accuracy_gap":
                "Balanced Accuracy Gap",

            "internal_macro_f1":
                "Internal Macro-F1",

            "external_macro_f1":
                "External Macro-F1",

            "macro_f1_gap":
                "Macro-F1 Gap",

            "internal_macro_auroc":
                "Internal Macro-AUROC",

            "external_macro_auroc":
                "External Macro-AUROC",

            "macro_auroc_gap":
                "Macro-AUROC Gap",
        }
    )

    table4 = format_numeric(
        table4
    )

    save_table(
        table4,
        "Table_4_CrossDataset_Generalization.csv",
    )


# ============================================================
# TABLE 5
# PER-CLASS GENERALIZATION
# ============================================================

print("\nCreating Table 5...")

if not per_class_generalization.empty:

    table5 = (
        per_class_generalization
        .copy()
    )

    cols = [
        "model",
        "class",
        "f1_internal",
        "f1_external",
        "f1_gap",
        "recall_internal",
        "recall_external",
        "recall_gap",
    ]

    cols = [
        c for c in cols
        if c in table5.columns
    ]

    table5 = table5[
        cols
    ]

    table5 = safe_model_order(
        table5
    )

    table5 = table5.rename(
        columns={
            "model": "Model",
            "class": "Class",
            "f1_internal":
                "Internal F1",
            "f1_external":
                "External F1",
            "f1_gap":
                "F1 Gap",
            "recall_internal":
                "Internal Recall",
            "recall_external":
                "External Recall",
            "recall_gap":
                "Recall Gap",
        }
    )

    table5 = format_numeric(
        table5
    )

    save_table(
        table5,
        "Table_5_PerClass_Generalization.csv",
    )


# ============================================================
# TABLE 6
# XAI
# ============================================================

print("\nCreating Table 6...")

if not xai.empty:

    cols = [
        "model",
        "images",
        "accuracy",
        "mean_dice",
        "median_dice",
        "mean_iou",
        "median_iou",
        "mean_confidence",
    ]

    cols = [
        c for c in cols
        if c in xai.columns
    ]

    table6 = xai[
        cols
    ].copy()

    table6 = safe_model_order(
        table6
    )

    table6 = table6.rename(
        columns={
            "model": "Model",
            "images": "Images",
            "accuracy":
                "XAI Subset Accuracy",
            "mean_dice":
                "Mean Dice",
            "median_dice":
                "Median Dice",
            "mean_iou":
                "Mean IoU",
            "median_iou":
                "Median IoU",
            "mean_confidence":
                "Mean Confidence",
        }
    )

    table6 = format_numeric(
        table6
    )

    save_table(
        table6,
        "Table_6_XAI_Quantitative_Results.csv",
    )


# ============================================================
# TABLE 7
# CALIBRATION
# ============================================================

print("\nCreating Table 7...")

if not calibration.empty:

    cols = [
        "model",
        "dataset",
        "images",
        "accuracy",
        "mean_confidence",
        "ece",
        "brier_score",
        "nll",
    ]

    cols = [
        c for c in cols
        if c in calibration.columns
    ]

    table7 = (
        calibration[cols]
        .copy()
    )

    table7 = table7.rename(
        columns={
            "model": "Model",
            "dataset": "Dataset",
            "images": "Images",
            "accuracy": "Accuracy",
            "mean_confidence":
                "Mean Confidence",
            "ece": "ECE",
            "brier_score":
                "Brier Score",
            "nll": "NLL",
        }
    )

    table7 = format_numeric(
        table7
    )

    save_table(
        table7,
        "Table_7_Calibration.csv",
    )


# ============================================================
# TABLE 8
# ROBUSTNESS
# ============================================================

print("\nCreating Table 8...")

if not robustness_corruption.empty:

    table8 = (
        robustness_corruption
        .copy()
    )

    cols = [
        "model",
        "corruption",
        "mean_accuracy",
        "mean_balanced_accuracy",
        "mean_macro_f1",
        "mean_auroc",
        "mean_accuracy_drop",
        "mean_macro_f1_drop",
    ]

    cols = [
        c for c in cols
        if c in table8.columns
    ]

    table8 = table8[
        cols
    ]

    table8 = safe_model_order(
        table8
    )

    table8 = table8.rename(
        columns={
            "model": "Model",
            "corruption": "Corruption",
            "mean_accuracy":
                "Mean Accuracy",
            "mean_balanced_accuracy":
                "Mean Balanced Accuracy",
            "mean_macro_f1":
                "Mean Macro-F1",
            "mean_auroc":
                "Mean AUROC",
            "mean_accuracy_drop":
                "Mean Accuracy Drop",
            "mean_macro_f1_drop":
                "Mean Macro-F1 Drop",
        }
    )

    table8 = format_numeric(
        table8
    )

    save_table(
        table8,
        "Table_8_Robustness.csv",
    )


# ============================================================
# TABLE 9
# FAILURE ANALYSIS
# ============================================================

print("\nCreating Table 9...")

if not failure.empty:

    table9 = (
        failure[
            failure["dataset"]
            == "BCN20000 External"
        ]
        .copy()
    )

    cols = [
        "model",
        "images",
        "accuracy",
        "errors",
        "error_rate",
        "mean_confidence",
    ]

    cols = [
        c for c in cols
        if c in table9.columns
    ]

    table9 = table9[
        cols
    ]

    table9 = safe_model_order(
        table9
    )

    table9 = table9.rename(
        columns={
            "model": "Model",
            "images": "Images",
            "accuracy": "Accuracy",
            "errors": "Errors",
            "error_rate": "Error Rate",
            "mean_confidence":
                "Mean Confidence",
        }
    )

    table9 = format_numeric(
        table9
    )

    save_table(
        table9,
        "Table_9_Failure_Analysis.csv",
    )


# ============================================================
# ADDITIONAL TABLE
# TOP CONFUSION PAIRS
# ============================================================

print("\nCreating additional confusion table...")

if not failure_pairs.empty:

    ext_pairs = failure_pairs[
        failure_pairs["dataset"]
        == "BCN20000 External"
    ].copy()

    if not ext_pairs.empty:

        ext_pairs = (
            ext_pairs
            .sort_values(
                [
                    "model",
                    "errors",
                ],
                ascending=[
                    True,
                    False,
                ],
            )
            .groupby(
                "model"
            )
            .head(5)
        )

        ext_pairs = safe_model_order(
            ext_pairs
        )

        ext_pairs = ext_pairs.rename(
            columns={
                "model": "Model",
                "true_label": "True Class",
                "pred_label":
                    "Predicted Class",
                "errors": "Errors",
                "percentage_of_errors":
                    "% of Errors",
            }
        )

        ext_pairs = format_numeric(
            ext_pairs
        )

        save_table(
            ext_pairs,
            "Table_9A_Top_External_Confusions.csv",
        )


# ============================================================
# FIGURE 1
# INTERNAL MODEL PERFORMANCE
# ============================================================

print("\nCreating Figure 1...")

if not master_model.empty:

    plot_df = master_model[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
        ]
    ].copy()

    plot_df = plot_df.melt(
        id_vars="model",
        var_name="Metric",
        value_name="Score",
    )

    metric_map = {
        "accuracy": "Accuracy",
        "balanced_accuracy":
            "Balanced Accuracy",
        "macro_f1": "Macro-F1",
    }

    plot_df["Metric"] = (
        plot_df["Metric"]
        .map(metric_map)
    )

    plt.figure(
        figsize=(10, 6)
    )

    sns.barplot(
        data=plot_df,
        x="model",
        y="Score",
        hue="Metric",
    )

    plt.xlabel(
        "Model"
    )

    plt.ylabel(
        "Score"
    )

    plt.title(
        "Internal Test Performance"
    )

    plt.ylim(
        0,
        1
    )

    plt.legend(
        title="Metric"
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR
        / "Figure_1_Internal_Model_Performance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# FIGURE 2
# GENERALIZATION GAP
# ============================================================

print("\nCreating Figure 2...")

if not generalization.empty:

    plot_df = generalization[
        [
            "model",
            "internal_macro_f1",
            "external_macro_f1",
        ]
    ].copy()

    plot_df = plot_df.melt(
        id_vars="model",
        var_name="Dataset",
        value_name="Macro-F1",
    )

    plot_df["Dataset"] = (
        plot_df["Dataset"]
        .replace(
            {
                "internal_macro_f1":
                    "HAM10000 Internal",
                "external_macro_f1":
                    "BCN20000 External",
            }
        )
    )

    plt.figure(
        figsize=(10, 6)
    )

    sns.barplot(
        data=plot_df,
        x="model",
        y="Macro-F1",
        hue="Dataset",
    )

    plt.xlabel(
        "Model"
    )

    plt.ylabel(
        "Macro-F1"
    )

    plt.title(
        "Internal vs External Macro-F1"
    )

    plt.ylim(
        0,
        1
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR
        / "Figure_2_Generalization_MacroF1.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# FIGURE 3
# XAI DICE / IOU
# ============================================================

print("\nCreating Figure 3...")

if not xai.empty:

    plot_df = xai[
        [
            "model",
            "mean_dice",
            "mean_iou",
        ]
    ].copy()

    plot_df = plot_df.melt(
        id_vars="model",
        var_name="Metric",
        value_name="Score",
    )

    plot_df["Metric"] = (
        plot_df["Metric"]
        .replace(
            {
                "mean_dice":
                    "Mean Dice",
                "mean_iou":
                    "Mean IoU",
            }
        )
    )

    plt.figure(
        figsize=(10, 6)
    )

    sns.barplot(
        data=plot_df,
        x="model",
        y="Score",
        hue="Metric",
    )

    plt.xlabel(
        "Model"
    )

    plt.ylabel(
        "Score"
    )

    plt.title(
        "Quantitative XAI Spatial Alignment"
    )

    plt.ylim(
        0,
        1
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR
        / "Figure_3_XAI_Dice_IoU.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# FIGURE 4
# CALIBRATION
# ============================================================

print("\nCreating Figure 4...")

if not calibration.empty:

    plot_df = calibration[
        [
            "model",
            "dataset",
            "ece",
        ]
    ].copy()

    plt.figure(
        figsize=(10, 6)
    )

    sns.barplot(
        data=plot_df,
        x="model",
        y="ece",
        hue="dataset",
    )

    plt.xlabel(
        "Model"
    )

    plt.ylabel(
        "Expected Calibration Error"
    )

    plt.title(
        "Calibration Error: Internal vs External"
    )

    plt.ylim(
        0,
        min(
            1,
            calibration["ece"].max()
            + 0.05,
        )
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR
        / "Figure_4_Calibration_ECE.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# FIGURE 5
# ROBUSTNESS HEATMAP
# ============================================================

print("\nCreating Figure 5...")

if not robustness_corruption.empty:

    pivot = robustness_corruption.pivot(
        index="corruption",
        columns="model",
        values="mean_macro_f1",
    )

    pivot = pivot.reindex(
        columns=[
            x for x in MODELS
            if x in pivot.columns
        ]
    )

    plt.figure(
        figsize=(9, 6)
    )

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=0,
        vmax=1,
    )

    plt.xlabel(
        "Model"
    )

    plt.ylabel(
        "Corruption"
    )

    plt.title(
        "Robustness: Mean Macro-F1 Across Corruptions"
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR
        / "Figure_5_Robustness_Heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# FIGURE 6
# CONFUSION MATRICES
# ============================================================

print("\nCreating Figure 6...")

confusion_files = {
    "ResNet-50":
        REPORT_DIR
        / "ResNet_50_BCN20000_External_confusion.csv",

    "EfficientNet-B0":
        REPORT_DIR
        / "EfficientNet_B0_BCN20000_External_confusion.csv",

    "Swin-Tiny":
        REPORT_DIR
        / "Swin_Tiny_BCN20000_External_confusion.csv",
}

available = []

for model, path in confusion_files.items():

    if path.exists():

        cm = pd.read_csv(
            path,
            index_col=0,
        )

        available.append(
            (
                model,
                cm,
            )
        )

if available:

    fig, axes = plt.subplots(
        1,
        len(available),
        figsize=(
            7 * len(available),
            6,
        ),
    )

    if len(available) == 1:
        axes = [axes]

    for ax, (
        model,
        cm,
    ) in zip(
        axes,
        available,
    ):

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            cbar=False,
        )

        ax.set_title(
            model
        )

        ax.set_xlabel(
            "Predicted"
        )

        ax.set_ylabel(
            "True"
        )

    fig.suptitle(
        "BCN20000 External Confusion Matrices",
        y=1.02,
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR
        / "Figure_6_External_Confusion_Matrices.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# FIGURE 7
# PER-CLASS GENERALIZATION GAP
# ============================================================

print("\nCreating Figure 7...")

if not per_class_generalization.empty:

    pivot = per_class_generalization.pivot(
        index="class",
        columns="model",
        values="f1_gap",
    )

    pivot = pivot.reindex(
        columns=[
            x for x in MODELS
            if x in pivot.columns
        ]
    )

    plt.figure(
        figsize=(10, 6)
    )

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="magma",
        vmin=0,
    )

    plt.xlabel(
        "Model"
    )

    plt.ylabel(
        "Lesion Class"
    )

    plt.title(
        "Per-Class Macro-F1 Generalization Gap"
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR
        / "Figure_7_PerClass_Generalization_Gap.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# FIGURE 8
# EXTERNAL ERROR RATE
# ============================================================

print("\nCreating Figure 8...")

if not failure.empty:

    ext = failure[
        failure["dataset"]
        == "BCN20000 External"
    ].copy()

    if not ext.empty:

        plt.figure(
            figsize=(9, 6)
        )

        sns.barplot(
            data=ext,
            x="model",
            y="error_rate",
        )

        plt.xlabel(
            "Model"
        )

        plt.ylabel(
            "Error Rate"
        )

        plt.title(
            "BCN20000 External Error Rate"
        )

        plt.ylim(
            0,
            1
        )

        plt.tight_layout()

        plt.savefig(
            FIG_DIR
            / "Figure_8_External_Error_Rate.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()


# ============================================================
# CREATE README
# ============================================================

readme = """
THESIS RESULTS TABLES AND FIGURES
=================================

Tables
------

Table 1:
Internal model performance.

Table 2:
Per-class internal precision, recall, and F1.

Table 3:
Paired bootstrap and McNemar statistical comparisons.

Table 4:
Internal vs BCN20000 cross-dataset generalization.

Table 5:
Per-class generalization gaps.

Table 6:
Quantitative XAI results using Dice and IoU.

Table 7:
Calibration results using ECE, Brier score, and NLL.

Table 8:
Robustness results across image corruptions.

Table 9:
External failure/error analysis.

Additional table:
Top external confusion pairs.

Figures
-------

Figure 1:
Internal model performance.

Figure 2:
Internal vs external Macro-F1.

Figure 3:
XAI Dice and IoU.

Figure 4:
Calibration ECE.

Figure 5:
Robustness heatmap.

Figure 6:
BCN20000 confusion matrices.

Figure 7:
Per-class generalization gap.

Figure 8:
External error rate.

Important interpretation note:
XAI Dice/IoU quantify spatial alignment between
the explanation map and available lesion segmentation
masks. They do not establish clinical correctness
of the explanations.
"""

readme_path = (
    THESIS_DIR
    / "README_THESIS_TABLES.txt"
)

readme_path.write_text(
    readme.strip(),
    encoding="utf-8",
)

print(
    f"\n[INFO] {readme_path}"
)


# ============================================================
# LIST OUTPUTS
# ============================================================

print(
    "\n" + "=" * 80
)

print(
    "THESIS TABLES + FIGURES COMPLETE"
)

print(
    "=" * 80
)

print(
    "\nTables:"
)

for path in sorted(
    THESIS_DIR.glob(
        "Table_*.csv"
    )
):

    print(
        path
    )

print(
    "\nFigures:"
)

for path in sorted(
    FIG_DIR.glob(
        "*.png"
    )
):

    print(
        path
    )

print(
    "\nOutput folder:"
)

print(
    THESIS_DIR
)