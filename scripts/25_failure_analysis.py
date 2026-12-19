from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "failure_analysis"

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


INTERNAL_FILES = {
    "ResNet-50":
        REPORT_DIR / "resnet50_test_predictions.csv",

    "EfficientNet-B0":
        REPORT_DIR / "efficientnet_b0_test_predictions.csv",

    "Swin-Tiny":
        REPORT_DIR / "swin_t_test_predictions.csv",
}


EXTERNAL_FILES = {
    "ResNet-50":
        REPORT_DIR / "resnet50_bcn_predictions.csv",

    "EfficientNet-B0":
        REPORT_DIR / "efficientnet_b0_bcn_predictions.csv",

    "Swin-Tiny":
        REPORT_DIR / "swintiny_bcn_predictions.csv",
}


# ============================================================
# FIND COLUMN
# ============================================================

def find_column(
    df,
    candidates,
    required=True,
):

    for col in candidates:
        if col in df.columns:
            return col

    if required:
        raise ValueError(
            "\nCould not find any of:\n"
            + str(candidates)
            + "\nAvailable columns:\n"
            + str(df.columns.tolist())
        )

    return None


# ============================================================
# LOAD PREDICTIONS
# ============================================================

def load_predictions(
    path,
    model,
    dataset_name,
):

    if not path.exists():
        raise FileNotFoundError(
            f"Missing prediction file:\n{path}"
        )

    df = pd.read_csv(path)

    print(
        f"\n{model} - {dataset_name}"
    )

    print(
        "Columns:",
        df.columns.tolist()
    )

    # --------------------------------------------------------
    # TRUE LABEL
    # --------------------------------------------------------

    true_col = find_column(
        df,
        [
            "true_label",
            "true_class",
            "y_true",
            "label",
            "target",
            "actual",
            "dx",
            "class",
        ],
    )

    # --------------------------------------------------------
    # PREDICTED LABEL
    # --------------------------------------------------------

    pred_col = find_column(
        df,
        [
            "pred_label",
            "predicted_label",
            "predicted_class",
            "prediction",
            "y_pred",
            "predicted",
            "pred_class",
        ],
    )

    # --------------------------------------------------------
    # IMAGE ID
    # --------------------------------------------------------

    image_col = find_column(
        df,
        [
            "image_id",
            "image",
            "filename",
            "bcn_filename",
            "id",
        ],
        required=False,
    )

    # --------------------------------------------------------
    # CONFIDENCE COLUMN
    # --------------------------------------------------------

    confidence_col = find_column(
        df,
        [
            "confidence",
            "pred_confidence",
            "max_probability",
            "probability",
            "max_prob",
        ],
        required=False,
    )

    result = pd.DataFrame()

    # --------------------------------------------------------
    # IMAGE ID
    # --------------------------------------------------------

    if image_col is not None:

        result["image_id"] = (
            df[image_col]
            .astype(str)
        )

    else:

        result["image_id"] = (
            np.arange(len(df))
            .astype(str)
        )

    # --------------------------------------------------------
    # LABELS
    # --------------------------------------------------------

    result["true_label"] = (
        df[true_col]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    result["pred_label"] = (
        df[pred_col]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    # --------------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------------

    if confidence_col is not None:

        result["confidence"] = pd.to_numeric(
            df[confidence_col],
            errors="coerce",
        )

    else:

        # Look for probability columns:
        # prob_akiec, prob_bcc, ...
        prob_cols = [
            f"prob_{cls}"
            for cls in CLASSES
            if f"prob_{cls}" in df.columns
        ]

        if len(prob_cols) > 0:

            result["confidence"] = (
                df[prob_cols]
                .apply(
                    pd.to_numeric,
                    errors="coerce",
                )
                .max(axis=1)
            )

        else:

            result["confidence"] = np.nan

    # --------------------------------------------------------
    # CORRECTNESS
    # --------------------------------------------------------

    result["correct"] = (
        result["true_label"]
        == result["pred_label"]
    )

    result["model"] = model

    result["dataset"] = dataset_name

    # --------------------------------------------------------
    # KEEP VALID 7-CLASS RECORDS
    # --------------------------------------------------------

    result = result[
        result["true_label"].isin(CLASSES)
        & result["pred_label"].isin(CLASSES)
    ].copy()

    return result


# ============================================================
# CONFUSION MATRIX
# ============================================================

def analyze_confusion(df):

    cm = confusion_matrix(
        df["true_label"],
        df["pred_label"],
        labels=CLASSES,
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASSES,
        columns=CLASSES,
    )

    normalized = cm.astype(float)

    row_sums = normalized.sum(
        axis=1,
        keepdims=True,
    )

    normalized = np.divide(
        normalized,
        row_sums,
        out=np.zeros_like(normalized),
        where=row_sums != 0,
    )

    normalized_df = pd.DataFrame(
        normalized,
        index=CLASSES,
        columns=CLASSES,
    )

    return cm_df, normalized_df


# ============================================================
# TOP CONFUSION PAIRS
# ============================================================

def top_confusion_pairs(df):

    errors = df[
        ~df["correct"]
    ].copy()

    if len(errors) == 0:

        return pd.DataFrame(
            columns=[
                "true_label",
                "pred_label",
                "errors",
                "percentage_of_errors",
            ]
        )

    pairs = (
        errors
        .groupby(
            [
                "true_label",
                "pred_label",
            ]
        )
        .size()
        .reset_index(
            name="errors"
        )
        .sort_values(
            "errors",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    total_errors = len(errors)

    pairs["percentage_of_errors"] = (
        100
        * pairs["errors"]
        / total_errors
    )

    return pairs


# ============================================================
# PER CLASS
# ============================================================

def per_class_analysis(df):

    rows = []

    for cls in CLASSES:

        cls_df = df[
            df["true_label"] == cls
        ]

        support = len(cls_df)

        if support == 0:
            continue

        correct = int(
            cls_df["correct"].sum()
        )

        errors = support - correct

        recall = (
            correct / support
            if support > 0
            else 0
        )

        predicted_as = (
            cls_df["pred_label"]
            .value_counts()
            .to_dict()
        )

        most_common_wrong = None
        most_common_wrong_count = 0

        for pred_class, count in predicted_as.items():

            if pred_class == cls:
                continue

            if count > most_common_wrong_count:

                most_common_wrong = pred_class
                most_common_wrong_count = count

        rows.append(
            {
                "class": cls,
                "support": support,
                "correct": correct,
                "errors": errors,
                "recall": recall,
                "error_rate": (
                    errors / support
                ),
                "most_common_wrong_class":
                    most_common_wrong,
                "most_common_wrong_count":
                    most_common_wrong_count,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# HIGH CONFIDENCE ERRORS
# ============================================================

def high_confidence_errors(
    df,
    threshold=0.90,
):

    errors = df[
        (~df["correct"])
        & df["confidence"].notna()
        & (
            df["confidence"] >= threshold
        )
    ].copy()

    if len(errors) == 0:
        return errors

    return errors.sort_values(
        "confidence",
        ascending=False,
    )


# ============================================================
# ANALYZE ONE MODEL + DATASET
# ============================================================

def analyze_model_dataset(
    df,
    model,
    dataset_name,
):

    print(
        "\n" + "=" * 80
    )

    print(
        f"{model} - {dataset_name}"
    )

    print(
        "=" * 80
    )

    total = len(df)

    errors = int(
        (~df["correct"]).sum()
    )

    accuracy = (
        df["correct"].mean()
    )

    print(
        f"Images: {total}"
    )

    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print(
        f"Errors: {errors}"
    )

    print(
        f"Error rate: "
        f"{errors / total:.4f}"
    )

    # --------------------------------------------------------
    # CONFUSION
    # --------------------------------------------------------

    cm_df, normalized_df = (
        analyze_confusion(df)
    )

    safe_name = (
        model
        .replace("-", "_")
        .replace(" ", "_")
    )

    dataset_safe = (
        dataset_name
        .replace("-", "_")
        .replace(" ", "_")
    )

    cm_df.to_csv(
        REPORT_DIR /
        f"{safe_name}_{dataset_safe}_confusion.csv"
    )

    normalized_df.to_csv(
        REPORT_DIR /
        f"{safe_name}_{dataset_safe}_normalized_confusion.csv"
    )

    # --------------------------------------------------------
    # CONFUSION FIGURE
    # --------------------------------------------------------

    plt.figure(
        figsize=(8, 7)
    )

    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
    )

    plt.xlabel(
        "Predicted label"
    )

    plt.ylabel(
        "True label"
    )

    plt.title(
        f"{model} - {dataset_name}\n"
        "Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR /
        f"{safe_name}_{dataset_safe}_confusion.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # NORMALIZED CONFUSION
    # --------------------------------------------------------

    plt.figure(
        figsize=(8, 7)
    )

    sns.heatmap(
        normalized_df,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=CLASSES,
        yticklabels=CLASSES,
    )

    plt.xlabel(
        "Predicted label"
    )

    plt.ylabel(
        "True label"
    )

    plt.title(
        f"{model} - {dataset_name}\n"
        "Normalized Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR /
        f"{safe_name}_{dataset_safe}_normalized_confusion.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # PER CLASS
    # --------------------------------------------------------

    class_df = per_class_analysis(
        df
    )

    class_df["model"] = model
    class_df["dataset"] = dataset_name

    # --------------------------------------------------------
    # TOP CONFUSIONS
    # --------------------------------------------------------

    pairs_df = top_confusion_pairs(
        df
    )

    pairs_df["model"] = model
    pairs_df["dataset"] = dataset_name

    # --------------------------------------------------------
    # HIGH CONFIDENCE ERRORS
    # --------------------------------------------------------

    high_conf_df = (
        high_confidence_errors(
            df
        )
    )

    high_conf_df["model"] = model
    high_conf_df["dataset"] = dataset_name

    return (
        class_df,
        pairs_df,
        high_conf_df,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 80
    )

    print(
        "FAILURE ANALYSIS"
    )

    print(
        "=" * 80
    )

    all_predictions = []

    # ========================================================
    # INTERNAL
    # ========================================================

    print(
        "\nLoading internal predictions..."
    )

    for model, path in (
        INTERNAL_FILES.items()
    ):

        print(
            f"  {model}: {path.name}"
        )

        df = load_predictions(
            path,
            model,
            "HAM10000 Internal Test",
        )

        print(
            f"  Loaded {len(df)} rows"
        )

        all_predictions.append(
            df
        )

    # ========================================================
    # EXTERNAL
    # ========================================================

    print(
        "\nLoading external predictions..."
    )

    for model, path in (
        EXTERNAL_FILES.items()
    ):

        print(
            f"  {model}: {path.name}"
        )

        df = load_predictions(
            path,
            model,
            "BCN20000 External",
        )

        print(
            f"  Loaded {len(df)} rows"
        )

        all_predictions.append(
            df
        )

    # ========================================================
    # COMBINE
    # ========================================================

    all_predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    all_predictions_df.to_csv(
        REPORT_DIR /
        "failure_analysis_all_predictions.csv",
        index=False,
    )

    # ========================================================
    # ANALYZE
    # ========================================================

    all_class = []
    all_pairs = []
    all_high_conf = []

    for (
        model,
        dataset_name
    ), group in (
        all_predictions_df
        .groupby(
            [
                "model",
                "dataset",
            ]
        )
    ):

        class_df, pairs_df, high_conf_df = (
            analyze_model_dataset(
                group.copy(),
                model,
                dataset_name,
            )
        )

        all_class.append(
            class_df
        )

        all_pairs.append(
            pairs_df
        )

        all_high_conf.append(
            high_conf_df
        )

    # ========================================================
    # COMBINE RESULTS
    # ========================================================

    class_results = pd.concat(
        all_class,
        ignore_index=True,
    )

    pair_results = pd.concat(
        all_pairs,
        ignore_index=True,
    )

    non_empty_high_conf = [
        x for x in all_high_conf
        if len(x) > 0
    ]

    if len(non_empty_high_conf) > 0:

        high_conf_results = pd.concat(
            non_empty_high_conf,
            ignore_index=True,
        )

    else:

        high_conf_results = pd.DataFrame()

    # ========================================================
    # SAVE
    # ========================================================

    summary = (
        all_predictions_df
        .groupby(
            [
                "model",
                "dataset",
            ]
        )
        .agg(
            images=(
                "image_id",
                "count",
            ),
            accuracy=(
                "correct",
                "mean",
            ),
            errors=(
                "correct",
                lambda x:
                    int((~x).sum()),
            ),
            mean_confidence=(
                "confidence",
                "mean",
            ),
        )
        .reset_index()
    )

    summary["error_rate"] = (
        summary["errors"]
        / summary["images"]
    )

    summary_path = (
        REPORT_DIR /
        "final_failure_summary.csv"
    )

    class_path = (
        REPORT_DIR /
        "final_failure_per_class.csv"
    )

    pair_path = (
        REPORT_DIR /
        "final_failure_confusion_pairs.csv"
    )

    high_conf_path = (
        REPORT_DIR /
        "final_high_confidence_errors.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    class_results.to_csv(
        class_path,
        index=False,
    )

    pair_results.to_csv(
        pair_path,
        index=False,
    )

    high_conf_results.to_csv(
        high_conf_path,
        index=False,
    )

    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print(
        "\n" + "=" * 80
    )

    print(
        "FAILURE SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "TOP CONFUSION PAIRS"
    )

    print(
        "=" * 80
    )

    if len(pair_results) > 0:

        for (
            model,
            dataset,
        ), group in pair_results.groupby(
            [
                "model",
                "dataset",
            ]
        ):

            print(
                f"\n{model} - {dataset}"
            )

            print(
                group.head(10).to_string(
                    index=False
                )
            )

    # ========================================================
    # HIGH CONFIDENCE ERRORS
    # ========================================================

    print(
        "\n" + "=" * 80
    )

    print(
        "HIGH-CONFIDENCE ERRORS"
    )

    print(
        "=" * 80
    )

    print(
        f"Total errors with "
        f"confidence >= 0.90: "
        f"{len(high_conf_results)}"
    )

    if len(high_conf_results) > 0:

        print(
            high_conf_results
            .head(30)
            .to_string(
                index=False
            )
        )

    # ========================================================
    # MODEL FAILURE RATE
    # ========================================================

    plt.figure(
        figsize=(10, 6)
    )

    sns.barplot(
        data=summary,
        x="model",
        y="error_rate",
        hue="dataset",
    )

    plt.ylabel(
        "Error rate"
    )

    plt.xlabel(
        "Model"
    )

    plt.title(
        "Internal vs External Failure Rate"
    )

    plt.ylim(
        0,
        1
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR /
        "model_failure_rate_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # PER CLASS FAILURE RATE
    # ========================================================

    plt.figure(
        figsize=(12, 7)
    )

    sns.barplot(
        data=class_results,
        x="class",
        y="error_rate",
        hue="model",
    )

    plt.ylabel(
        "Error rate"
    )

    plt.xlabel(
        "True class"
    )

    plt.title(
        "Per-Class Error Rates"
    )

    plt.ylim(
        0,
        1
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR /
        "per_class_error_rates.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # ========================================================
    # TOP 10 CONFUSIONS
    # ========================================================

    top10 = (
        pair_results
        .sort_values(
            [
                "dataset",
                "errors",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .groupby(
            [
                "model",
                "dataset",
            ]
        )
        .head(10)
    )

    top10.to_csv(
        REPORT_DIR /
        "top10_confusion_pairs.csv",
        index=False,
    )

    # ========================================================
    # DONE
    # ========================================================

    print(
        "\n" + "=" * 80
    )

    print(
        "FAILURE ANALYSIS COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        "\nSaved:"
    )

    print(summary_path)
    print(class_path)
    print(pair_path)
    print(high_conf_path)

    print(
        "\nFigures:"
    )

    for path in sorted(
        FIG_DIR.glob("*.png")
    ):
        print(path)


if __name__ == "__main__":
    main()