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
FIG_DIR = REPORT_DIR / "calibration"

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

CLASS_TO_IDX = {
    cls: i
    for i, cls in enumerate(CLASSES)
}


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
# HELPERS
# ============================================================

def find_column(df, candidates):

    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        f"None of {candidates} found.\n"
        f"Available columns:\n{df.columns.tolist()}"
    )


def load_prediction_file(
    path,
    model,
    dataset_name,
):

    if not path.exists():
        raise FileNotFoundError(
            f"Missing file:\n{path}"
        )

    df = pd.read_csv(path)

    true_col = find_column(
        df,
        [
            "true_label",
            "true_class",
            "label",
            "target",
            "actual",
        ],
    )

    pred_col = find_column(
        df,
        [
            "predicted_label",
            "predicted_class",
            "pred_label",
            "prediction",
        ],
    )

    prob_cols = [
        f"prob_{cls}"
        for cls in CLASSES
    ]

    missing = [
        col
        for col in prob_cols
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing probability columns: {missing}"
        )

    result = pd.DataFrame()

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

    for col in prob_cols:
        result[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    result["model"] = model
    result["dataset"] = dataset_name

    result = result[
        result["true_label"].isin(CLASSES)
        & result["pred_label"].isin(CLASSES)
    ].copy()

    # Remove rows with invalid probabilities
    result = result.dropna(
        subset=prob_cols
    ).copy()

    return result


# ============================================================
# PROBABILITY MATRIX
# ============================================================

def get_probability_matrix(df):

    return df[
        [
            f"prob_{cls}"
            for cls in CLASSES
        ]
    ].to_numpy(
        dtype=float
    )


# ============================================================
# MULTICLASS ECE
# ============================================================

def expected_calibration_error(
    probabilities,
    true_indices,
    n_bins=10,
):

    pred_indices = np.argmax(
        probabilities,
        axis=1,
    )

    confidences = np.max(
        probabilities,
        axis=1,
    )

    correctness = (
        pred_indices == true_indices
    ).astype(float)

    bin_edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    rows = []

    ece = 0.0
    total = len(
        probabilities
    )

    for i in range(n_bins):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == n_bins - 1:

            mask = (
                (confidences >= lower)
                & (confidences <= upper)
            )

        else:

            mask = (
                (confidences >= lower)
                & (confidences < upper)
            )

        count = int(
            mask.sum()
        )

        if count == 0:

            rows.append(
                {
                    "bin": i + 1,
                    "lower": lower,
                    "upper": upper,
                    "count": 0,
                    "mean_confidence": np.nan,
                    "accuracy": np.nan,
                    "gap": np.nan,
                }
            )

            continue

        mean_conf = float(
            confidences[mask].mean()
        )

        accuracy = float(
            correctness[mask].mean()
        )

        gap = abs(
            accuracy - mean_conf
        )

        ece += (
            count / total
        ) * gap

        rows.append(
            {
                "bin": i + 1,
                "lower": lower,
                "upper": upper,
                "count": count,
                "mean_confidence": mean_conf,
                "accuracy": accuracy,
                "gap": gap,
            }
        )

    calibration_df = pd.DataFrame(
        rows
    )

    return ece, calibration_df


# ============================================================
# BRIER SCORE
# ============================================================

def multiclass_brier_score(
    probabilities,
    true_indices,
):

    one_hot = np.zeros_like(
        probabilities
    )

    one_hot[
        np.arange(
            len(true_indices)
        ),
        true_indices,
    ] = 1.0

    score = np.mean(
        np.sum(
            (
                probabilities
                - one_hot
            ) ** 2,
            axis=1,
        )
    )

    return float(score)


# ============================================================
# NLL
# ============================================================

def multiclass_nll(
    probabilities,
    true_indices,
):

    eps = 1e-12

    p_true = probabilities[
        np.arange(
            len(true_indices)
        ),
        true_indices,
    ]

    p_true = np.clip(
        p_true,
        eps,
        1.0,
    )

    return float(
        -np.mean(
            np.log(p_true)
        )
    )


# ============================================================
# OVERALL CALIBRATION
# ============================================================

def analyze_calibration(
    df,
    model,
    dataset_name,
):

    probabilities = (
        get_probability_matrix(df)
    )

    # normalize in case of tiny floating point deviations
    row_sums = probabilities.sum(
        axis=1,
        keepdims=True,
    )

    probabilities = (
        probabilities
        / np.clip(
            row_sums,
            1e-12,
            None,
        )
    )

    true_indices = np.array(
        [
            CLASS_TO_IDX[x]
            for x in df["true_label"]
        ]
    )

    pred_indices = np.argmax(
        probabilities,
        axis=1,
    )

    confidences = np.max(
        probabilities,
        axis=1,
    )

    correct = (
        pred_indices
        == true_indices
    )

    accuracy = float(
        correct.mean()
    )

    mean_confidence = float(
        confidences.mean()
    )

    ece, calibration_df = (
        expected_calibration_error(
            probabilities,
            true_indices,
            n_bins=10,
        )
    )

    brier = multiclass_brier_score(
        probabilities,
        true_indices,
    )

    nll = multiclass_nll(
        probabilities,
        true_indices,
    )

    summary = {
        "model": model,
        "dataset": dataset_name,
        "images": len(df),
        "accuracy": accuracy,
        "mean_confidence": mean_confidence,
        "confidence_minus_accuracy":
            mean_confidence - accuracy,
        "ece": ece,
        "brier_score": brier,
        "nll": nll,
    }

    calibration_df[
        "model"
    ] = model

    calibration_df[
        "dataset"
    ] = dataset_name

    return (
        summary,
        calibration_df,
    )


# ============================================================
# RELIABILITY DIAGRAM
# ============================================================

def plot_reliability(
    calibration_df,
    model,
    dataset_name,
):

    plot_df = calibration_df[
        calibration_df["count"] > 0
    ].copy()

    plt.figure(
        figsize=(7, 7)
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration",
    )

    plt.plot(
        plot_df["mean_confidence"],
        plot_df["accuracy"],
        marker="o",
        linewidth=2,
        label=model,
    )

    plt.xlabel(
        "Mean predicted confidence"
    )

    plt.ylabel(
        "Observed accuracy"
    )

    plt.title(
        f"Reliability Diagram\n"
        f"{model} - {dataset_name}"
    )

    plt.xlim(
        0,
        1
    )

    plt.ylim(
        0,
        1
    )

    plt.legend()

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    safe_model = (
        model
        .replace("-", "_")
        .replace(" ", "_")
    )

    safe_dataset = (
        dataset_name
        .replace("-", "_")
        .replace(" ", "_")
    )

    plt.savefig(
        FIG_DIR /
        f"{safe_model}_{safe_dataset}_reliability.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# CONFIDENCE DISTRIBUTION
# ============================================================

def plot_confidence_distribution(
    df,
    model,
    dataset_name,
):

    probabilities = (
        get_probability_matrix(df)
    )

    confidence = (
        probabilities.max(
            axis=1
        )
    )

    pred_indices = np.argmax(
        probabilities,
        axis=1,
    )

    true_indices = np.array(
        [
            CLASS_TO_IDX[x]
            for x in df["true_label"]
        ]
    )

    correct = (
        pred_indices
        == true_indices
    )

    temp = pd.DataFrame(
        {
            "confidence": confidence,
            "correct": np.where(
                correct,
                "Correct",
                "Wrong",
            ),
        }
    )

    plt.figure(
        figsize=(9, 6)
    )

    sns.histplot(
        data=temp,
        x="confidence",
        hue="correct",
        bins=20,
        kde=True,
        stat="density",
        common_norm=False,
    )

    plt.xlabel(
        "Prediction confidence"
    )

    plt.ylabel(
        "Density"
    )

    plt.title(
        f"Confidence Distribution\n"
        f"{model} - {dataset_name}"
    )

    plt.xlim(
        0,
        1
    )

    plt.tight_layout()

    safe_model = (
        model
        .replace("-", "_")
        .replace(" ", "_")
    )

    safe_dataset = (
        dataset_name
        .replace("-", "_")
        .replace(" ", "_")
    )

    plt.savefig(
        FIG_DIR /
        f"{safe_model}_{safe_dataset}_confidence_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# PER-CLASS CALIBRATION
# ============================================================

def per_class_calibration(
    df,
):

    probabilities = (
        get_probability_matrix(df)
    )

    true_indices = np.array(
        [
            CLASS_TO_IDX[x]
            for x in df["true_label"]
        ]
    )

    rows = []

    for idx, cls in enumerate(CLASSES):

        class_prob = (
            probabilities[:, idx]
        )

        true_binary = (
            true_indices == idx
        ).astype(int)

        mean_prob = float(
            class_prob.mean()
        )

        accuracy = float(
            true_binary.mean()
        )

        brier = float(
            np.mean(
                (
                    class_prob
                    - true_binary
                ) ** 2
            )
        )

        rows.append(
            {
                "class": cls,
                "mean_probability":
                    mean_prob,
                "empirical_frequency":
                    accuracy,
                "probability_minus_frequency":
                    mean_prob - accuracy,
                "brier_score":
                    brier,
            }
        )

    return pd.DataFrame(
        rows
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 80
    )

    print(
        "CALIBRATION ANALYSIS"
    )

    print(
        "=" * 80
    )

    all_data = []

    # --------------------------------------------------------
    # INTERNAL
    # --------------------------------------------------------

    for model, path in (
        INTERNAL_FILES.items()
    ):

        print(
            f"\nLoading: {model} - Internal"
        )

        df = load_prediction_file(
            path,
            model,
            "HAM10000 Internal Test",
        )

        all_data.append(df)

    # --------------------------------------------------------
    # EXTERNAL
    # --------------------------------------------------------

    for model, path in (
        EXTERNAL_FILES.items()
    ):

        print(
            f"\nLoading: {model} - External"
        )

        df = load_prediction_file(
            path,
            model,
            "BCN20000 External",
        )

        all_data.append(df)

    # --------------------------------------------------------
    # ANALYSIS
    # --------------------------------------------------------

    summary_rows = []
    calibration_rows = []
    class_rows = []

    for df in all_data:

        model = df[
            "model"
        ].iloc[0]

        dataset_name = df[
            "dataset"
        ].iloc[0]

        (
            summary,
            calibration_df,
        ) = analyze_calibration(
            df,
            model,
            dataset_name,
        )

        summary_rows.append(
            summary
        )

        calibration_rows.append(
            calibration_df
        )

        class_df = (
            per_class_calibration(
                df
            )
        )

        class_df[
            "model"
        ] = model

        class_df[
            "dataset"
        ] = dataset_name

        class_rows.append(
            class_df
        )

        # ----------------------------------------------------
        # plots
        # ----------------------------------------------------

        plot_reliability(
            calibration_df,
            model,
            dataset_name,
        )

        plot_confidence_distribution(
            df,
            model,
            dataset_name,
        )

        print(
            "\n"
            + model
            + " - "
            + dataset_name
        )

        print(
            f"Accuracy: "
            f"{summary['accuracy']:.4f}"
        )

        print(
            f"Mean confidence: "
            f"{summary['mean_confidence']:.4f}"
        )

        print(
            f"ECE: "
            f"{summary['ece']:.4f}"
        )

        print(
            f"Brier: "
            f"{summary['brier_score']:.4f}"
        )

        print(
            f"NLL: "
            f"{summary['nll']:.4f}"
        )

    # --------------------------------------------------------
    # COMBINE
    # --------------------------------------------------------

    summary_df = pd.DataFrame(
        summary_rows
    )

    calibration_df = pd.concat(
        calibration_rows,
        ignore_index=True,
    )

    class_df = pd.concat(
        class_rows,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    summary_path = (
        REPORT_DIR /
        "final_calibration_summary.csv"
    )

    bins_path = (
        REPORT_DIR /
        "calibration_bins.csv"
    )

    class_path = (
        REPORT_DIR /
        "calibration_per_class.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    calibration_df.to_csv(
        bins_path,
        index=False,
    )

    class_df.to_csv(
        class_path,
        index=False,
    )

    # --------------------------------------------------------
    # SUMMARY FIGURE - ECE
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    sns.barplot(
        data=summary_df,
        x="model",
        y="ece",
        hue="dataset",
    )

    plt.ylabel(
        "Expected Calibration Error (ECE)"
    )

    plt.xlabel(
        "Model"
    )

    plt.title(
        "Calibration Error: Internal vs External"
    )

    plt.ylim(
        0,
        min(
            1,
            summary_df["ece"].max() + 0.1,
        )
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR /
        "ece_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # SUMMARY FIGURE - BRIER
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    sns.barplot(
        data=summary_df,
        x="model",
        y="brier_score",
        hue="dataset",
    )

    plt.ylabel(
        "Multiclass Brier Score"
    )

    plt.xlabel(
        "Model"
    )

    plt.title(
        "Brier Score: Internal vs External"
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR /
        "brier_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # SUMMARY FIGURE - NLL
    # --------------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    sns.barplot(
        data=summary_df,
        x="model",
        y="nll",
        hue="dataset",
    )

    plt.ylabel(
        "Negative Log-Likelihood"
    )

    plt.xlabel(
        "Model"
    )

    plt.title(
        "NLL: Internal vs External"
    )

    plt.tight_layout()

    plt.savefig(
        FIG_DIR /
        "nll_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # PRINT FINAL
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 80
    )

    print(
        "FINAL CALIBRATION SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        summary_df.to_string(
            index=False
        )
    )

    print(
        "\nSaved:"
    )

    print(
        summary_path
    )

    print(
        bins_path
    )

    print(
        class_path
    )

    print(
        "\nFigures:"
    )

    for path in sorted(
        FIG_DIR.glob("*.png")
    ):
        print(path)

    print(
        "\nCALIBRATION ANALYSIS COMPLETE"
    )


if __name__ == "__main__":
    main()