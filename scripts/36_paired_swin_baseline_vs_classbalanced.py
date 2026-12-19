
from pathlib import Path
import json
import numpy as np
import pandas as pd

# ============================================================
# PAIRED SWIN-TINY BASELINE VS CLASS-BALANCED
# 5,000 LESION-CLUSTER BOOTSTRAP REPLICATES
#
# Model A: Original baseline Swin-Tiny
# Model B: Class-balanced Swin-Tiny
#
# Difference direction:
#     Class-Balanced minus Baseline
#
# Main outcomes:
#     1. Macro-F1
#     2. Balanced Accuracy
#     3. Melanoma Recall
#
# Evaluation units:
#     1. Image-level
#     2. Lesion-level (mean probability aggregation)
#
# External labels are used only for evaluation.
# ============================================================


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

META_PATH = (
    ROOT / "splits" / "bcn_external_eval_7class.csv"
)

BASELINE_PRED_PATH = (
    ROOT
    / "reports"
    / "corrected_bcn_external"
    / "swintiny_bcn_predictions.csv"
)

BALANCED_PRED_PATH = (
    ROOT
    / "reports"
    / "classbalanced_swin_evaluation"
    / "external_bcn"
    / "predictions.csv"
)

OUT_DIR = (
    ROOT
    / "reports"
    / "classbalanced_swin_evaluation"
    / "paired_comparison"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. CONFIG
# ============================================================

CLASSES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

CLASS_TO_INDEX = {
    name: i
    for i, name in enumerate(CLASSES)
}

N_CLASSES = len(CLASSES)

MEL_INDEX = CLASS_TO_INDEX["mel"]

N_BOOTSTRAP = 5000

RANDOM_SEED = 20261107

COMPARISON_NAME = (
    "Class-Balanced Swin-Tiny minus Baseline Swin-Tiny"
)

TARGET_METRICS = [
    "macro_f1",
    "balanced_accuracy",
    "mel_recall",
]

OTHER_METRICS = [
    "accuracy",
]

ALL_METRICS = TARGET_METRICS + OTHER_METRICS

# Three pre-specified outcomes in each evaluation unit.
# Bonferroni-adjusted familywise 95% confidence:
# Per-comparison CI confidence = 98.3333%
BONFERRONI_LOW_Q = 100 * (0.05 / 3 / 2)
BONFERRONI_HIGH_Q = 100 * (1 - 0.05 / 3 / 2)


# ============================================================
# 3. FAST CONFUSION MATRIX
# ============================================================

def make_confusion_matrix(y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=np.int64
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.int64
    )

    if y_true.shape != y_pred.shape:
        raise ValueError(
            "True and predicted arrays have different shapes."
        )

    encoded = (
        y_true * N_CLASSES + y_pred
    )

    return np.bincount(
        encoded,
        minlength=N_CLASSES * N_CLASSES
    ).reshape(
        N_CLASSES,
        N_CLASSES
    )


# ============================================================
# 4. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    cm = make_confusion_matrix(
        y_true,
        y_pred
    )

    total = cm.sum()

    true_positive = np.diag(cm).astype(float)

    true_support = cm.sum(axis=1).astype(float)

    predicted_support = cm.sum(axis=0).astype(float)

    recall = np.divide(
        true_positive,
        true_support,
        out=np.zeros(N_CLASSES),
        where=true_support > 0
    )

    precision = np.divide(
        true_positive,
        predicted_support,
        out=np.zeros(N_CLASSES),
        where=predicted_support > 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(N_CLASSES),
        where=(precision + recall) > 0
    )

    return {
        "accuracy": float(
            true_positive.sum() / total
        ),

        "balanced_accuracy": float(
            recall.mean()
        ),

        "macro_f1": float(
            f1.mean()
        ),

        "mel_recall": float(
            recall[MEL_INDEX]
        ),
    }


# ============================================================
# 5. LOAD METADATA
# ============================================================

def load_metadata():

    if not META_PATH.exists():
        raise FileNotFoundError(META_PATH)

    meta = pd.read_csv(
        META_PATH
    )

    required = {
        "bcn_filename",
        "mapped_label",
        "lesion_id",
    }

    missing = required - set(meta.columns)

    if missing:
        raise ValueError(
            f"Metadata columns missing: {missing}"
        )

    meta = meta[
        [
            "bcn_filename",
            "mapped_label",
            "lesion_id",
        ]
    ].copy()

    meta["bcn_filename"] = (
        meta["bcn_filename"]
        .astype(str)
        .str.strip()
    )

    meta["mapped_label"] = (
        meta["mapped_label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    meta["lesion_id"] = (
        meta["lesion_id"]
        .astype(str)
        .str.strip()
    )

    if meta["bcn_filename"].duplicated().any():
        raise ValueError(
            "Duplicate filenames in metadata."
        )

    if meta["lesion_id"].isin(
        ["", "nan", "none"]
    ).any():
        raise ValueError(
            "Missing lesion IDs."
        )

    unknown = (
        set(meta["mapped_label"].unique())
        - set(CLASSES)
    )

    if unknown:
        raise ValueError(
            f"Unknown labels: {unknown}"
        )

    # Each lesion must have one diagnosis.
    label_counts = (
        meta.groupby("lesion_id")["mapped_label"]
        .nunique()
    )

    if (label_counts != 1).any():
        raise ValueError(
            "Conflicting diagnosis within lesion IDs."
        )

    return (
        meta.sort_values("bcn_filename")
        .reset_index(drop=True)
    )


# ============================================================
# 6. LOAD AND VALIDATE PREDICTIONS
# ============================================================

def load_prediction_file(
    meta,
    prediction_path,
    model_name
):

    if not prediction_path.exists():
        raise FileNotFoundError(
            prediction_path
        )

    pred_df = pd.read_csv(
        prediction_path
    )

    probability_columns = [
        f"prob_{c}"
        for c in CLASSES
    ]

    required = {
        "bcn_filename",
        "true_label",
        "predicted_label",
        *probability_columns
    }

    missing = required - set(pred_df.columns)

    if missing:
        raise ValueError(
            f"{model_name} missing columns: {missing}"
        )

    pred_df["bcn_filename"] = (
        pred_df["bcn_filename"]
        .astype(str)
        .str.strip()
    )

    pred_df["true_label"] = (
        pred_df["true_label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    pred_df["predicted_label"] = (
        pred_df["predicted_label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if pred_df["bcn_filename"].duplicated().any():
        raise ValueError(
            f"Duplicate predictions for {model_name}."
        )

    if set(pred_df["bcn_filename"]) != set(meta["bcn_filename"]):
        raise ValueError(
            f"Image filename mismatch for {model_name}."
        )

    aligned = meta.merge(
        pred_df,
        on="bcn_filename",
        how="left",
        validate="one_to_one"
    )

    if not np.array_equal(
        aligned["mapped_label"].to_numpy(),
        aligned["true_label"].to_numpy()
    ):
        raise ValueError(
            f"True-label mismatch in {model_name}."
        )

    y_pred = (
        aligned["predicted_label"]
        .map(CLASS_TO_INDEX)
    )

    if y_pred.isna().any():
        raise ValueError(
            f"Unknown prediction in {model_name}."
        )

    y_pred = y_pred.to_numpy(
        dtype=np.int64
    )

    probabilities = aligned[
        probability_columns
    ].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"Invalid probabilities in {model_name}."
        )

    if (probabilities < -1e-8).any():
        raise ValueError(
            f"Negative probabilities in {model_name}."
        )

    row_sums = probabilities.sum(
        axis=1
    )

    if (row_sums <= 0).any():
        raise ValueError(
            f"Invalid probability row in {model_name}."
        )

    probabilities = (
        probabilities / row_sums[:, None]
    )

    probability_predictions = (
        probabilities.argmax(axis=1)
    )

    if not np.array_equal(
        probability_predictions,
        y_pred
    ):
        raise ValueError(
            f"Predictions do not match probability argmax "
            f"for {model_name}."
        )

    print(
        f"Validated: {model_name} "
        f"({len(y_pred)} images)"
    )

    return {
        "pred": y_pred,
        "prob": probabilities
    }


# ============================================================
# 7. CREATE LESION GROUPS
# ============================================================

def create_lesion_groups(meta):

    y_image = (
        meta["mapped_label"]
        .map(CLASS_TO_INDEX)
        .to_numpy(dtype=np.int64)
    )

    row_groups = []

    lesion_labels = []

    lesion_ids = []

    for lesion_id, group in meta.groupby(
        "lesion_id",
        sort=True
    ):

        rows = group.index.to_numpy(
            dtype=np.int64
        )

        labels = np.unique(
            y_image[rows]
        )

        if len(labels) != 1:
            raise ValueError(
                f"Inconsistent diagnosis for {lesion_id}"
            )

        row_groups.append(rows)

        lesion_labels.append(
            int(labels[0])
        )

        lesion_ids.append(
            str(lesion_id)
        )

    y_lesion = np.asarray(
        lesion_labels,
        dtype=np.int64
    )

    strata = {
        c: np.flatnonzero(
            y_lesion == c
        )
        for c in range(N_CLASSES)
    }

    if any(
        len(indices) == 0
        for indices in strata.values()
    ):
        raise ValueError(
            "A class has no lesion clusters."
        )

    print("\nDataset:")
    print("Images:", len(y_image))
    print("Lesions:", len(y_lesion))

    print("\nLesions per class:")

    for i, class_name in enumerate(CLASSES):

        print(
            f"{class_name}: {len(strata[i])}"
        )

    return (
        y_image,
        y_lesion,
        row_groups,
        strata
    )


# ============================================================
# 8. BUILD LESION-LEVEL PREDICTIONS
# ============================================================

def aggregate_lesion_probabilities(
    image_probabilities,
    row_groups
):

    lesion_probabilities = np.vstack([

        image_probabilities[rows].mean(axis=0)

        for rows in row_groups

    ])

    lesion_predictions = (
        lesion_probabilities.argmax(axis=1)
    )

    return (
        lesion_predictions,
        lesion_probabilities
    )


# ============================================================
# 9. ORIGINAL POINT ESTIMATES
# ============================================================

def create_point_estimates(
    baseline,
    balanced,
    y_image,
    y_lesion,
    row_groups
):

    baseline_lesion_pred, _ = (
        aggregate_lesion_probabilities(
            baseline["prob"],
            row_groups
        )
    )

    balanced_lesion_pred, _ = (
        aggregate_lesion_probabilities(
            balanced["prob"],
            row_groups
        )
    )

    records = []

    # Image-level
    image_models = {
        "Baseline": baseline["pred"],
        "Class-Balanced": balanced["pred"]
    }

    for model_name, predictions in image_models.items():

        metrics = calculate_metrics(
            y_image,
            predictions
        )

        records.append({
            "model": model_name,
            "evaluation_unit": "image",
            **metrics
        })

    # Lesion-level
    lesion_models = {
        "Baseline": baseline_lesion_pred,
        "Class-Balanced": balanced_lesion_pred
    }

    for model_name, predictions in lesion_models.items():

        metrics = calculate_metrics(
            y_lesion,
            predictions
        )

        records.append({
            "model": model_name,
            "evaluation_unit": "lesion",
            **metrics
        })

    return pd.DataFrame(records)


# ============================================================
# 10. PAIRED BOOTSTRAP
# ============================================================

def run_paired_bootstrap(
    baseline,
    balanced,
    y_image,
    y_lesion,
    row_groups,
    strata
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    # Precompute lesion-level predictions.
    baseline_lesion_pred, _ = (
        aggregate_lesion_probabilities(
            baseline["prob"],
            row_groups
        )
    )

    balanced_lesion_pred, _ = (
        aggregate_lesion_probabilities(
            balanced["prob"],
            row_groups
        )
    )

    storage = {

        (level, metric): np.empty(
            N_BOOTSTRAP,
            dtype=np.float64
        )

        for level in ["image", "lesion"]

        for metric in ALL_METRICS
    }

    print("\nStarting paired bootstrap...")

    print("Replicates:", N_BOOTSTRAP)

    print(
        "Same lesion sample will be used "
        "for baseline and class-balanced models."
    )

    for b in range(N_BOOTSTRAP):

        # Class-stratified lesion sampling.
        sampled_lesions = np.concatenate([

            rng.choice(
                strata[c],
                size=len(strata[c]),
                replace=True
            )

            for c in range(N_CLASSES)

        ])

        # All images from every sampled lesion.
        sampled_images = np.concatenate([

            row_groups[i]

            for i in sampled_lesions

        ])

        # ----------------------------------------------------
        # IMAGE LEVEL
        # ----------------------------------------------------

        baseline_image_metrics = calculate_metrics(
            y_image[sampled_images],
            baseline["pred"][sampled_images]
        )

        balanced_image_metrics = calculate_metrics(
            y_image[sampled_images],
            balanced["pred"][sampled_images]
        )

        # ----------------------------------------------------
        # LESION LEVEL
        # ----------------------------------------------------

        baseline_lesion_metrics = calculate_metrics(
            y_lesion[sampled_lesions],
            baseline_lesion_pred[sampled_lesions]
        )

        balanced_lesion_metrics = calculate_metrics(
            y_lesion[sampled_lesions],
            balanced_lesion_pred[sampled_lesions]
        )

        # ----------------------------------------------------
        # PAIRED DIFFERENCES
        # ----------------------------------------------------

        for metric in ALL_METRICS:

            storage[
                ("image", metric)
            ][b] = (
                balanced_image_metrics[metric]
                - baseline_image_metrics[metric]
            )

            storage[
                ("lesion", metric)
            ][b] = (
                balanced_lesion_metrics[metric]
                - baseline_lesion_metrics[metric]
            )

        if (
            (b + 1) % 250 == 0
            or b + 1 == N_BOOTSTRAP
        ):

            print(
                f"Bootstrap: {b + 1}/{N_BOOTSTRAP}"
            )

    return storage


# ============================================================
# 11. BUILD CONFIDENCE INTERVAL TABLE
# ============================================================

def create_comparison_table(
    point_df,
    storage
):

    lookup = {}

    for _, row in point_df.iterrows():

        lookup[
            (row["evaluation_unit"], row["model"])
        ] = row.to_dict()

    records = []

    for level in ["image", "lesion"]:

        for metric in ALL_METRICS:

            samples = storage[
                (level, metric)
            ]

            baseline_value = lookup[
                (level, "Baseline")
            ][metric]

            balanced_value = lookup[
                (level, "Class-Balanced")
            ][metric]

            difference = (
                balanced_value - baseline_value
            )

            ci95_low, ci95_high = np.percentile(
                samples,
                [2.5, 97.5]
            )

            is_target = (
                metric in TARGET_METRICS
            )

            if is_target:

                adjusted_low, adjusted_high = (
                    np.percentile(
                        samples,
                        [
                            BONFERRONI_LOW_Q,
                            BONFERRONI_HIGH_Q
                        ]
                    )
                )

                adjusted_excludes_zero = bool(
                    adjusted_low > 0
                    or adjusted_high < 0
                )

            else:

                adjusted_low = np.nan
                adjusted_high = np.nan
                adjusted_excludes_zero = None

            records.append({

                "evaluation_unit": level,

                "comparison": COMPARISON_NAME,

                "metric": metric,

                "baseline": float(
                    baseline_value
                ),

                "class_balanced": float(
                    balanced_value
                ),

                "difference": float(
                    difference
                ),

                "ci_95_low": float(
                    ci95_low
                ),

                "ci_95_high": float(
                    ci95_high
                ),

                "ci_95_excludes_zero": bool(
                    ci95_low > 0 or ci95_high < 0
                ),

                "bonferroni_ci_level": (
                    100 * (
                        1 - 0.05 / 3
                    )
                    if is_target else np.nan
                ),

                "bonferroni_ci_low": (
                    float(adjusted_low)
                    if is_target else np.nan
                ),

                "bonferroni_ci_high": (
                    float(adjusted_high)
                    if is_target else np.nan
                ),

                "bonferroni_ci_excludes_zero": (
                    adjusted_excludes_zero
                ),

                "bootstrap_replicates": N_BOOTSTRAP
            })

    return pd.DataFrame(records)


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 78)

    print(
        "BASELINE VS CLASS-BALANCED SWIN-TINY"
    )

    print(
        "PAIRED LESION-CLUSTER BOOTSTRAP"
    )

    print("=" * 78)

    # 1. Metadata
    print("\n[1] Loading metadata...")

    meta = load_metadata()

    # 2. Lesion groups
    print("\n[2] Creating lesion clusters...")

    (
        y_image,
        y_lesion,
        row_groups,
        strata
    ) = create_lesion_groups(meta)

    # 3. Predictions
    print("\n[3] Loading baseline predictions...")

    baseline = load_prediction_file(
        meta,
        BASELINE_PRED_PATH,
        "Baseline Swin-Tiny"
    )

    print("\n[4] Loading class-balanced predictions...")

    balanced = load_prediction_file(
        meta,
        BALANCED_PRED_PATH,
        "Class-Balanced Swin-Tiny"
    )

    # 5. Point estimates
    print("\n[5] Calculating point estimates...")

    point_df = create_point_estimates(
        baseline,
        balanced,
        y_image,
        y_lesion,
        row_groups
    )

    point_path = (
        OUT_DIR / "swin_paired_point_estimates.csv"
    )

    point_df.to_csv(
        point_path,
        index=False
    )

    print("\nPOINT ESTIMATES")

    print(
        point_df.to_string(index=False)
    )

    # 6. Bootstrap
    print("\n[6] Running 5,000 paired bootstrap replicates...")

    storage = run_paired_bootstrap(
        baseline,
        balanced,
        y_image,
        y_lesion,
        row_groups,
        strata
    )

    # 7. Confidence intervals
    print("\n[7] Calculating confidence intervals...")

    result = create_comparison_table(
        point_df,
        storage
    )

    output_path = (
        OUT_DIR / "swin_paired_comparison_5000.csv"
    )

    result.to_csv(
        output_path,
        index=False
    )

    # 8. Protocol
    protocol = {

        "experiment": (
            "Baseline Swin-Tiny versus Class-Balanced Swin-Tiny"
        ),

        "dataset": (
            "BCN20000 mapped seven-class external evaluation subset"
        ),

        "source_partition": (
            "bcn_20k_train; not the official BCN20000 test partition"
        ),

        "images": int(len(y_image)),

        "unique_lesions": int(len(y_lesion)),

        "models": [
            "Baseline Swin-Tiny",
            "Class-Balanced Swin-Tiny"
        ],

        "bootstrap_replicates": N_BOOTSTRAP,

        "seed": RANDOM_SEED,

        "method": (
            "Paired class-stratified lesion-cluster bootstrap"
        ),

        "sampling": (
            "Sample the same number of lesion IDs per observed class "
            "with replacement. All images of a selected lesion are "
            "retained. Identical sampled lesion IDs are used for both "
            "models within every bootstrap replicate."
        ),

        "difference_direction": (
            "Class-Balanced minus Baseline"
        ),

        "target_metrics": TARGET_METRICS,

        "multiple_comparison_correction": (
            "Bonferroni correction for three target metrics, "
            "separately within image-level and lesion-level analyses. "
            "Adjusted two-sided percentile CI is 98.3333%."
        ),

        "other_metrics": (
            "Accuracy is exploratory with pointwise 95% CI."
        ),

        "external_labels_used_for_training_or_tuning": False,

        "limitations": [
            "Class-stratified bootstrap conditions on observed "
            "lesion counts per class.",

            "Patient-level clustering was not performed.",

            "This is a labeled subset derived from bcn_20k_train, "
            "not the official BCN20000 test partition.",

            "Image and lesion-level estimates represent different "
            "evaluation units.",

            "The analysis compares the two evaluated checkpoints; "
            "it does not isolate class weighting from every other "
            "training implementation detail."
        ]
    }

    protocol_path = (
        OUT_DIR / "swin_paired_comparison_protocol.json"
    )

    protocol_path.write_text(
        json.dumps(
            protocol,
            indent=2
        ),
        encoding="utf-8"
    )

    # 9. Display primary results
    print("\n" + "=" * 78)

    print("PRIMARY RESULTS: MACRO-F1, BALANCED ACCURACY, MELANOMA RECALL")

    print("=" * 78)

    primary = result[
        result["metric"].isin(TARGET_METRICS)
    ]

    print(
        primary[
            [
                "evaluation_unit",
                "metric",
                "baseline",
                "class_balanced",
                "difference",
                "ci_95_low",
                "ci_95_high",
                "bonferroni_ci_low",
                "bonferroni_ci_high",
                "bonferroni_ci_excludes_zero"
            ]
        ].to_string(index=False)
    )

    # 10. Save final
    print("\n" + "=" * 78)

    print("ANALYSIS COMPLETE")

    print("=" * 78)

    print("\nComparison CSV:")
    print(output_path)

    print("\nPoint estimates:")
    print(point_path)

    print("\nProtocol:")
    print(protocol_path)


if __name__ == "__main__":
    main()
