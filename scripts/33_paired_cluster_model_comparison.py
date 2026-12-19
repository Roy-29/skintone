
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ============================================================
# PAIRED LESION-CLUSTER BOOTSTRAP
# 5,000 REPLICATES
#
# Primary endpoint:
#   Lesion-level Macro-F1
#
# Primary comparisons:
#   Swin-Tiny vs ResNet-50
#   Swin-Tiny vs EfficientNet-B0
#
# Bonferroni-adjusted 97.5% CI for the two primary comparisons.
# Secondary metrics: pointwise paired 95% CI.
# Macro-AUROC: point estimate only.
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

META_PATH = ROOT / "splits" / "bcn_external_eval_7class.csv"

PRED_DIR = ROOT / "reports" / "corrected_bcn_external"

OUT_DIR = PRED_DIR / "lesion_cluster_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUT_DIR / "paired_cluster_model_comparison_5000.csv"
POINT_CSV = OUT_DIR / "paired_cluster_point_estimates_5000.csv"
PROTOCOL_JSON = OUT_DIR / "paired_bootstrap_protocol_5000.json"

CLASSES = [
    "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
]

CLASS_TO_INDEX = {
    name: i for i, name in enumerate(CLASSES)
}

N_CLASSES = len(CLASSES)

MODELS = {
    "ResNet-50": "resnet50_bcn_predictions.csv",
    "EfficientNet-B0": "efficientnetb0_bcn_predictions.csv",
    "Swin-Tiny": "swintiny_bcn_predictions.csv",
}

COMPARISONS = [
    ("Swin-Tiny", "ResNet-50"),
    ("Swin-Tiny", "EfficientNet-B0"),
]

# Main experiment configuration
N_BOOTSTRAP = 5000
RANDOM_SEED = 20261106

BOOTSTRAP_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
]

PRIMARY_LEVEL = "lesion"
PRIMARY_METRIC = "macro_f1"

# Bonferroni correction:
# Family-wise alpha = 0.05
# Number of primary comparisons = 2
# Per-comparison alpha = 0.025
# Two-sided CI quantiles = 1.25% and 98.75%

BONFERRONI_LOW_Q = 1.25
BONFERRONI_HIGH_Q = 98.75


# ============================================================
# FAST CONFUSION MATRIX
# ============================================================

def confusion_matrix_fast(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    if y_true.shape != y_pred.shape:
        raise ValueError(
            "y_true and y_pred have different shapes."
        )

    if (
        (y_true < 0).any()
        or (y_true >= N_CLASSES).any()
        or (y_pred < 0).any()
        or (y_pred >= N_CLASSES).any()
    ):
        raise ValueError(
            "Class index outside the expected 0-6 range."
        )

    encoded = y_true * N_CLASSES + y_pred

    return np.bincount(
        encoded,
        minlength=N_CLASSES * N_CLASSES,
    ).reshape(N_CLASSES, N_CLASSES)


# ============================================================
# METRICS FROM CONFUSION MATRIX
# ============================================================

def metrics_from_predictions(y_true, y_pred):

    cm = confusion_matrix_fast(
        y_true,
        y_pred
    )

    total = cm.sum()

    if total == 0:
        raise ValueError("Empty bootstrap sample.")

    true_positive = np.diag(cm).astype(float)

    true_support = cm.sum(axis=1).astype(float)

    predicted_support = cm.sum(axis=0).astype(float)

    recall = np.divide(
        true_positive,
        true_support,
        out=np.zeros(N_CLASSES),
        where=true_support > 0,
    )

    precision = np.divide(
        true_positive,
        predicted_support,
        out=np.zeros(N_CLASSES),
        where=predicted_support > 0,
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(N_CLASSES),
        where=(precision + recall) > 0,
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

        "macro_precision": float(
            precision.mean()
        ),

        "macro_recall": float(
            recall.mean()
        ),
    }


# ============================================================
# LOAD AND VALIDATE METADATA
# ============================================================

def load_metadata():

    if not META_PATH.exists():
        raise FileNotFoundError(META_PATH)

    meta = pd.read_csv(META_PATH)

    required = {
        "bcn_filename",
        "mapped_label",
        "lesion_id",
    }

    missing = required - set(meta.columns)

    if missing:
        raise ValueError(
            f"Metadata columns missing: {sorted(missing)}"
        )

    meta = meta[
        ["bcn_filename", "mapped_label", "lesion_id"]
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
            "Missing lesion_id in metadata."
        )

    unknown = (
        set(meta["mapped_label"].unique())
        - set(CLASSES)
    )

    if unknown:
        raise ValueError(
            f"Unexpected mapped labels: {sorted(unknown)}"
        )

    lesion_label_counts = (
        meta.groupby("lesion_id")["mapped_label"]
        .nunique()
    )

    if (lesion_label_counts != 1).any():
        raise ValueError(
            "Some lesion IDs have conflicting diagnosis labels."
        )

    return (
        meta.sort_values("bcn_filename")
        .reset_index(drop=True)
    )


# ============================================================
# LOAD ALL MODEL PREDICTIONS
# ============================================================

def load_predictions(meta):

    expected_filenames = set(
        meta["bcn_filename"]
    )

    model_data = {}

    probability_columns = [
        f"prob_{c}" for c in CLASSES
    ]

    for model_name, filename in MODELS.items():

        path = PRED_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        pred_df = pd.read_csv(path)

        required = (
            {
                "bcn_filename",
                "true_label",
                "predicted_label",
            }
            | set(probability_columns)
        )

        missing = required - set(pred_df.columns)

        if missing:
            raise ValueError(
                f"{filename} missing columns: {sorted(missing)}"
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
                f"Duplicate filenames in {filename}."
            )

        actual_filenames = set(
            pred_df["bcn_filename"]
        )

        if actual_filenames != expected_filenames:

            missing_files = (
                expected_filenames - actual_filenames
            )

            extra_files = (
                actual_filenames - expected_filenames
            )

            raise ValueError(
                f"Filename mismatch for {model_name}. "
                f"Missing={len(missing_files)}, "
                f"Extra={len(extra_files)}"
            )

        aligned = meta.merge(
            pred_df,
            on="bcn_filename",
            how="left",
            validate="one_to_one",
        )

        if len(aligned) != len(meta):
            raise ValueError(
                f"Row count mismatch for {model_name}."
            )

        if not np.array_equal(
            aligned["mapped_label"].to_numpy(),
            aligned["true_label"].to_numpy(),
        ):
            raise ValueError(
                f"True label mismatch for {model_name}."
            )

        y_pred = aligned[
            "predicted_label"
        ].map(CLASS_TO_INDEX)

        if y_pred.isna().any():
            raise ValueError(
                f"Unknown predicted class in {model_name}."
            )

        y_pred = y_pred.to_numpy(
            dtype=np.int64
        )

        probabilities = aligned[
            probability_columns
        ].to_numpy(dtype=np.float64)

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"Non-finite probabilities in {model_name}."
            )

        if (probabilities < -1e-8).any():
            raise ValueError(
                f"Negative probabilities in {model_name}."
            )

        row_sums = probabilities.sum(axis=1)

        if (row_sums <= 0).any():
            raise ValueError(
                f"Probability row sums to zero in {model_name}."
            )

        probabilities = (
            probabilities / row_sums[:, None]
        )

        if not np.array_equal(
            probabilities.argmax(axis=1),
            y_pred,
        ):
            raise ValueError(
                f"Predicted class does not match probability "
                f"argmax for {model_name}."
            )

        model_data[model_name] = {
            "image_pred": y_pred,
            "image_prob": probabilities,
        }

        print(
            f"Validated and loaded: {model_name}"
        )

    return model_data


# ============================================================
# CREATE LESION GROUPS
# ============================================================

def create_lesion_groups(meta):

    y_image = (
        meta["mapped_label"]
        .map(CLASS_TO_INDEX)
        .to_numpy(dtype=np.int64)
    )

    row_groups = []
    lesion_ids = []
    lesion_labels = []

    for lesion_id, group in meta.groupby(
        "lesion_id",
        sort=True,
    ):

        rows = group.index.to_numpy(
            dtype=np.int64
        )

        labels = np.unique(
            y_image[rows]
        )

        if len(labels) != 1:
            raise ValueError(
                f"Inconsistent labels for lesion {lesion_id}."
            )

        lesion_ids.append(str(lesion_id))
        row_groups.append(rows)
        lesion_labels.append(int(labels[0]))

    y_lesion = np.asarray(
        lesion_labels,
        dtype=np.int64,
    )

    strata = {
        c: np.flatnonzero(y_lesion == c)
        for c in range(N_CLASSES)
    }

    empty_classes = [
        CLASSES[c]
        for c, indices in strata.items()
        if len(indices) == 0
    ]

    if empty_classes:
        raise ValueError(
            f"No lesions for classes: {empty_classes}"
        )

    print("\nDataset information")
    print("-------------------")
    print("Images:", len(y_image))
    print("Unique lesions:", len(y_lesion))

    print("\nLesions per class:")

    for c in range(N_CLASSES):
        print(
            f"{CLASSES[c]}: {len(strata[c])}"
        )

    return (
        y_image,
        y_lesion,
        row_groups,
        strata,
    )


# ============================================================
# ORIGINAL POINT ESTIMATES
# ============================================================

def calculate_point_estimates(
    model_data,
    y_image,
    y_lesion,
    row_groups,
):

    rows = []

    for model_name, data in model_data.items():

        # Image-level metrics
        image_metrics = metrics_from_predictions(
            y_image,
            data["image_pred"],
        )

        image_metrics["macro_auroc"] = float(
            roc_auc_score(
                y_image,
                data["image_prob"],
                labels=np.arange(N_CLASSES),
                multi_class="ovr",
                average="macro",
            )
        )

        # Lesion-level probability aggregation
        lesion_prob = np.vstack([
            data["image_prob"][group_rows].mean(axis=0)
            for group_rows in row_groups
        ])

        lesion_pred = lesion_prob.argmax(axis=1)

        lesion_metrics = metrics_from_predictions(
            y_lesion,
            lesion_pred,
        )

        lesion_metrics["macro_auroc"] = float(
            roc_auc_score(
                y_lesion,
                lesion_prob,
                labels=np.arange(N_CLASSES),
                multi_class="ovr",
                average="macro",
            )
        )

        for level, metrics in [
            ("image", image_metrics),
            ("lesion", lesion_metrics),
        ]:

            rows.append({
                "model": model_name,
                "evaluation_unit": level,
                "n_images": len(y_image),
                "n_lesions": len(y_lesion),
                **metrics,
            })

    return pd.DataFrame(rows)


# ============================================================
# PAIRED LESION-CLUSTER BOOTSTRAP
# ============================================================

def run_paired_bootstrap(
    model_data,
    y_image,
    y_lesion,
    row_groups,
    strata,
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    storage = {}

    for level in ["image", "lesion"]:

        for better, other in COMPARISONS:

            for metric in BOOTSTRAP_METRICS:

                storage[
                    (level, better, other, metric)
                ] = np.empty(
                    N_BOOTSTRAP,
                    dtype=np.float64,
                )

    # Precompute lesion-level predictions.
    lesion_data = {}

    for model_name, data in model_data.items():

        lesion_prob = np.vstack([
            data["image_prob"][rows].mean(axis=0)
            for rows in row_groups
        ])

        lesion_data[model_name] = {
            "pred": lesion_prob.argmax(axis=1)
        }

    print("\nStarting paired bootstrap")
    print("Replicates:", N_BOOTSTRAP)
    print(
        "Same sampled lesion IDs will be used "
        "for every model in each replicate."
    )

    for b in range(N_BOOTSTRAP):

        # Sample lesion IDs separately within each class.
        sampled_lesions = np.concatenate([
            rng.choice(
                strata[c],
                size=len(strata[c]),
                replace=True,
            )
            for c in range(N_CLASSES)
        ])

        # Include all images belonging to each sampled lesion.
        sampled_images = np.concatenate([
            row_groups[i]
            for i in sampled_lesions
        ])

        image_metrics_by_model = {}
        lesion_metrics_by_model = {}

        # Evaluate every model on the same bootstrap sample.
        for model_name, data in model_data.items():

            image_metrics_by_model[model_name] = (
                metrics_from_predictions(
                    y_image[sampled_images],
                    data["image_pred"][sampled_images],
                )
            )

            lesion_metrics_by_model[model_name] = (
                metrics_from_predictions(
                    y_lesion[sampled_lesions],
                    lesion_data[model_name]["pred"][
                        sampled_lesions
                    ],
                )
            )

        # Store paired differences.
        for better, other in COMPARISONS:

            for metric in BOOTSTRAP_METRICS:

                image_difference = (
                    image_metrics_by_model[better][metric]
                    - image_metrics_by_model[other][metric]
                )

                lesion_difference = (
                    lesion_metrics_by_model[better][metric]
                    - lesion_metrics_by_model[other][metric]
                )

                storage[
                    ("image", better, other, metric)
                ][b] = image_difference

                storage[
                    ("lesion", better, other, metric)
                ][b] = lesion_difference

        if (
            (b + 1) % 250 == 0
            or (b + 1) == N_BOOTSTRAP
        ):

            print(
                f"Bootstrap: {b + 1}/{N_BOOTSTRAP}"
            )

    return storage


# ============================================================
# CREATE COMPARISON TABLE
# ============================================================

def build_comparison_table(
    point_df,
    storage,
):

    point_lookup = {}

    for _, row in point_df.iterrows():

        point_lookup[
            (row["evaluation_unit"], row["model"])
        ] = row.to_dict()

    records = []

    # Bootstrap CIs for the classification metrics.
    for level in ["image", "lesion"]:

        for better, other in COMPARISONS:

            for metric in BOOTSTRAP_METRICS:

                samples = storage[
                    (level, better, other, metric)
                ]

                better_value = float(
                    point_lookup[(level, better)][metric]
                )

                other_value = float(
                    point_lookup[(level, other)][metric]
                )

                difference = (
                    better_value - other_value
                )

                ci_low, ci_high = np.percentile(
                    samples,
                    [2.5, 97.5],
                )

                is_primary = (
                    level == PRIMARY_LEVEL
                    and metric == PRIMARY_METRIC
                )

                if is_primary:

                    adjusted_low, adjusted_high = (
                        np.percentile(
                            samples,
                            [
                                BONFERRONI_LOW_Q,
                                BONFERRONI_HIGH_Q,
                            ],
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

                    "comparison": (
                        f"{better} minus {other}"
                    ),

                    "metric": metric,

                    "better_model_point_estimate": (
                        better_value
                    ),

                    "other_model_point_estimate": (
                        other_value
                    ),

                    "difference": difference,

                    "ci_95_low": float(ci_low),

                    "ci_95_high": float(ci_high),

                    "ci_95_excludes_zero": bool(
                        ci_low > 0 or ci_high < 0
                    ),

                    "is_primary_endpoint": is_primary,

                    "bonferroni_ci_level": (
                        97.5 if is_primary else np.nan
                    ),

                    "bonferroni_ci_low": (
                        float(adjusted_low)
                        if is_primary else np.nan
                    ),

                    "bonferroni_ci_high": (
                        float(adjusted_high)
                        if is_primary else np.nan
                    ),

                    "bonferroni_ci_excludes_zero": (
                        adjusted_excludes_zero
                    ),

                    "bootstrap_replicates": N_BOOTSTRAP,
                })

            # AUROC: point estimate only.
            better_auc = float(
                point_lookup[(level, better)]["macro_auroc"]
            )

            other_auc = float(
                point_lookup[(level, other)]["macro_auroc"]
            )

            records.append({

                "evaluation_unit": level,

                "comparison": (
                    f"{better} minus {other}"
                ),

                "metric": "macro_auroc",

                "better_model_point_estimate": better_auc,

                "other_model_point_estimate": other_auc,

                "difference": better_auc - other_auc,

                "ci_95_low": np.nan,

                "ci_95_high": np.nan,

                "ci_95_excludes_zero": None,

                "is_primary_endpoint": False,

                "bonferroni_ci_level": np.nan,

                "bonferroni_ci_low": np.nan,

                "bonferroni_ci_high": np.nan,

                "bonferroni_ci_excludes_zero": None,

                "bootstrap_replicates": 0,
            })

    return pd.DataFrame(records)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 76)
    print("PAIRED LESION-CLUSTER BOOTSTRAP")
    print("5,000 REPLICATES")
    print("=" * 76)

    # 1. Load metadata
    print("\n[1] Loading metadata...")

    meta = load_metadata()

    # 2. Create lesion clusters
    print("\n[2] Creating lesion clusters...")

    (
        y_image,
        y_lesion,
        row_groups,
        strata,
    ) = create_lesion_groups(meta)

    # 3. Load predictions
    print("\n[3] Loading model predictions...")

    model_data = load_predictions(meta)

    # 4. Original point estimates
    print("\n[4] Calculating point estimates...")

    point_df = calculate_point_estimates(
        model_data,
        y_image,
        y_lesion,
        row_groups,
    )

    point_df.to_csv(
        POINT_CSV,
        index=False,
    )

    print("\nPOINT ESTIMATES")
    print(point_df.to_string(index=False))

    # 5. Paired bootstrap
    print("\n[5] Running paired bootstrap...")

    storage = run_paired_bootstrap(
        model_data,
        y_image,
        y_lesion,
        row_groups,
        strata,
    )

    # 6. Build comparison results
    print("\n[6] Building comparison table...")

    comparison_df = build_comparison_table(
        point_df,
        storage,
    )

    comparison_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    # 7. Save protocol
    protocol = {

        "analysis": (
            "Paired class-stratified lesion-cluster bootstrap"
        ),

        "dataset": (
            "BCN20000 mapped seven-class external evaluation subset"
        ),

        "source_partition": (
            "bcn_20k_train; not official BCN20000 test split"
        ),

        "n_images": int(len(y_image)),

        "n_unique_lesions": int(len(y_lesion)),

        "classes": CLASSES,

        "lesion_clusters_per_class": {
            CLASSES[c]: int(len(strata[c]))
            for c in range(N_CLASSES)
        },

        "models": list(MODELS.keys()),

        "comparisons": [
            f"{a} minus {b}"
            for a, b in COMPARISONS
        ],

        "bootstrap_replicates": N_BOOTSTRAP,

        "random_seed": RANDOM_SEED,

        "sampling": (
            "Within each class, sample the observed number of "
            "lesion IDs with replacement. Retain every image "
            "belonging to each sampled lesion. The same sampled "
            "lesion IDs are used for every model in each replicate."
        ),

        "primary_endpoint": (
            "Lesion-level Macro-F1 difference"
        ),

        "multiple_comparison_correction": (
            "Bonferroni correction for two two-sided primary "
            "comparisons; 97.5% percentile CI for each comparison."
        ),

        "secondary_metrics": BOOTSTRAP_METRICS,

        "secondary_confidence_intervals": (
            "Pointwise 95% paired percentile bootstrap intervals."
        ),

        "macro_auroc": (
            "Point estimates only; no bootstrap CI calculated."
        ),

        "external_labels_used_for_training_or_tuning": False,

        "limitations": [

            "Class-stratified intervals condition on the observed "
            "number of lesion clusters per diagnosis class.",

            "Patient-level clustering was not performed. "
            "The cluster unit is lesion_id.",

            "This subset comes from bcn_20k_train and is not "
            "the official BCN20000 test partition.",

            "Bonferroni-adjusted intervals apply only to the two "
            "pre-specified lesion-level Macro-F1 comparisons.",

            "Secondary 95% intervals are pointwise and are not "
            "adjusted for multiple comparisons.",
        ],
    }

    PROTOCOL_JSON.write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    # 8. Display results
    print("\n" + "=" * 76)
    print("PAIRED COMPARISON RESULTS")
    print("=" * 76)

    display_columns = [

        "evaluation_unit",
        "comparison",
        "metric",
        "difference",
        "ci_95_low",
        "ci_95_high",
        "bonferroni_ci_low",
        "bonferroni_ci_high",
        "bonferroni_ci_excludes_zero",
    ]

    print(
        comparison_df[
            display_columns
        ].to_string(index=False)
    )

    # 9. Primary endpoint only
    print("\n" + "=" * 76)
    print("PRIMARY ENDPOINT: LESION-LEVEL MACRO-F1")
    print("=" * 76)

    primary = comparison_df[
        (comparison_df["evaluation_unit"] == "lesion")
        & (comparison_df["metric"] == "macro_f1")
    ]

    print(
        primary[
            [
                "comparison",
                "difference",
                "bonferroni_ci_level",
                "bonferroni_ci_low",
                "bonferroni_ci_high",
                "bonferroni_ci_excludes_zero",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 76)
    print("ANALYSIS COMPLETED")
    print("=" * 76)

    print("\nSaved comparison:")
    print(OUTPUT_CSV)

    print("\nSaved point estimates:")
    print(POINT_CSV)

    print("\nSaved protocol:")
    print(PROTOCOL_JSON)


if __name__ == "__main__":
    main()
