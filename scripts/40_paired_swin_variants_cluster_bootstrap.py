
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.metrics import (
    classification_report,
    roc_auc_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")
REPORTS = ROOT / "reports"
SPLITS = ROOT / "splits"

METADATA_CSV = SPLITS / "bcn_external_eval_7class.csv"

PREDICTION_FILES = {
    "Baseline_Swin":
        REPORTS / "corrected_bcn_external" /
        "swintiny_bcn_predictions.csv",

    "ClassBalanced_Swin":
        REPORTS / "classbalanced_swin_evaluation" /
        "external_bcn" / "predictions.csv",

    "CorrectedCE_Recovery":
        REPORTS / "corrected_ce_swin_recovery_evaluation" /
        "external_bcn_subset" / "predictions.csv"
}

OUTPUT_DIR = (
    REPORTS / "three_swin_variants_lesion_cluster_bootstrap"
)

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

NUM_CLASSES = len(CLASS_NAMES)

BOOTSTRAP_REPLICATES = 5000

# AUROC is more computationally expensive.
# Its cluster-bootstrap CI uses 1,000 replicates.
AUROC_BOOTSTRAP_REPLICATES = 1000

RANDOM_SEED = 20261106

PAIRWISE_COMPARISONS = [
    ("Baseline_Swin", "ClassBalanced_Swin"),
    ("Baseline_Swin", "CorrectedCE_Recovery"),
    ("ClassBalanced_Swin", "CorrectedCE_Recovery")
]

CORE_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall"
]


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def check_file(path, description):

    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )


def normalize_filename(value):

    if pd.isna(value):
        raise ValueError("Missing image filename.")

    return Path(
        str(value).strip()
    ).name.lower()


def normalize_label(value):

    if pd.isna(value):
        raise ValueError("Missing class label.")

    value = str(value).strip().lower()

    if value in CLASS_TO_INDEX:
        return value

    # Also allow numeric class indices.
    try:
        number = float(value)
        index = int(number)

        if (
            number == index
            and 0 <= index < NUM_CLASSES
        ):
            return CLASS_NAMES[index]

    except (ValueError, TypeError):
        pass

    raise ValueError(
        f"Unknown label: {value}"
    )


def find_column(df, candidates):

    columns = {
        column.lower(): column
        for column in df.columns
    }

    for candidate in candidates:

        if candidate.lower() in columns:
            return columns[candidate.lower()]

    raise ValueError(
        f"Required column not found.\n"
        f"Tried: {candidates}\n"
        f"Available: {list(df.columns)}"
    )


# ============================================================
# 3. LOAD BCN METADATA
# ============================================================

def load_metadata():

    check_file(
        METADATA_CSV,
        "BCN evaluation metadata"
    )

    df = pd.read_csv(
        METADATA_CSV
    )

    required = {
        "bcn_filename",
        "mapped_label",
        "lesion_id"
    }

    missing = required - set(df.columns)

    if missing:

        raise ValueError(
            f"Metadata missing columns: {missing}"
        )

    metadata = df[
        [
            "bcn_filename",
            "mapped_label",
            "lesion_id"
        ]
    ].copy()

    metadata["image_key"] = (
        metadata["bcn_filename"]
        .map(normalize_filename)
    )

    metadata["true_label"] = (
        metadata["mapped_label"]
        .map(normalize_label)
    )

    metadata["lesion_id"] = (
        metadata["lesion_id"]
        .astype(str)
        .str.strip()
    )

    if metadata["image_key"].duplicated().any():

        raise ValueError(
            "Duplicate BCN filenames found in metadata."
        )

    if (
        metadata["lesion_id"].isna().any()
        or (metadata["lesion_id"] == "").any()
    ):

        raise ValueError(
            "Missing lesion_id values in metadata."
        )

    # Each lesion must have one ground-truth class.
    lesion_class_counts = (
        metadata.groupby("lesion_id")["true_label"]
        .nunique()
    )

    inconsistent = lesion_class_counts[
        lesion_class_counts > 1
    ]

    if len(inconsistent):

        raise ValueError(
            "Lesions with inconsistent labels detected: "
            f"{inconsistent.index[:10].tolist()}"
        )

    metadata = (
        metadata.sort_values("image_key")
        .reset_index(drop=True)
    )

    return metadata


# ============================================================
# 4. LOAD AND NORMALIZE MODEL PREDICTIONS
# ============================================================

def load_model_predictions(
    model_name,
    prediction_path,
    metadata
):

    check_file(
        prediction_path,
        f"{model_name} prediction file"
    )

    df = pd.read_csv(
        prediction_path
    )

    filename_col = find_column(
        df,
        [
            "bcn_filename",
            "image_identifier",
            "image_id",
            "filename"
        ]
    )

    true_col = find_column(
        df,
        [
            "true_label",
            "true_class",
            "mapped_label",
            "true_label_index"
        ]
    )

    probability_columns = [
        f"prob_{name}"
        for name in CLASS_NAMES
    ]

    missing_probabilities = [
        column
        for column in probability_columns
        if column not in df.columns
    ]

    if missing_probabilities:

        raise ValueError(
            f"{model_name} missing probabilities: "
            f"{missing_probabilities}"
        )

    df["image_key"] = (
        df[filename_col]
        .map(normalize_filename)
    )

    df["true_label"] = (
        df[true_col]
        .map(normalize_label)
    )

    if df["image_key"].duplicated().any():

        raise ValueError(
            f"{model_name} contains duplicate filenames."
        )

    # Verify exact coverage of the metadata subset.
    metadata_keys = set(
        metadata["image_key"]
    )

    prediction_keys = set(
        df["image_key"]
    )

    missing = metadata_keys - prediction_keys
    extra = prediction_keys - metadata_keys

    if missing or extra:

        raise ValueError(
            f"{model_name} filename mismatch.\n"
            f"Missing: {len(missing)}\n"
            f"Extra: {len(extra)}\n"
            f"Missing examples: {list(missing)[:5]}"
        )

    df = (
        df.set_index("image_key")
        .loc[metadata["image_key"]]
        .reset_index()
    )

    # Ground-truth verification.
    metadata_labels = metadata[
        "true_label"
    ].to_numpy()

    prediction_labels = df[
        "true_label"
    ].to_numpy()

    if not np.array_equal(
        metadata_labels,
        prediction_labels
    ):

        raise ValueError(
            f"{model_name}: prediction labels "
            "do not match metadata labels."
        )

    probabilities = (
        df[probability_columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            f"{model_name}: invalid probability values."
        )

    if (probabilities < -1e-8).any():

        raise ValueError(
            f"{model_name}: negative probabilities found."
        )

    sums = probabilities.sum(axis=1)

    if not np.allclose(
        sums,
        1.0,
        atol=1e-3,
        rtol=1e-3
    ):

        raise ValueError(
            f"{model_name}: probability rows do not "
            "sum approximately to one."
        )

    predicted_indices = np.argmax(
        probabilities,
        axis=1
    )

    # If a predicted-label column exists, verify it.
    pred_col = None

    for candidate in [
        "predicted_label",
        "predicted_class",
        "predicted_label_index"
    ]:

        if candidate in df.columns:
            pred_col = candidate
            break

    if pred_col is not None:

        supplied_labels = (
            df[pred_col]
            .map(normalize_label)
        )

        supplied_indices = np.array([
            CLASS_TO_INDEX[x]
            for x in supplied_labels
        ])

        mismatch_count = int(
            np.sum(
                supplied_indices != predicted_indices
            )
        )

        if mismatch_count:

            raise ValueError(
                f"{model_name}: {mismatch_count} predictions "
                "disagree with argmax(probabilities)."
            )

    return {
        "probabilities": probabilities,
        "predictions": predicted_indices.astype(np.int64)
    }


# ============================================================
# 5. BUILD COMMON ALIGNED DATA
# ============================================================

def build_common_data(metadata):

    model_predictions = {}

    print("\n[1] LOADING MODEL PREDICTIONS")

    for model_name, path in PREDICTION_FILES.items():

        print(
            f"\nLoading: {model_name}"
        )

        model_predictions[model_name] = (
            load_model_predictions(
                model_name,
                path,
                metadata
            )
        )

        print(
            "Verified:",
            len(metadata),
            "images"
        )

    image_true = (
        metadata["true_label"]
        .map(CLASS_TO_INDEX)
        .to_numpy(dtype=np.int64)
    )

    image_lesion_ids = (
        metadata["lesion_id"]
        .astype(str)
        .to_numpy()
    )

    image_probs = {}
    image_preds = {}

    for model_name, result in model_predictions.items():

        image_probs[model_name] = (
            result["probabilities"]
        )

        image_preds[model_name] = (
            result["predictions"]
        )

    # --------------------------------------------------------
    # Aggregate image probabilities by lesion.
    # --------------------------------------------------------

    lesion_metadata = (
        metadata[
            ["lesion_id", "true_label"]
        ]
        .drop_duplicates("lesion_id")
        .sort_values("lesion_id")
        .reset_index(drop=True)
    )

    lesion_ids = (
        lesion_metadata["lesion_id"]
        .astype(str)
        .to_numpy()
    )

    lesion_true = (
        lesion_metadata["true_label"]
        .map(CLASS_TO_INDEX)
        .to_numpy(dtype=np.int64)
    )

    lesion_probs = {}
    lesion_preds = {}

    for model_name in PREDICTION_FILES:

        probability_df = pd.DataFrame(
            image_probs[model_name],
            columns=[
                f"prob_{name}"
                for name in CLASS_NAMES
            ]
        )

        probability_df["lesion_id"] = (
            image_lesion_ids
        )

        averaged = (
            probability_df
            .groupby("lesion_id", sort=True)[
                [
                    f"prob_{name}"
                    for name in CLASS_NAMES
                ]
            ]
            .mean()
            .reindex(lesion_ids)
        )

        probabilities = (
            averaged.to_numpy(dtype=np.float64)
        )

        lesion_probs[model_name] = probabilities

        lesion_preds[model_name] = (
            np.argmax(
                probabilities,
                axis=1
            ).astype(np.int64)
        )

    image_data = {
        "truth": image_true,
        "cluster_ids": image_lesion_ids,
        "probabilities": image_probs,
        "predictions": image_preds,
        "n_observations": len(image_true),
        "n_clusters": len(np.unique(image_lesion_ids))
    }

    lesion_data = {
        "truth": lesion_true,
        "cluster_ids": lesion_ids,
        "probabilities": lesion_probs,
        "predictions": lesion_preds,
        "n_observations": len(lesion_true),
        "n_clusters": len(lesion_ids)
    }

    return image_data, lesion_data


# ============================================================
# 6. METRICS
# ============================================================

def confusion_matrix_weighted(
    y_true,
    y_pred,
    weights=None
):

    if weights is None:

        weights = np.ones(
            len(y_true),
            dtype=np.float64
        )

    encoded = (
        y_true * NUM_CLASSES
        + y_pred
    )

    matrix = np.bincount(
        encoded,
        weights=weights,
        minlength=NUM_CLASSES * NUM_CLASSES
    )

    return matrix.reshape(
        NUM_CLASSES,
        NUM_CLASSES
    )


def metrics_from_confusion(cm):

    cm = np.asarray(
        cm,
        dtype=np.float64
    )

    total = cm.sum()

    tp = np.diag(cm)

    true_support = cm.sum(axis=1)
    predicted_support = cm.sum(axis=0)

    recall = np.divide(
        tp,
        true_support,
        out=np.zeros_like(tp),
        where=true_support > 0
    )

    precision = np.divide(
        tp,
        predicted_support,
        out=np.zeros_like(tp),
        where=predicted_support > 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0
    )

    return {
        "accuracy": float(tp.sum() / total),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean())
    }


def calculate_auc(
    y_true,
    probabilities,
    sample_weight=None
):

    try:

        return float(
            roc_auc_score(
                y_true,
                probabilities,
                labels=list(range(NUM_CLASSES)),
                multi_class="ovr",
                average="macro",
                sample_weight=sample_weight
            )
        )

    except ValueError:

        return float("nan")


# ============================================================
# 7. POINT ESTIMATES
# ============================================================

def calculate_point_estimates(
    unit_data,
    unit_name,
    output_dir
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    y_true = unit_data["truth"]

    rows = []

    for model_name in PREDICTION_FILES:

        y_pred = (
            unit_data["predictions"][model_name]
        )

        y_prob = (
            unit_data["probabilities"][model_name]
        )

        cm = confusion_matrix_weighted(
            y_true,
            y_pred
        )

        metrics = metrics_from_confusion(
            cm
        )

        metrics["macro_auroc"] = calculate_auc(
            y_true,
            y_prob
        )

        rows.append({
            "evaluation_unit": unit_name,
            "model": model_name,
            "n_observations": len(y_true),
            "n_lesion_clusters": unit_data["n_clusters"],
            **metrics
        })

        # Save class-wise report.
        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0
        )

        pd.DataFrame(report).transpose().to_csv(
            output_dir / f"{model_name.lower()}_classification_report.csv",
            encoding="utf-8-sig"
        )

        pd.DataFrame(
            cm,
            index=[
                f"true_{name}"
                for name in CLASS_NAMES
            ],
            columns=[
                f"pred_{name}"
                for name in CLASS_NAMES
            ]
        ).to_csv(
            output_dir / f"{model_name.lower()}_confusion_matrix.csv",
            encoding="utf-8-sig"
        )

    return pd.DataFrame(rows)


# ============================================================
# 8. PRECOMPUTE LESION-CLUSTER CONTRIBUTIONS
# ============================================================

def build_cluster_structure(unit_data):

    y_true = unit_data["truth"]

    cluster_ids = (
        unit_data["cluster_ids"]
        .astype(str)
    )

    cluster_table = pd.DataFrame({
        "cluster_id": cluster_ids,
        "true_index": y_true
    })

    label_count = (
        cluster_table
        .groupby("cluster_id")["true_index"]
        .nunique()
    )

    if (label_count > 1).any():

        raise ValueError(
            "A lesion cluster has multiple true labels."
        )

    unique_clusters = (
        cluster_table
        .drop_duplicates("cluster_id")
        .sort_values(
            ["true_index", "cluster_id"]
        )
    )

    class_cluster_ids = {}
    class_row_groups = {}

    for class_index in range(NUM_CLASSES):

        ids = (
            unique_clusters.loc[
                unique_clusters["true_index"] == class_index,
                "cluster_id"
            ]
            .astype(str)
            .tolist()
        )

        if not ids:

            raise ValueError(
                f"No clusters for class "
                f"{CLASS_NAMES[class_index]}"
            )

        class_cluster_ids[class_index] = ids

        groups = []

        for lesion_id in ids:

            row_indices = np.flatnonzero(
                cluster_ids == lesion_id
            )

            groups.append(
                row_indices
            )

        class_row_groups[class_index] = groups

    contributions = {
        model_name: {}
        for model_name in PREDICTION_FILES
    }

    for class_index in range(NUM_CLASSES):

        groups = class_row_groups[class_index]

        for model_name in PREDICTION_FILES:

            prediction = (
                unit_data["predictions"][model_name]
            )

            contribution = np.zeros(
                (
                    len(groups),
                    NUM_CLASSES,
                    NUM_CLASSES
                ),
                dtype=np.float64
            )

            for position, indices in enumerate(groups):

                predicted_counts = np.bincount(
                    prediction[indices],
                    minlength=NUM_CLASSES
                )

                contribution[
                    position,
                    class_index,
                    :
                ] = predicted_counts

            contributions[model_name][
                class_index
            ] = contribution

    return {
        "class_cluster_ids": class_cluster_ids,
        "class_row_groups": class_row_groups,
        "confusion_contributions": contributions,
        "n_rows": len(y_true)
    }


# ============================================================
# 9. PAIRED CLUSTER BOOTSTRAP
# ============================================================

def run_cluster_bootstrap(
    unit_data,
    unit_name,
    rng
):

    print("\n" + "=" * 75)

    print(
        f"PAIRED LESION-CLUSTER BOOTSTRAP: {unit_name}"
    )

    print("=" * 75)

    structure = build_cluster_structure(
        unit_data
    )

    y_true = unit_data["truth"]

    probabilities = (
        unit_data["probabilities"]
    )

    model_names = list(
        PREDICTION_FILES
    )

    bootstrap_metrics = {
        model: {
            metric: np.zeros(
                BOOTSTRAP_REPLICATES,
                dtype=np.float64
            )
            for metric in CORE_METRICS
        }
        for model in model_names
    }

    bootstrap_auc = {
        model: np.full(
            AUROC_BOOTSTRAP_REPLICATES,
            np.nan,
            dtype=np.float64
        )
        for model in model_names
    }

    start_time = time.time()

    for replicate in range(
        BOOTSTRAP_REPLICATES
    ):

        class_counts = {}

        row_weights = np.zeros(
            structure["n_rows"],
            dtype=np.float64
        )

        # Same class-stratified cluster sample for every model.
        for class_index in range(NUM_CLASSES):

            clusters = (
                structure["class_cluster_ids"][
                    class_index
                ]
            )

            number_of_clusters = len(clusters)

            sampled = rng.integers(
                0,
                number_of_clusters,
                size=number_of_clusters
            )

            counts = np.bincount(
                sampled,
                minlength=number_of_clusters
            ).astype(np.float64)

            class_counts[class_index] = counts

            # Each image inherits the multiplicity of its lesion.
            for position, indices in enumerate(
                structure["class_row_groups"][class_index]
            ):

                if counts[position] > 0:

                    row_weights[indices] = (
                        counts[position]
                    )

        for model_name in model_names:

            cm = np.zeros(
                (NUM_CLASSES, NUM_CLASSES),
                dtype=np.float64
            )

            for class_index in range(NUM_CLASSES):

                counts = class_counts[class_index]

                contributions = (
                    structure["confusion_contributions"]
                    [model_name][class_index]
                )

                cm += np.tensordot(
                    counts,
                    contributions,
                    axes=(0, 0)
                )

            metrics = metrics_from_confusion(
                cm
            )

            for metric in CORE_METRICS:

                bootstrap_metrics[
                    model_name
                ][metric][replicate] = metrics[metric]

            # AUROC uses 1,000 paired bootstrap replicates.
            if replicate < AUROC_BOOTSTRAP_REPLICATES:

                bootstrap_auc[
                    model_name
                ][replicate] = calculate_auc(
                    y_true,
                    probabilities[model_name],
                    sample_weight=row_weights
                )

        if (
            (replicate + 1) % 250 == 0
            or replicate + 1 == BOOTSTRAP_REPLICATES
        ):

            elapsed = (
                time.time() - start_time
            ) / 60

            print(
                f"Bootstrap: {replicate + 1}/"
                f"{BOOTSTRAP_REPLICATES} "
                f"| {elapsed:.1f} minutes elapsed",
                flush=True
            )

    return {
        "metrics": bootstrap_metrics,
        "macro_auroc": bootstrap_auc
    }


# ============================================================
# 10. CONFIDENCE INTERVALS
# ============================================================

def percentile_ci(
    values,
    confidence=0.95
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:

        return np.nan, np.nan

    alpha = 1.0 - confidence

    lower, upper = np.quantile(
        values,
        [
            alpha / 2,
            1 - alpha / 2
        ]
    )

    return float(lower), float(upper)


# ============================================================
# 11. PAIRED MODEL COMPARISONS
# ============================================================

def build_pairwise_results(
    point_df,
    bootstrap_result,
    unit_name
):

    rows = []

    point_lookup = {}

    for _, row in point_df.iterrows():

        point_lookup[
            (row["model"], row["metric"])
        ] = float(row["value"])

    all_metrics = (
        CORE_METRICS
        + ["macro_auroc"]
    )

    for model_a, model_b in PAIRWISE_COMPARISONS:

        for metric in all_metrics:

            if metric == "macro_auroc":

                samples = (
                    bootstrap_result["macro_auroc"][model_a]
                    - bootstrap_result["macro_auroc"][model_b]
                )

                replicate_count = (
                    AUROC_BOOTSTRAP_REPLICATES
                )

            else:

                samples = (
                    bootstrap_result["metrics"][model_a][metric]
                    - bootstrap_result["metrics"][model_b][metric]
                )

                replicate_count = (
                    BOOTSTRAP_REPLICATES
                )

            observed_difference = (
                point_lookup[(model_a, metric)]
                - point_lookup[(model_b, metric)]
            )

            ci_low, ci_high = percentile_ci(
                samples,
                confidence=0.95
            )

            row = {

                "evaluation_unit": unit_name,

                "comparison": (
                    f"{model_a} minus {model_b}"
                ),

                "metric": metric,

                "point_difference": observed_difference,

                "ci_95_low": ci_low,

                "ci_95_high": ci_high,

                "ci_95_excludes_zero": (
                    ci_low > 0 or ci_high < 0
                ),

                "bootstrap_replicates": replicate_count,

                "bootstrap_unit": "lesion_id",

                "sampling": "class-stratified paired cluster bootstrap"

            }

            # Primary paired endpoint:
            # lesion-level Macro-F1.
            # Adjust for three pairwise comparisons.
            if (
                unit_name == "lesion"
                and metric == "macro_f1"
            ):

                adjusted_confidence = (
                    1.0
                    - 0.05 / len(PAIRWISE_COMPARISONS)
                )

                adj_low, adj_high = percentile_ci(
                    samples,
                    confidence=adjusted_confidence
                )

                row.update({

                    "bonferroni_ci_level_pct":
                        adjusted_confidence * 100,

                    "bonferroni_ci_low":
                        adj_low,

                    "bonferroni_ci_high":
                        adj_high,

                    "bonferroni_ci_excludes_zero": (
                        adj_low > 0 or adj_high < 0
                    )

                })

            else:

                row.update({

                    "bonferroni_ci_level_pct": np.nan,

                    "bonferroni_ci_low": np.nan,

                    "bonferroni_ci_high": np.nan,

                    "bonferroni_ci_excludes_zero": np.nan

                })

            rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 80)

    print(
        "THREE SWIN VARIANTS - LESION CLUSTER BOOTSTRAP"
    )

    print("=" * 80)

    print(
        "Bootstrap replicates:",
        BOOTSTRAP_REPLICATES
    )

    print(
        "AUROC bootstrap replicates:",
        AUROC_BOOTSTRAP_REPLICATES
    )

    print(
        "Random seed:",
        RANDOM_SEED
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load metadata.
    # --------------------------------------------------------

    print(
        "\n[1] LOADING BCN METADATA"
    )

    metadata = load_metadata()

    print(
        "Images:",
        len(metadata)
    )

    print(
        "Unique lesions:",
        metadata["lesion_id"].nunique()
    )

    print(
        "\nClass distribution:"
    )

    print(
        metadata["true_label"]
        .value_counts()
        .reindex(CLASS_NAMES)
        .to_string()
    )

    # --------------------------------------------------------
    # Align predictions.
    # --------------------------------------------------------

    print(
        "\n[2] ALIGNING THREE MODELS"
    )

    image_data, lesion_data = (
        build_common_data(metadata)
    )

    print(
        "\nImage-level observations:",
        image_data["n_observations"]
    )

    print(
        "Unique lesion clusters:",
        image_data["n_clusters"]
    )

    print(
        "Lesion-level observations:",
        lesion_data["n_observations"]
    )

    # --------------------------------------------------------
    # Save audit.
    # --------------------------------------------------------

    audit = {

        "metadata": str(METADATA_CSV),

        "prediction_files": {
            name: str(path)
            for name, path in PREDICTION_FILES.items()
        },

        "image_count": image_data["n_observations"],

        "unique_lesions": image_data["n_clusters"],

        "class_order": CLASS_NAMES,

        "lesion_counts_by_class": {
            name: int(
                metadata.loc[
                    metadata["true_label"] == name,
                    "lesion_id"
                ].nunique()
            )
            for name in CLASS_NAMES
        },

        "bootstrap_method": (
            "Class-stratified paired lesion-cluster bootstrap"
        ),

        "bootstrap_replicates": BOOTSTRAP_REPLICATES,

        "auroc_bootstrap_replicates": (
            AUROC_BOOTSTRAP_REPLICATES
        ),

        "random_seed": RANDOM_SEED,

        "lesion_aggregation": (
            "Arithmetic mean of image-level class probabilities "
            "within lesion_id, followed by argmax."
        ),

        "primary_endpoint": (
            "Lesion-level Macro-F1; Bonferroni-adjusted "
            "confidence intervals for three model comparisons."
        ),

        "external_subset_note": (
            "Labeled external evaluation subset derived from "
            "bcn_20k_train; not the official bcn_20k_test split."
        ),

        "external_labels_used_for_training": False

    }

    with open(
        OUTPUT_DIR / "alignment_and_protocol_audit.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            audit,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # Point estimates.
    # --------------------------------------------------------

    print(
        "\n[3] IMAGE-LEVEL POINT ESTIMATES"
    )

    image_points = calculate_point_estimates(
        image_data,
        "image",
        OUTPUT_DIR / "image_level"
    )

    print(
        "\n[4] LESION-LEVEL POINT ESTIMATES"
    )

    lesion_points = calculate_point_estimates(
        lesion_data,
        "lesion",
        OUTPUT_DIR / "lesion_level"
    )

    point_df = pd.concat(
        [
            image_points,
            lesion_points
        ],
        ignore_index=True
    )

    point_df.to_csv(
        OUTPUT_DIR / "three_model_point_estimates.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Convert to long format for pairwise calculation.
    point_long = []

    for _, row in point_df.iterrows():

        for metric in (
            CORE_METRICS
            + ["macro_auroc"]
        ):

            point_long.append({

                "evaluation_unit": row["evaluation_unit"],

                "model": row["model"],

                "metric": metric,

                "value": row[metric]

            })

    point_long = pd.DataFrame(
        point_long
    )

    # --------------------------------------------------------
    # Bootstrap.
    # --------------------------------------------------------

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    print(
        "\n[5] IMAGE-LEVEL BOOTSTRAP"
    )

    image_bootstrap = run_cluster_bootstrap(
        image_data,
        "image",
        rng
    )

    print(
        "\n[6] LESION-LEVEL BOOTSTRAP"
    )

    lesion_bootstrap = run_cluster_bootstrap(
        lesion_data,
        "lesion",
        rng
    )

    # --------------------------------------------------------
    # Pairwise comparisons.
    # --------------------------------------------------------

    print(
        "\n[7] PAIRED COMPARISONS"
    )

    image_comparisons = build_pairwise_results(
        point_long[
            point_long["evaluation_unit"] == "image"
        ],
        image_bootstrap,
        "image"
    )

    lesion_comparisons = build_pairwise_results(
        point_long[
            point_long["evaluation_unit"] == "lesion"
        ],
        lesion_bootstrap,
        "lesion"
    )

    pairwise_df = pd.concat(
        [
            image_comparisons,
            lesion_comparisons
        ],
        ignore_index=True
    )

    pairwise_df.to_csv(
        OUTPUT_DIR / "paired_cluster_bootstrap_comparisons.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Save raw bootstrap distributions.
    # --------------------------------------------------------

    arrays = {}

    for unit_name, result in [
        ("image", image_bootstrap),
        ("lesion", lesion_bootstrap)
    ]:

        for model_name in PREDICTION_FILES:

            for metric in CORE_METRICS:

                key = (
                    f"{unit_name}__"
                    f"{model_name}__"
                    f"{metric}"
                )

                arrays[key] = (
                    result["metrics"][model_name][metric]
                )

            arrays[
                f"{unit_name}__{model_name}__macro_auroc"
            ] = (
                result["macro_auroc"][model_name]
            )

    np.savez_compressed(
        OUTPUT_DIR / "bootstrap_distributions.npz",
        **arrays
    )

    # --------------------------------------------------------
    # Final display.
    # --------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "THREE MODEL POINT ESTIMATES"
    )

    print(
        "=" * 80
    )

    print(
        point_df.to_string(index=False)
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "PAIRED CLUSTER BOOTSTRAP RESULTS"
    )

    print(
        "=" * 80
    )

    columns = [
        "evaluation_unit",
        "comparison",
        "metric",
        "point_difference",
        "ci_95_low",
        "ci_95_high",
        "ci_95_excludes_zero",
        "bonferroni_ci_low",
        "bonferroni_ci_high",
        "bonferroni_ci_excludes_zero",
        "bootstrap_replicates"
    ]

    print(
        pairwise_df[columns].to_string(
            index=False
        )
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "ANALYSIS COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        "Output directory:",
        OUTPUT_DIR
    )

    print(
        "Point estimates:",
        OUTPUT_DIR / "three_model_point_estimates.csv"
    )

    print(
        "Paired comparison:",
        OUTPUT_DIR / "paired_cluster_bootstrap_comparisons.csv"
    )

    print(
        "Bootstrap distributions:",
        OUTPUT_DIR / "bootstrap_distributions.npz"
    )

    print(
        "Protocol audit:",
        OUTPUT_DIR / "alignment_and_protocol_audit.json"
    )

    print(
        "\nSource prediction files were not modified."
    )

    print(
        "No training or external-label-based model selection was performed."
    )

    print("=" * 80)


if __name__ == "__main__":

    main()
