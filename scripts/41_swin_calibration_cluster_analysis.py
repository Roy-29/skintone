
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

METADATA = ROOT / "splits" / "bcn_external_eval_7class.csv"

PREDICTIONS = {
    "Baseline_Swin":
        ROOT / "reports/corrected_bcn_external/swintiny_bcn_predictions.csv",

    "ClassBalanced_Swin":
        ROOT / "reports/classbalanced_swin_evaluation/external_bcn/predictions.csv",

    "CorrectedCE_Recovery":
        ROOT / "reports/corrected_ce_swin_recovery_evaluation/external_bcn_subset/predictions.csv",
}

OUTPUT = ROOT / "reports/three_swin_variants_calibration"

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
PROB_COLS = [f"prob_{c}" for c in CLASSES]

N_BINS = 15
N_BOOTSTRAP = 5000
SEED = 20261106
EPS = 1e-12

OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def filename_key(value):
    return str(value).replace("\\", "/").strip().split("/")[-1].lower()


def normalize_label(value):
    if pd.isna(value):
        return ""

    if isinstance(value, (int, np.integer, float, np.floating)):
        idx = int(value)
        if 0 <= idx < len(CLASSES):
            return CLASSES[idx]

    value = str(value).strip().lower()

    if value.endswith(".0") and value[:-2].isdigit():
        idx = int(value[:-2])
        if 0 <= idx < len(CLASSES):
            return CLASSES[idx]

    return value


def find_col(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Required column not found: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


# ============================================================
# LOAD METADATA
# ============================================================

print("\n[1] LOADING BCN METADATA")

meta = pd.read_csv(METADATA)

filename_col = find_col(
    meta, ["bcn_filename", "image_identifier", "filename", "image_id"]
)

label_col = find_col(
    meta, ["mapped_label", "true_label", "label", "diagnosis"]
)

if "lesion_id" not in meta.columns:
    raise ValueError("Metadata does not contain lesion_id.")

if meta["lesion_id"].isna().any():
    raise ValueError("Missing lesion_id detected.")

meta["image_key"] = meta[filename_col].map(filename_key)
meta["true_label"] = meta[label_col].map(normalize_label)
meta["lesion_id"] = meta["lesion_id"].astype(str).str.strip()

if meta["image_key"].duplicated().any():
    raise ValueError("Duplicate image filenames in metadata.")

if meta["lesion_id"].eq("").any():
    raise ValueError("Blank lesion IDs detected.")

unknown = set(meta["true_label"]) - set(CLASSES)
if unknown:
    raise ValueError(f"Unknown classes: {unknown}")

y_image = np.array(
    [CLASSES.index(x) for x in meta["true_label"]],
    dtype=np.int64
)

print("Images:", len(meta))
print("Unique lesions:", meta["lesion_id"].nunique())


# ============================================================
# LOAD AND ALIGN MODEL PREDICTIONS
# ============================================================

print("\n[2] LOADING MODEL PREDICTIONS")

model_probabilities = {}

for model, path in PREDICTIONS.items():

    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")

    pred = pd.read_csv(path)

    fname_col = find_col(
        pred,
        ["bcn_filename", "image_identifier", "image_id",
         "filename", "file_name"]
    )

    missing_probs = [c for c in PROB_COLS if c not in pred.columns]
    if missing_probs:
        raise ValueError(f"{model}: missing probability columns {missing_probs}")

    pred["image_key"] = pred[fname_col].map(filename_key)

    if pred["image_key"].duplicated().any():
        raise ValueError(f"{model}: duplicate prediction filenames.")

    meta_keys = set(meta["image_key"])
    pred_keys = set(pred["image_key"])

    if meta_keys != pred_keys:
        raise ValueError(
            f"{model}: filename alignment failed. "
            f"Missing={len(meta_keys-pred_keys)}, "
            f"Extra={len(pred_keys-meta_keys)}"
        )

    pred = (
        pred.set_index("image_key")
        .loc[meta["image_key"].tolist()]
        .reset_index()
    )

    probs = pred[PROB_COLS].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isfinite(probs).all():
        raise ValueError(f"{model}: invalid probabilities.")

    if (probs < -1e-8).any():
        raise ValueError(f"{model}: negative probabilities.")

    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3, rtol=1e-3):
        raise ValueError(f"{model}: probabilities do not sum to 1.")

    # Validate stored true labels if present.
    true_col = next(
        (c for c in ["true_label", "true_class", "mapped_label"]
         if c in pred.columns),
        None
    )

    if true_col:
        stored = pred[true_col].map(normalize_label).to_numpy()
        if not np.array_equal(stored, meta["true_label"].to_numpy()):
            raise ValueError(f"{model}: true-label mismatch.")

    elif "true_label_index" in pred.columns:
        stored = pred["true_label_index"].map(normalize_label).to_numpy()
        if not np.array_equal(stored, meta["true_label"].to_numpy()):
            raise ValueError(f"{model}: true-label-index mismatch.")

    # Validate prediction labels against probability argmax.
    predicted_col = next(
        (c for c in ["predicted_label", "predicted_class"]
         if c in pred.columns),
        None
    )

    if predicted_col:
        stored = pred[predicted_col].map(normalize_label).to_numpy()
        computed = np.array(CLASSES)[probs.argmax(axis=1)]

        if not np.array_equal(stored, computed):
            raise ValueError(f"{model}: prediction/argmax mismatch.")

    model_probabilities[model] = probs

    print(f"Verified {model}: {len(probs)} images")


# ============================================================
# LESION CLUSTER INDEX
# ============================================================

print("\n[3] BUILDING LESION CLUSTERS")

cluster_table = (
    meta[["lesion_id", "true_label"]]
    .drop_duplicates()
    .sort_values("lesion_id")
    .reset_index(drop=True)
)

label_counts = meta.groupby("lesion_id")["true_label"].nunique()

if (label_counts > 1).any():
    raise ValueError("A lesion has multiple diagnostic labels.")

lesion_ids = cluster_table["lesion_id"].tolist()

cluster_map = {
    lesion_id: i
    for i, lesion_id in enumerate(lesion_ids)
}

image_to_cluster = (
    meta["lesion_id"].map(cluster_map).to_numpy(dtype=np.int64)
)

n_clusters = len(lesion_ids)

y_lesion = np.array(
    [CLASSES.index(x) for x in cluster_table["true_label"]],
    dtype=np.int64
)

print("Unique lesion clusters:", n_clusters)


# ============================================================
# LESION-LEVEL PROBABILITY AGGREGATION
# ============================================================

lesion_probabilities = {}

for model, p in model_probabilities.items():

    sums = np.zeros((n_clusters, len(CLASSES)))

    np.add.at(sums, image_to_cluster, p)

    counts = np.bincount(
        image_to_cluster,
        minlength=n_clusters
    )

    if (counts == 0).any():
        raise ValueError("Empty lesion cluster detected.")

    lesion_probabilities[model] = sums / counts[:, None]


# ============================================================
# CALIBRATION METRICS
# ============================================================

def binary_ece(prob, target, weights, bins=N_BINS):

    edges = np.linspace(0, 1, bins + 1)

    bin_ids = np.clip(
        np.searchsorted(edges, prob, side="right") - 1,
        0, bins - 1
    )

    total = weights.sum()

    if total <= 0:
        return np.nan

    result = 0.0

    for b in range(bins):

        mask = bin_ids == b
        count = weights[mask].sum()

        if count == 0:
            continue

        mean_prob = np.sum(weights[mask] * prob[mask]) / count
        observed = np.sum(weights[mask] * target[mask]) / count

        result += (count / total) * abs(observed - mean_prob)

    return float(result)


def calculate_metrics(y, p, weights=None):

    if weights is None:
        weights = np.ones(len(y), dtype=float)

    total = weights.sum()

    confidence = p.max(axis=1)

    correct = (
        p.argmax(axis=1) == y
    ).astype(float)

    top_ece = binary_ece(
        confidence, correct, weights
    )

    class_eces = []

    for k in range(len(CLASSES)):

        target = (y == k).astype(float)

        value = binary_ece(
            p[:, k], target, weights
        )

        class_eces.append(value)

    classwise_ece = np.mean(class_eces)

    one_hot = np.eye(len(CLASSES))[y]

    row_brier = np.sum(
        (p - one_hot) ** 2,
        axis=1
    )

    brier = np.sum(weights * row_brier) / total

    true_prob = p[np.arange(len(y)), y]

    row_nll = -np.log(
        np.clip(true_prob, EPS, 1.0)
    )

    nll = np.sum(weights * row_nll) / total

    return {
        "top_label_ece_15": float(top_ece),
        "classwise_ece_15": float(classwise_ece),
        "brier_score": float(brier),
        "nll": float(nll)
    }


# ============================================================
# RELIABILITY BINS
# ============================================================

def make_reliability_rows(unit, model, y, p):

    rows = []

    edges = np.linspace(0, 1, N_BINS + 1)

    # Top-label reliability
    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(float)

    ids = np.clip(
        np.searchsorted(edges, confidence, side="right") - 1,
        0, N_BINS - 1
    )

    for b in range(N_BINS):

        mask = ids == b

        if not mask.any():
            continue

        rows.append({
            "evaluation_unit": unit,
            "model": model,
            "calibration_type": "top_label",
            "class": "all",
            "bin": b + 1,
            "count": int(mask.sum()),
            "mean_probability": float(confidence[mask].mean()),
            "observed_frequency": float(correct[mask].mean())
        })

    # One-vs-rest calibration
    for k, label in enumerate(CLASSES):

        prob = p[:, k]
        target = (y == k).astype(float)

        ids = np.clip(
            np.searchsorted(edges, prob, side="right") - 1,
            0, N_BINS - 1
        )

        for b in range(N_BINS):

            mask = ids == b

            if not mask.any():
                continue

            rows.append({
                "evaluation_unit": unit,
                "model": model,
                "calibration_type": "one_vs_rest",
                "class": label,
                "bin": b + 1,
                "count": int(mask.sum()),
                "mean_probability": float(prob[mask].mean()),
                "observed_frequency": float(target[mask].mean())
            })

    return rows


# ============================================================
# PAIRED STRATIFIED LESION-CLUSTER BOOTSTRAP
# ============================================================

def sample_cluster_weights(rng, unit_to_cluster):

    multiplicity = np.zeros(n_clusters, dtype=int)

    for k in range(len(CLASSES)):

        eligible = np.flatnonzero(y_lesion == k)

        if len(eligible) == 0:
            continue

        sampled = rng.choice(
            eligible,
            size=len(eligible),
            replace=True
        )

        multiplicity += np.bincount(
            sampled,
            minlength=n_clusters
        )

    return multiplicity[unit_to_cluster]


def run_bootstrap(unit, y, probs_by_model, unit_to_cluster, rng):

    metrics = [
        "top_label_ece_15",
        "classwise_ece_15",
        "brier_score",
        "nll"
    ]

    results = {
        model: {
            metric: np.empty(N_BOOTSTRAP)
            for metric in metrics
        }
        for model in probs_by_model
    }

    start = time.time()

    for r in range(N_BOOTSTRAP):

        # Identical sampled clusters across all models.
        weights = sample_cluster_weights(
            rng, unit_to_cluster
        )

        for model, p in probs_by_model.items():

            scores = calculate_metrics(y, p, weights)

            for metric in metrics:
                results[model][metric][r] = scores[metric]

        if (r + 1) % 500 == 0:
            elapsed = (time.time() - start) / 60
            print(
                f"{unit}: {r+1}/{N_BOOTSTRAP} "
                f"| {elapsed:.1f} min"
            )

    return results


def confidence_interval(values, confidence=0.95):

    alpha = 1 - confidence

    low, high = np.quantile(
        values,
        [alpha / 2, 1 - alpha / 2]
    )

    return float(low), float(high)


# ============================================================
# IMAGE-LEVEL AND LESION-LEVEL ANALYSIS
# ============================================================

print("\n[4] POINT ESTIMATES")

evaluation_data = {
    "image": (
        y_image,
        model_probabilities,
        image_to_cluster
    ),

    "lesion": (
        y_lesion,
        lesion_probabilities,
        np.arange(n_clusters)
    )
}

point_rows = []
reliability_rows = []
bootstrap_results = {}

rng = np.random.default_rng(SEED)

for unit, (y, probability_dict, unit_to_cluster) in evaluation_data.items():

    for model, p in probability_dict.items():

        scores = calculate_metrics(y, p)

        point_rows.append({
            "evaluation_unit": unit,
            "model": model,
            "n_observations": len(y),
            "n_lesion_clusters": n_clusters,
            **scores
        })

        reliability_rows.extend(
            make_reliability_rows(unit, model, y, p)
        )

        print(
            f"{unit} | {model} | "
            f"ECE={scores['top_label_ece_15']:.5f} | "
            f"Classwise ECE={scores['classwise_ece_15']:.5f} | "
            f"Brier={scores['brier_score']:.5f} | "
            f"NLL={scores['nll']:.5f}"
        )

    print(f"\n[5] {unit.upper()}-LEVEL BOOTSTRAP")

    bootstrap_results[unit] = run_bootstrap(
        unit,
        y,
        probability_dict,
        unit_to_cluster,
        rng
    )


# ============================================================
# MODEL CONFIDENCE INTERVALS
# ============================================================

point_df = pd.DataFrame(point_rows)

metrics = [
    "top_label_ece_15",
    "classwise_ece_15",
    "brier_score",
    "nll"
]

ci_rows = []
bootstrap_arrays = {}

for unit, model_results in bootstrap_results.items():

    for model, metric_results in model_results.items():

        for metric, values in metric_results.items():

            low, high = confidence_interval(values)

            point = float(
                point_df.loc[
                    (point_df.evaluation_unit == unit) &
                    (point_df.model == model),
                    metric
                ].iloc[0]
            )

            ci_rows.append({
                "evaluation_unit": unit,
                "model": model,
                "metric": metric,
                "point_estimate": point,
                "ci_95_low": low,
                "ci_95_high": high
            })

            bootstrap_arrays[
                f"{unit}_{model}_{metric}"
            ] = values


# ============================================================
# PAIRED MODEL COMPARISONS
# ============================================================

models = list(PREDICTIONS.keys())

pairs = [
    (models[0], models[1]),
    (models[0], models[2]),
    (models[1], models[2])
]

adjusted_confidence = 1 - 0.05 / 3

comparison_rows = []

for unit, model_results in bootstrap_results.items():

    for model_a, model_b in pairs:

        for metric in metrics:

            diff = (
                model_results[model_a][metric] -
                model_results[model_b][metric]
            )

            point_a = float(
                point_df.loc[
                    (point_df.evaluation_unit == unit) &
                    (point_df.model == model_a),
                    metric
                ].iloc[0]
            )

            point_b = float(
                point_df.loc[
                    (point_df.evaluation_unit == unit) &
                    (point_df.model == model_b),
                    metric
                ].iloc[0]
            )

            low95, high95 = confidence_interval(diff, 0.95)

            low_adj, high_adj = confidence_interval(
                diff, adjusted_confidence
            )

            comparison_rows.append({
                "evaluation_unit": unit,
                "comparison": f"{model_a} minus {model_b}",
                "metric": metric,
                "point_difference": point_a - point_b,
                "ci_95_low": low95,
                "ci_95_high": high95,
                "ci_95_excludes_zero": (
                    low95 > 0 or high95 < 0
                ),
                "bonferroni_ci_low": low_adj,
                "bonferroni_ci_high": high_adj,
                "bonferroni_ci_excludes_zero": (
                    low_adj > 0 or high_adj < 0
                )
            })

            bootstrap_arrays[
                f"{unit}_{model_a}_minus_{model_b}_{metric}"
            ] = diff


# ============================================================
# SAVE CSV OUTPUTS
# ============================================================

print("\n[6] SAVING RESULTS")

point_df.to_csv(
    OUTPUT / "calibration_point_estimates.csv",
    index=False
)

pd.DataFrame(ci_rows).to_csv(
    OUTPUT / "calibration_cluster_bootstrap_cis.csv",
    index=False
)

pd.DataFrame(comparison_rows).to_csv(
    OUTPUT / "paired_calibration_cluster_bootstrap_comparisons.csv",
    index=False
)

pd.DataFrame(reliability_rows).to_csv(
    OUTPUT / "calibration_reliability_bins.csv",
    index=False
)

np.savez_compressed(
    OUTPUT / "calibration_bootstrap_distributions.npz",
    **bootstrap_arrays
)


# ============================================================
# RELIABILITY DIAGRAMS
# ============================================================

reliability_df = pd.DataFrame(reliability_rows)

for unit in ["image", "lesion"]:

    subset = reliability_df[
        (reliability_df.evaluation_unit == unit) &
        (reliability_df.calibration_type == "top_label")
    ]

    fig, ax = plt.subplots(figsize=(7.5, 6))

    ax.plot(
        [0, 1], [0, 1],
        "--",
        label="Perfect calibration"
    )

    for model in models:

        rows = subset[
            subset.model == model
        ].sort_values("bin")

        if len(rows):

            ax.plot(
                rows["mean_probability"],
                rows["observed_frequency"],
                marker="o",
                label=model
            )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Observed accuracy")

    ax.set_title(
        f"Top-label Reliability Diagram — {unit.title()} Level"
    )

    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"reliability_diagram_{unit}_level.png",
        dpi=220
    )

    plt.close(fig)


# ============================================================
# PROTOCOL AUDIT
# ============================================================

audit = {
    "analysis": "raw_probability_calibration",
    "images": int(len(meta)),
    "unique_lesions": int(n_clusters),
    "classes": CLASSES,
    "ece_bins": N_BINS,
    "bootstrap_replicates": N_BOOTSTRAP,
    "random_seed": SEED,
    "bootstrap_unit": "class-stratified lesion_id clusters",
    "probability_aggregation": (
        "Mean class probabilities per lesion for lesion-level analysis"
    ),
    "calibration_fitting": False,
    "bcn_label_based_model_selection": False,
    "metrics": metrics,
    "note": (
        "No temperature scaling or other calibrator was fitted on BCN labels. "
        "Lesion-level results represent mean-probability aggregation, "
        "not a separately trained lesion classifier."
    )
}

with open(
    OUTPUT / "calibration_protocol_audit.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(audit, f, indent=2)


# ============================================================
# FINISHED
# ============================================================

print("\n" + "=" * 70)
print("CALIBRATION ANALYSIS COMPLETE")
print("=" * 70)

print("Output directory:", OUTPUT)

print("\nGenerated files:")

for file in sorted(OUTPUT.iterdir()):
    print("-", file.name)

print("\nSource prediction files were not modified.")
