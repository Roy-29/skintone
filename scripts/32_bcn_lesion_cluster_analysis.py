
from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

# =====================================================
# CONFIG
# =====================================================

ROOT = Path(r"D:\SkinLesionResearch")

META = ROOT / "splits" / "bcn_external_eval_7class.csv"

PRED_DIR = ROOT / "reports" / "corrected_bcn_external"

OUT = PRED_DIR / "lesion_cluster_analysis"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
C2I = {c: i for i, c in enumerate(CLASSES)}

MODELS = {
    "ResNet-50": "resnet50_bcn_predictions.csv",
    "EfficientNet-B0": "efficientnetb0_bcn_predictions.csv",
    "Swin-Tiny": "swintiny_bcn_predictions.csv",
}

N_BOOT = 1000
SEED = 20261104

METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "macro_auroc",
]


# =====================================================
# METRICS
# =====================================================

def calculate_metrics(y, pred, prob):

    return {
        "accuracy": accuracy_score(y, pred),

        "balanced_accuracy": balanced_accuracy_score(y, pred),

        "macro_f1": f1_score(
            y, pred,
            labels=np.arange(7),
            average="macro",
            zero_division=0,
        ),

        "macro_precision": precision_score(
            y, pred,
            labels=np.arange(7),
            average="macro",
            zero_division=0,
        ),

        "macro_recall": recall_score(
            y, pred,
            labels=np.arange(7),
            average="macro",
            zero_division=0,
        ),

        "macro_auroc": roc_auc_score(
            y,
            prob,
            labels=np.arange(7),
            multi_class="ovr",
            average="macro",
        ),
    }


# =====================================================
# CLASS-STRATIFIED LESION BOOTSTRAP
# =====================================================

def bootstrap_ci(y, pred, prob, groups, group_labels, rng, name):

    strata = {
        c: np.flatnonzero(group_labels == c)
        for c in range(7)
    }

    if any(len(v) == 0 for v in strata.values()):
        raise ValueError("A class has no lesion sampling units.")

    results = {m: [] for m in METRICS}

    for b in range(N_BOOT):

        sampled_groups = []

        # Sample lesion IDs within each diagnosis class.
        for c in range(7):

            ids = strata[c]

            sampled = rng.choice(
                ids,
                size=len(ids),
                replace=True,
            )

            sampled_groups.extend(sampled.tolist())

        # Every selected lesion contributes all of its image rows.
        rows = np.concatenate([
            groups[i] for i in sampled_groups
        ])

        values = calculate_metrics(
            y[rows],
            pred[rows],
            prob[rows],
        )

        for metric in METRICS:
            results[metric].append(values[metric])

        if (b + 1) % 250 == 0:
            print(f"{name}: bootstrap {b+1}/{N_BOOT}")

    ci = {}

    for metric, values in results.items():

        ci[f"{metric}_ci_low"] = float(
            np.percentile(values, 2.5)
        )

        ci[f"{metric}_ci_high"] = float(
            np.percentile(values, 97.5)
        )

    ci["bootstrap_replicates"] = N_BOOT

    ci["ci_method"] = (
        "95% percentile; class-stratified lesion-cluster bootstrap"
    )

    return ci


# =====================================================
# LOAD METADATA
# =====================================================

print("=" * 70)
print("BCN LESION-LEVEL STATISTICAL ANALYSIS")
print("=" * 70)

meta = pd.read_csv(META)

required = {
    "bcn_filename",
    "mapped_label",
    "lesion_id",
}

if not required.issubset(meta.columns):
    raise ValueError("Required metadata columns missing.")

meta = meta[
    ["bcn_filename", "mapped_label", "lesion_id"]
].copy()

meta["bcn_filename"] = meta["bcn_filename"].astype(str).str.strip()
meta["mapped_label"] = (
    meta["mapped_label"].astype(str).str.strip().str.lower()
)
meta["lesion_id"] = meta["lesion_id"].astype(str).str.strip()

if meta["bcn_filename"].duplicated().any():
    raise ValueError("Duplicate image filenames in metadata.")

if meta["lesion_id"].isin(["", "nan", "None"]).any():
    raise ValueError("Missing lesion IDs.")

if not set(meta["mapped_label"].unique()).issubset(C2I):
    raise ValueError("Unexpected diagnosis labels.")

label_check = meta.groupby("lesion_id")["mapped_label"].nunique()

if (label_check != 1).any():
    raise ValueError("Some lesion IDs have conflicting diagnosis labels.")

print("Images:", len(meta))
print("Unique lesions:", meta["lesion_id"].nunique())

rng = np.random.default_rng(SEED)

summary = []


# =====================================================
# ANALYZE MODELS
# =====================================================

for model_name, filename in MODELS.items():

    print("\n" + "=" * 70)
    print("MODEL:", model_name)

    pred_path = PRED_DIR / filename

    if not pred_path.exists():
        raise FileNotFoundError(pred_path)

    pred_df = pd.read_csv(pred_path)

    required_pred = {
        "bcn_filename",
        "true_label",
        "predicted_label",
    } | {f"prob_{c}" for c in CLASSES}

    if not required_pred.issubset(pred_df.columns):
        raise ValueError(
            f"Missing columns in {filename}"
        )

    pred_df["bcn_filename"] = (
        pred_df["bcn_filename"].astype(str).str.strip()
    )

    pred_df["true_label"] = (
        pred_df["true_label"].astype(str).str.lower().str.strip()
    )

    pred_df["predicted_label"] = (
        pred_df["predicted_label"].astype(str).str.lower().str.strip()
    )

    if pred_df["bcn_filename"].duplicated().any():
        raise ValueError("Duplicate filenames in predictions.")

    df = pred_df.merge(
        meta,
        on="bcn_filename",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if (df["_merge"] != "both").any() or len(df) != len(meta):
        raise ValueError("Prediction and metadata rows do not match.")

    if (df["true_label"] != df["mapped_label"]).any():
        raise ValueError("Prediction labels disagree with metadata.")

    df = df.drop(columns="_merge").reset_index(drop=True)

    prob = df[
        [f"prob_{c}" for c in CLASSES]
    ].to_numpy(dtype=float)

    if not np.isfinite(prob).all() or (prob < -1e-8).any():
        raise ValueError("Invalid probability values.")

    row_sums = prob.sum(axis=1)

    if (row_sums <= 0).any():
        raise ValueError("Invalid probability row.")

    prob = prob / row_sums[:, None]

    y = df["mapped_label"].map(C2I).to_numpy(dtype=int)

    pred = df["predicted_label"].map(C2I)

    if pred.isna().any():
        raise ValueError("Invalid predicted class.")

    pred = pred.to_numpy(dtype=int)

    if np.any(prob.argmax(axis=1) != pred):
        print("WARNING: Stored predictions differ from probability argmax.")

    # -------------------------------------------------
    # IMAGE-LEVEL METRICS + CLUSTER BOOTSTRAP
    # -------------------------------------------------

    image_metrics = calculate_metrics(y, pred, prob)

    image_groups = []
    image_group_labels = []

    for _, group in df.groupby("lesion_id", sort=False):

        image_groups.append(
            group.index.to_numpy(dtype=int)
        )

        image_group_labels.append(
            C2I[group["mapped_label"].iloc[0]]
        )

    image_group_labels = np.asarray(
        image_group_labels,
        dtype=int,
    )

    image_ci = bootstrap_ci(
        y,
        pred,
        prob,
        image_groups,
        image_group_labels,
        rng,
        f"{model_name} image-level",
    )

    summary.append({
        "model": model_name,
        "evaluation_unit": "image-level",
        "n_images": len(y),
        "n_lesions": len(image_groups),
        **image_metrics,
        **image_ci,
    })

    # -------------------------------------------------
    # LESION-LEVEL PROBABILITY AGGREGATION
    # -------------------------------------------------

    lesion_records = []

    for lesion_id, group in df.groupby("lesion_id", sort=False):

        labels = group["mapped_label"].unique()

        if len(labels) != 1:
            raise ValueError("Conflicting lesion labels.")

        mean_prob = group[
            [f"prob_{c}" for c in CLASSES]
        ].to_numpy(dtype=float).mean(axis=0)

        mean_prob = mean_prob / mean_prob.sum()

        record = {
            "lesion_id": lesion_id,
            "true_label": labels[0],
            "predicted_label": CLASSES[int(mean_prob.argmax())],
            "n_images": len(group),
        }

        for i, c in enumerate(CLASSES):
            record[f"prob_{c}"] = mean_prob[i]

        lesion_records.append(record)

    lesion_df = pd.DataFrame(lesion_records)

    prefix = model_name.lower().replace("-", "").replace(" ", "")

    lesion_df.to_csv(
        OUT / f"{prefix}_lesion_level_predictions.csv",
        index=False,
    )

    yl = lesion_df["true_label"].map(C2I).to_numpy(dtype=int)

    pl = lesion_df["predicted_label"].map(C2I).to_numpy(dtype=int)

    prob_l = lesion_df[
        [f"prob_{c}" for c in CLASSES]
    ].to_numpy(dtype=float)

    lesion_metrics = calculate_metrics(yl, pl, prob_l)

    # At lesion level, one row is one independent lesion unit.
    lesion_groups = [
        np.asarray([i], dtype=int)
        for i in range(len(lesion_df))
    ]

    lesion_ci = bootstrap_ci(
        yl,
        pl,
        prob_l,
        lesion_groups,
        yl,
        rng,
        f"{model_name} lesion-level",
    )

    summary.append({
        "model": model_name,
        "evaluation_unit": "lesion-level; mean probability",
        "n_images": len(y),
        "n_lesions": len(yl),
        **lesion_metrics,
        **lesion_ci,
    })

    # Save lesion-level class reports and confusion matrix.
    report = classification_report(
        yl,
        pl,
        labels=np.arange(7),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        OUT / f"{prefix}_lesion_classification_report.csv"
    )

    cm = confusion_matrix(
        yl,
        pl,
        labels=np.arange(7),
    )

    pd.DataFrame(
        cm,
        index=CLASSES,
        columns=CLASSES,
    ).to_csv(
        OUT / f"{prefix}_lesion_confusion_matrix.csv"
    )

    print("\nIMAGE-LEVEL METRICS")

    for m in METRICS:
        print(
            f"{m}: {image_metrics[m]:.4f} "
            f"(95% CI {image_ci[m+'_ci_low']:.4f} - "
            f"{image_ci[m+'_ci_high']:.4f})"
        )

    print("\nLESION-LEVEL METRICS")

    for m in METRICS:
        print(
            f"{m}: {lesion_metrics[m]:.4f} "
            f"(95% CI {lesion_ci[m+'_ci_low']:.4f} - "
            f"{lesion_ci[m+'_ci_high']:.4f})"
        )


# =====================================================
# SAVE SUMMARY AND PROTOCOL
# =====================================================

summary_df = pd.DataFrame(summary)

summary_path = (
    OUT / "bcn_lesion_cluster_and_aggregation_summary.csv"
)

summary_df.to_csv(summary_path, index=False)

protocol = {
    "dataset": "BCN20000 mapped seven-class external evaluation subset",
    "source_partition": "bcn_20k_train; not official BCN test",
    "bootstrap_replicates": N_BOOT,
    "seed": SEED,
    "confidence_interval": "95% percentile",
    "sampling": (
        "Class-stratified lesion-cluster bootstrap; all images belonging "
        "to each sampled lesion are retained."
    ),
    "lesion_aggregation": (
        "Arithmetic mean of image-level class probabilities per lesion."
    ),
    "external_labels_used_for_training_or_tuning": False,
}

(OUT / "analysis_protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8",
)

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)

print(summary_df.to_string(index=False))

print("\nSaved:", summary_path)
print("Output folder:", OUT)
