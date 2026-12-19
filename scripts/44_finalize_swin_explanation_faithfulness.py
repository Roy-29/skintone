
# ============================================================
# 44_finalize_swin_explanation_faithfulness.py
#
# FINALIZE previously completed Deletion-Insertion experiment.
#
# IMPORTANT:
# The 42 case caches already contain all CAM/random curves.
# This script does NOT reload models or perform GPU inference.
#
# Corrected:
#   pandas merge validation = many_to_one
#
# Compatible with:
#   NumPy versions without np.trapz()
#
# ============================================================

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

OUTPUT_DIR = (
    ROOT / "reports" / "three_swin_faithfulness"
)

CACHE_DIR = OUTPUT_DIR / "case_cache"

SELECTION_FILE = (
    ROOT
    / "reports"
    / "three_swin_variants_explainability"
    / "explainability_sample_selection.csv"
)

N_STEPS = 10

N_RANDOM_ORDERS = 3

EXPECTED_CASES = 42

MODEL_NAMES = [
    "Baseline_Swin",
    "ClassBalanced_Swin",
    "CorrectedCE_Recovery",
]

LAYER_NAMES = [
    "stage3_14x14",
    "stage4_7x7",
]

CAM_METHODS = [
    "GradCAM",
    "LayerCAM",
    "Random",
]

CAM_METHODS_ONLY = [
    "GradCAM",
    "LayerCAM",
]

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. HELPERS
# ============================================================

def safe_filename(value):

    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(value)
    )[:160]


def filename_key(value):

    return (
        str(value)
        .replace("\\", "/")
        .strip()
        .split("/")[-1]
        .lower()
    )


def trapezoid_auc(y, x):
    """
    NumPy-version-independent trapezoidal integration.
    Works without np.trapz() or np.trapezoid().
    """

    y = np.asarray(
        y,
        dtype=np.float64
    )

    x = np.asarray(
        x,
        dtype=np.float64
    )

    if y.ndim != 1 or x.ndim != 1:

        raise ValueError(
            "x and y must be one-dimensional."
        )

    if len(x) != len(y):

        raise ValueError(
            "x and y must have equal lengths."
        )

    if len(x) < 2:

        raise ValueError(
            "At least two points are required."
        )

    if not np.isfinite(x).all():

        raise ValueError(
            "Non-finite x values."
        )

    if not np.isfinite(y).all():

        raise ValueError(
            "Non-finite y values."
        )

    dx = np.diff(x)

    if (dx < 0).any():

        raise ValueError(
            "x values must be ascending."
        )

    return float(
        np.sum(
            0.5 * (y[:-1] + y[1:]) * dx
        )
    )


def atomic_csv_save(df, destination):

    destination = Path(destination)

    temp_path = destination.with_name(
        destination.stem + ".tmp.csv"
    )

    df.to_csv(
        temp_path,
        index=False
    )

    temp_path.replace(
        destination
    )


# ============================================================
# 3. VERIFY INPUTS
# ============================================================

print("=" * 72)

print("FINALIZING SWIN EXPLANATION FAITHFULNESS")

print("=" * 72)

print("Output:", OUTPUT_DIR)

print("Cache:", CACHE_DIR)


if not CACHE_DIR.exists():

    raise FileNotFoundError(
        f"Case cache directory missing:\n{CACHE_DIR}"
    )


if not SELECTION_FILE.exists():

    raise FileNotFoundError(
        f"Selected case file missing:\n{SELECTION_FILE}"
    )


# ============================================================
# 4. LOAD EXPECTED CASE IDS
# ============================================================

print("\n[1] LOADING SELECTED CASES")

selection = pd.read_csv(
    SELECTION_FILE
)

required_selection_columns = [

    "image_key",

    "true_label",

    "lesion_id",

    "outcome_group",

]

missing = [

    col

    for col in required_selection_columns

    if col not in selection.columns

]

if missing:

    raise ValueError(
        f"Selection CSV missing columns: {missing}"
    )


def make_case_id(row):

    return safe_filename(

        f"{row['true_label']}_"

        f"{row['outcome_group']}_"

        f"{Path(filename_key(row['image_key'])).stem}"

    )


selection["case_id"] = (
    selection.apply(
        make_case_id,
        axis=1
    )
)


if selection["case_id"].duplicated().any():

    raise ValueError(
        "Duplicate case IDs in selection file."
    )


expected_case_ids = (
    selection["case_id"].tolist()
)


if len(expected_case_ids) != EXPECTED_CASES:

    raise ValueError(

        f"Expected {EXPECTED_CASES} cases, "

        f"found {len(expected_case_ids)}."

    )


print("Selected cases:", len(expected_case_ids))

print(
    "Unique selected lesions:",
    selection["lesion_id"].nunique()
)


# ============================================================
# 5. LOAD ALL COMPLETED CASE CACHES
# ============================================================

print("\n[2] VERIFYING CASE CACHES")

CURVE_KEYS = [

    "case_id",

    "lesion_id",

    "outcome_group",

    "model",

    "layer",

    "method",

    "random_repeat",

    "target_mode",

    "target_class",

]

REQUIRED_COLUMNS = CURVE_KEYS + [

    "curve_type",

    "step",

    "requested_fraction",

    "actual_fraction",

    "number_of_selected_patches",

    "target_probability",

    "cache_signature",

]


all_frames = []

missing_cases = []

cache_signatures = set()

for position, case_id in enumerate(
    expected_case_ids,
    start=1
):

    cache_path = (
        CACHE_DIR / f"{case_id}.csv"
    )

    if not cache_path.exists():

        missing_cases.append(
            case_id
        )

        continue

    df = pd.read_csv(
        cache_path
    )

    missing_columns = [

        col

        for col in REQUIRED_COLUMNS

        if col not in df.columns

    ]

    if missing_columns:

        raise ValueError(

            f"{case_id}: missing columns "

            f"{missing_columns}"

        )

    if df.empty:

        raise ValueError(
            f"Empty cache: {case_id}"
        )

    if set(df["case_id"].astype(str)) != {case_id}:

        raise ValueError(
            f"Case ID mismatch inside cache: {case_id}"
        )

    # Each case should contain:
    # 3 models x 2 layers x (2 CAM methods + 3 random orders)
    # x 2 curve types x 11 points = 660 rows.

    expected_rows = (
        len(MODEL_NAMES)
        * len(LAYER_NAMES)
        * (len(CAM_METHODS_ONLY) + N_RANDOM_ORDERS)
        * 2
        * (N_STEPS + 1)
    )

    if len(df) != expected_rows:

        raise ValueError(

            f"{case_id}: expected {expected_rows} rows, "

            f"found {len(df)}."

        )

    if not set(df["model"]).issubset(
        set(MODEL_NAMES)
    ):

        raise ValueError(
            f"Unknown model name in {case_id}"
        )

    if not set(df["layer"]).issubset(
        set(LAYER_NAMES)
    ):

        raise ValueError(
            f"Unknown layer name in {case_id}"
        )

    if not set(df["method"]).issubset(
        set(CAM_METHODS)
    ):

        raise ValueError(
            f"Unknown explanation method in {case_id}"
        )

    if set(df["curve_type"]) != {
        "deletion",
        "insertion"
    }:

        raise ValueError(
            f"Missing deletion/insertion curves: {case_id}"
        )

    if not np.isfinite(
        df["target_probability"].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            f"Invalid probability values in {case_id}"
        )

    if (
        df["target_probability"].min() < -1e-6
        or df["target_probability"].max() > 1.000001
    ):

        raise ValueError(
            f"Probability outside [0,1] in {case_id}"
        )

    cache_signatures.update(
        df["cache_signature"].astype(str).unique()
    )

    all_frames.append(
        df
    )

    print(
        f"Verified {position}/{EXPECTED_CASES}: "
        f"{case_id} | {len(df)} rows"
    )


if missing_cases:

    raise FileNotFoundError(

        "Missing case caches:\n"

        + "\n".join(missing_cases)

    )


if len(cache_signatures) != 1:

    raise ValueError(
        "Inconsistent cache signatures across cases."
    )


print("\nAll case caches verified.")

print(
    "Unique cache signature:",
    list(cache_signatures)[0][:16]
)


# ============================================================
# 6. MERGE CASE CURVES
# ============================================================

print("\n[3] MERGING ALL CURVE DATA")

curves_df = pd.concat(
    all_frames,
    ignore_index=True
)

print(
    "Total curve points:",
    len(curves_df)
)

expected_total_rows = (
    EXPECTED_CASES
    * expected_rows
)

if len(curves_df) != expected_total_rows:

    raise ValueError(
        f"Expected {expected_total_rows} total rows, "
        f"found {len(curves_df)}."
    )


# Check duplicate curve points.
curve_unique_keys = (
    CURVE_KEYS
    + [
        "curve_type",
        "step",
    ]
)

duplicates = curves_df.duplicated(
    subset=curve_unique_keys,
    keep=False
)

if duplicates.any():

    raise ValueError(
        f"Duplicate curve points found: "
        f"{int(duplicates.sum())}"
    )


atomic_csv_save(
    curves_df,
    OUTPUT_DIR / "faithfulness_curves.csv"
)


# ============================================================
# 7. CALCULATE PER-CURVE AUC
# ============================================================

print("\n[4] CALCULATING DELETION / INSERTION AUC")

auc_rows = []

group_columns = (
    CURVE_KEYS
    + ["curve_type"]
)

for group_key, group in curves_df.groupby(
    group_columns,
    dropna=False
):

    group = group.sort_values(
        "step"
    )

    x = group[
        "actual_fraction"
    ].to_numpy(
        dtype=np.float64
    )

    y = group[
        "target_probability"
    ].to_numpy(
        dtype=np.float64
    )

    if len(x) != N_STEPS + 1:

        raise ValueError(
            f"Incomplete curve: {group_key}"
        )

    if np.any(np.diff(x) < 0):

        raise ValueError(
            f"Unordered fractions: {group_key}"
        )

    auc = trapezoid_auc(
        y,
        x
    )

    record = dict(
        zip(
            group_columns,
            group_key
        )
    )

    record.update({

        "auc": auc,

        "start_probability": float(y[0]),

        "end_probability": float(y[-1]),

        "probability_change": float(
            y[-1] - y[0]
        ),

        "curve_points": len(y),

    })

    auc_rows.append(
        record
    )


auc_df = pd.DataFrame(
    auc_rows
)


atomic_csv_save(

    auc_df,

    OUTPUT_DIR / "faithfulness_auc_long.csv"

)


# ============================================================
# 8. CREATE PER-CASE METRICS
# ============================================================

print("\n[5] CREATING CASE-LEVEL METRICS")

case_metrics = (

    auc_df

    .pivot_table(

        index=CURVE_KEYS,

        columns="curve_type",

        values="auc",

        aggfunc="first",

    )

    .reset_index()

)

case_metrics.columns.name = None

case_metrics = case_metrics.rename(

    columns={

        "deletion": "deletion_auc",

        "insertion": "insertion_auc",

    }

)


required_auc_columns = [

    "deletion_auc",

    "insertion_auc",

]

for col in required_auc_columns:

    if col not in case_metrics.columns:

        raise RuntimeError(
            f"Missing AUC column: {col}"
        )


atomic_csv_save(

    case_metrics,

    OUTPUT_DIR / "faithfulness_case_metrics.csv"

)

print(
    "Case metric rows:",
    len(case_metrics)
)


# ============================================================
# 9. OVERALL FAITHFULNESS SUMMARY
# ============================================================

print("\n[6] CREATING FAITHFULNESS SUMMARY")

summary_df = (

    case_metrics

    .groupby(

        [

            "model",

            "layer",

            "method",

            "target_mode",

        ],

        dropna=False

    )

    .agg(

        n_cases=(

            "case_id",

            "nunique"

        ),

        mean_deletion_auc=(

            "deletion_auc",

            "mean"

        ),

        median_deletion_auc=(

            "deletion_auc",

            "median"

        ),

        sd_deletion_auc=(

            "deletion_auc",

            "std"

        ),

        mean_insertion_auc=(

            "insertion_auc",

            "mean"

        ),

        median_insertion_auc=(

            "insertion_auc",

            "median"

        ),

        sd_insertion_auc=(

            "insertion_auc",

            "std"

        ),

    )

    .reset_index()

)


atomic_csv_save(

    summary_df,

    OUTPUT_DIR / "faithfulness_summary.csv"

)

print(
    "Summary rows:",
    len(summary_df)
)


# ============================================================
# 10. RANDOM CONTROL REFERENCE
# ============================================================

print("\n[7] CREATING RANDOM CONTROL REFERENCE")

random_metrics = case_metrics[

    case_metrics["method"] == "Random"

].copy()


random_group_keys = [

    "case_id",

    "lesion_id",

    "outcome_group",

    "model",

    "layer",

    "target_mode",

    "target_class",

]


random_reference = (

    random_metrics

    .groupby(

        random_group_keys,

        dropna=False

    )

    .agg(

        random_deletion_auc=(

            "deletion_auc",

            "mean"

        ),

        random_insertion_auc=(

            "insertion_auc",

            "mean"

        ),

        random_deletion_sd=(

            "deletion_auc",

            "std"

        ),

        random_insertion_sd=(

            "insertion_auc",

            "std"

        ),

        random_repeats=(

            "random_repeat",

            "count"

        ),

    )

    .reset_index()

)


# Validate right-hand merge key uniqueness.
if random_reference.duplicated(
    subset=random_group_keys
).any():

    raise ValueError(
        "Random reference keys are not unique."
    )


if not (
    random_reference["random_repeats"] == N_RANDOM_ORDERS
).all():

    raise ValueError(
        "Some random-reference records do not contain "
        f"{N_RANDOM_ORDERS} repeats."
    )


# ============================================================
# 11. CORRECTED CAM-TO-RANDOM MERGE
# ============================================================

print("\n[8] MERGING CAM METRICS WITH RANDOM CONTROL")

cam_metrics = case_metrics[

    case_metrics["method"].isin(
        CAM_METHODS_ONLY
    )

].copy()


# IMPORTANT:
#
# Left table:
#   Two CAM rows per case/model/layer/target:
#     GradCAM
#     LayerCAM
#
# Right table:
#   One averaged random row per case/model/layer/target.
#
# Therefore the correct validation is:
#   many_to_one
#
# NOT one_to_one.

comparison_df = cam_metrics.merge(

    random_reference,

    on=random_group_keys,

    how="inner",

    validate="many_to_one"

)


if comparison_df.empty:

    raise RuntimeError(
        "CAM/random comparison produced zero rows."
    )


# Positive means CAM is better than random.
comparison_df[
    "deletion_auc_advantage_vs_random"
] = (

    comparison_df["random_deletion_auc"]

    -

    comparison_df["deletion_auc"]

)


comparison_df[
    "insertion_auc_advantage_vs_random"
] = (

    comparison_df["insertion_auc"]

    -

    comparison_df["random_insertion_auc"]

)


expected_comparison_rows = (

    EXPECTED_CASES

    * len(MODEL_NAMES)

    * len(LAYER_NAMES)

    * len(CAM_METHODS_ONLY)

)


if len(comparison_df) != expected_comparison_rows:

    raise ValueError(

        f"Expected {expected_comparison_rows} comparison rows, "

        f"found {len(comparison_df)}."

    )


print(
    "CAM/random comparison rows:",
    len(comparison_df)
)


atomic_csv_save(

    comparison_df,

    OUTPUT_DIR / "faithfulness_vs_random_per_case.csv"

)


# ============================================================
# 12. RANDOM CONTROL SUMMARY
# ============================================================

print("\n[9] CREATING RANDOM COMPARISON SUMMARY")

random_comparison_summary = (

    comparison_df

    .groupby(

        [

            "model",

            "layer",

            "method",

            "target_mode",

        ],

        dropna=False

    )

    .agg(

        n_cases=(

            "case_id",

            "nunique"

        ),

        mean_deletion_advantage=(

            "deletion_auc_advantage_vs_random",

            "mean"

        ),

        median_deletion_advantage=(

            "deletion_auc_advantage_vs_random",

            "median"

        ),

        mean_insertion_advantage=(

            "insertion_auc_advantage_vs_random",

            "mean"

        ),

        median_insertion_advantage=(

            "insertion_auc_advantage_vs_random",

            "median"

        ),

        proportion_better_deletion=(

            "deletion_auc_advantage_vs_random",

            lambda x: float(
                np.mean(x > 0)
            )

        ),

        proportion_better_insertion=(

            "insertion_auc_advantage_vs_random",

            lambda x: float(
                np.mean(x > 0)
            )

        ),

    )

    .reset_index()

)


atomic_csv_save(

    random_comparison_summary,

    OUTPUT_DIR / "faithfulness_vs_random_summary.csv"

)


# ============================================================
# 13. MEAN DELETION / INSERTION CURVES
# ============================================================

print("\n[10] CALCULATING MEAN CURVES")

mean_curves = (

    curves_df

    .groupby(

        [

            "model",

            "layer",

            "method",

            "target_mode",

            "curve_type",

            "step",

        ],

        dropna=False

    )

    .agg(

        mean_actual_fraction=(

            "actual_fraction",

            "mean"

        ),

        mean_probability=(

            "target_probability",

            "mean"

        ),

        sd_probability=(

            "target_probability",

            "std"

        ),

        number_of_observations=(

            "target_probability",

            "count"

        ),

    )

    .reset_index()

)


atomic_csv_save(

    mean_curves,

    OUTPUT_DIR / "faithfulness_mean_curves.csv"

)


# ============================================================
# 14. PLOT DELETION / INSERTION CURVES
# ============================================================

print("\n[11] GENERATING CURVE PLOTS")

for layer_name in [

    "stage3_14x14",

    "stage4_7x7",

]:

    for curve_type in [

        "deletion",

        "insertion",

    ]:

        fig, ax = plt.subplots(
            figsize=(12, 7)
        )

        for model_name in MODEL_NAMES:

            for method in [

                "GradCAM",

                "LayerCAM",

                "Random",

            ]:

                subset = mean_curves[

                    (mean_curves["model"] == model_name)

                    &

                    (mean_curves["layer"] == layer_name)

                    &

                    (mean_curves["method"] == method)

                    &

                    (mean_curves["curve_type"] == curve_type)

                    &

                    (mean_curves["target_mode"] == "predicted")

                ].sort_values(
                    "step"
                )

                if subset.empty:

                    continue

                ax.plot(

                    subset["mean_actual_fraction"],

                    subset["mean_probability"],

                    marker="o",

                    linewidth=1.5,

                    label=f"{model_name} | {method}",

                )

        ax.set_xlabel(
            "Fraction of feature-grid patches perturbed"
        )

        ax.set_ylabel(
            "Predicted-class probability"
        )

        ax.set_xlim(0, 1)

        ax.set_ylim(0, 1)

        ax.set_title(
            f"{curve_type.title()} Curve - {layer_name}"
        )

        ax.grid(alpha=0.25)

        ax.legend(fontsize=8)

        fig.tight_layout()

        fig.savefig(

            OUTPUT_DIR / (
                f"{curve_type}_curve_{layer_name}.png"
            ),

            dpi=220,

            bbox_inches="tight"

        )

        plt.close(fig)


# ============================================================
# 15. AUC SUMMARY PLOTS
# ============================================================

print("\n[12] GENERATING AUC PLOTS")

for layer_name in [

    "stage3_14x14",

    "stage4_7x7",

]:

    for auc_column, plot_title, filename in [

        (
            "deletion_auc",
            "Deletion AUC (lower is better)",
            "deletion_auc_summary"
        ),

        (
            "insertion_auc",
            "Insertion AUC (higher is better)",
            "insertion_auc_summary"
        ),

    ]:

        subset = case_metrics[

            (case_metrics["layer"] == layer_name)

            &

            (case_metrics["target_mode"] == "predicted")

        ]

        pivot = subset.pivot_table(

            index=["model", "method"],

            values=auc_column,

            aggfunc="mean"

        )

        fig, ax = plt.subplots(
            figsize=(12, 7)
        )

        pivot.plot(
            kind="bar",
            ax=ax
        )

        ax.set_ylabel(
            plot_title
        )

        ax.set_title(
            f"{plot_title} | {layer_name}"
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        ax.legend(
            title="Model"
        )

        plt.xticks(
            rotation=35,
            ha="right"
        )

        fig.tight_layout()

        fig.savefig(

            OUTPUT_DIR / (
                f"{filename}_{layer_name}.png"
            ),

            dpi=220,

            bbox_inches="tight"

        )

        plt.close(fig)


# ============================================================
# 16. ENDPOINT SUMMARY
# ============================================================

print("\n[13] CREATING ENDPOINT SUMMARY")

endpoint_df = (

    auc_df

    .groupby(

        [

            "model",

            "layer",

            "method",

            "target_mode",

            "curve_type",

        ],

        dropna=False

    )

    .agg(

        mean_start_probability=(

            "start_probability",

            "mean"

        ),

        mean_end_probability=(

            "end_probability",

            "mean"

        ),

        sd_start_probability=(

            "start_probability",

            "std"

        ),

        sd_end_probability=(

            "end_probability",

            "std"

        ),

        number_of_curves=(

            "case_id",

            "nunique"

        ),

    )

    .reset_index()

)


atomic_csv_save(

    endpoint_df,

    OUTPUT_DIR / "faithfulness_endpoint_summary.csv"

)


# ============================================================
# 17. PROTOCOL AUDIT
# ============================================================

print("\n[14] WRITING AUDIT")

audit = {

    "experiment": (
        "Deletion-insertion explanation faithfulness analysis"
    ),

    "processing_mode": (
        "Cache-only finalization; no GPU inference repeated"
    ),

    "number_of_selected_cases": int(
        len(expected_case_ids)
    ),

    "number_of_curve_points": int(
        len(curves_df)
    ),

    "models": MODEL_NAMES,

    "feature_layers": [

        "stage3_14x14",

        "stage4_7x7",

    ],

    "methods": [

        "GradCAM",

        "LayerCAM",

        "Random",

    ],

    "random_control_repeats": N_RANDOM_ORDERS,

    "perturbation_steps": N_STEPS,

    "integration": (
        "Manual NumPy-compatible trapezoidal integration"
    ),

    "merge_validation": (
        "many_to_one: two CAM rows join to one averaged random row"
    ),

    "primary_target": "predicted class",

    "limitations": [

        "Results depend on the Gaussian-blurred baseline.",

        "Perturbations operate on feature-grid patches.",

        "Feature grids have different spatial granularity.",

        "Masking can introduce distribution shifts and boundary artefacts.",

        "The 42 cases are illustrative selected examples.",

        "Results are descriptive, not population-level confirmatory inference.",

        "Deletion/insertion AUC is not clinical localization accuracy.",

        "No lesion segmentation masks were used.",

        "The BCN subset is not the official BCN20000 test set.",

    ],

}


with open(

    OUTPUT_DIR / "faithfulness_protocol_audit.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        audit,
        file,
        indent=2
    )


# ============================================================
# 18. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("FAITHFULNESS ANALYSIS FINALIZATION COMPLETE")

print("=" * 72)

print("Verified cases:", len(expected_case_ids))

print("Total curve points:", len(curves_df))

print("Per-case AUC rows:", len(auc_df))

print("Per-case metric rows:", len(case_metrics))

print("CAM versus random rows:", len(comparison_df))

print("Summary rows:", len(summary_df))

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):

    if file.is_file():

        print("-", file.name)

print("\nOriginal case caches were not modified.")

print("No model loading, inference, or training performed.")

print("=" * 72)
