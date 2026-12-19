from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score
)


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

REPORT_DIR = ROOT / "reports" / "DDI"
FIG_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIG_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PREDICTION_PATH = (
    REPORT_DIR /
    "ddi_all_model_predictions.csv"
)

MAPPING_PATH = (
    REPORT_DIR /
    "ddi_strict_7class_eval.csv"
)

# Five classes with more usable support
COMMON_CLASSES = [
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

TONE_ORDER = [
    "Fitzpatrick I-II",
    "Fitzpatrick III-IV",
    "Fitzpatrick V-VI"
]

RANDOM_SEED = 20260929
N_BOOTSTRAP = 3000

rng = np.random.default_rng(
    RANDOM_SEED
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 78)
print("DDI SKIN-TONE STATISTICAL ANALYSIS")
print("=" * 78)

print(
    "\nLoading predictions:"
)

print(
    PREDICTION_PATH
)

pred = pd.read_csv(
    PREDICTION_PATH
)

print(
    "Prediction rows:",
    len(pred)
)

print(
    "\nLoading mapping:"
)

print(
    MAPPING_PATH
)

meta = pd.read_csv(
    MAPPING_PATH
)

print(
    "Mapped rows:",
    len(meta)
)


# ============================================================
# MERGE
# ============================================================

meta_keep = meta[
    [
        "DDI_file",
        "skin_tone_group",
        "ham_class"
    ]
].copy()

meta_keep = meta_keep.rename(
    columns={
        "ham_class": "true_class_meta"
    }
)

data = pred.merge(
    meta_keep,
    on="DDI_file",
    how="left"
)

# Use metadata truth label as authoritative
data["true_class"] = (
    data["true_class_meta"]
)

# Keep only common five classes
data = data[
    data["true_class"]
    .isin(COMMON_CLASSES)
].copy()

print(
    "\nCommon-class rows:",
    len(data)
)

print(
    "\nModels:"
)

print(
    data["model"]
    .value_counts()
)


# ============================================================
# VALIDATION
# ============================================================

missing_tones = data[
    data["skin_tone_group"].isna()
]

if len(missing_tones) > 0:

    raise ValueError(
        "Missing skin-tone group values found."
    )

unknown_models = data[
    data["model"].isna()
]

if len(unknown_models) > 0:

    raise ValueError(
        "Missing model names found."
    )


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def accuracy_metric(
    frame
):

    return accuracy_score(
        frame["true_class"],
        frame["pred_class"]
    )


def macro_f1_metric(
    frame
):

    return f1_score(
        frame["true_class"],
        frame["pred_class"],
        labels=COMMON_CLASSES,
        average="macro",
        zero_division=0
    )


def per_class_recall(
    frame,
    class_name
):

    subset = frame[
        frame["true_class"]
        == class_name
    ]

    if len(subset) == 0:

        return np.nan

    return (
        subset["pred_class"]
        == class_name
    ).mean()


def macro_recall_metric(
    frame
):

    recalls = []

    for cls in COMMON_CLASSES:

        r = per_class_recall(
            frame,
            cls
        )

        if not np.isnan(r):

            recalls.append(r)

    if len(recalls) == 0:

        return np.nan

    return float(
        np.mean(recalls)
    )


def bootstrap_metric(
    frame,
    metric_function,
    n_boot=N_BOOTSTRAP
):

    n = len(frame)

    values = np.empty(
        n_boot,
        dtype=float
    )

    indices = np.arange(n)

    for i in range(n_boot):

        sampled = rng.choice(
            indices,
            size=n,
            replace=True
        )

        sample = frame.iloc[
            sampled
        ]

        values[i] = (
            metric_function(
                sample
            )
        )

    values = values[
        np.isfinite(values)
    ]

    return {
        "mean": float(
            np.mean(values)
        ),
        "lower": float(
            np.percentile(
                values,
                2.5
            )
        ),
        "upper": float(
            np.percentile(
                values,
                97.5
            )
        )
    }


def bootstrap_difference(
    frame_a,
    frame_b,
    metric_function,
    n_boot=N_BOOTSTRAP
):

    n_a = len(frame_a)
    n_b = len(frame_b)

    differences = np.empty(
        n_boot,
        dtype=float
    )

    idx_a = np.arange(n_a)
    idx_b = np.arange(n_b)

    for i in range(n_boot):

        sample_a = frame_a.iloc[
            rng.choice(
                idx_a,
                size=n_a,
                replace=True
            )
        ]

        sample_b = frame_b.iloc[
            rng.choice(
                idx_b,
                size=n_b,
                replace=True
            )
        ]

        metric_a = (
            metric_function(
                sample_a
            )
        )

        metric_b = (
            metric_function(
                sample_b
            )
        )

        differences[i] = (
            metric_a - metric_b
        )

    differences = differences[
        np.isfinite(differences)
    ]

    return {
        "mean_difference":
            float(
                np.mean(differences)
            ),

        "lower":
            float(
                np.percentile(
                    differences,
                    2.5
                )
            ),

        "upper":
            float(
                np.percentile(
                    differences,
                    97.5
                )
            )
    }


# ============================================================
# 1. CLASS DISTRIBUTION BY SKIN TONE
# ============================================================

print("\n" + "=" * 78)
print("CLASS DISTRIBUTION BY SKIN TONE")
print("=" * 78)

class_tone_table = pd.crosstab(
    data["true_class"],
    data["skin_tone_group"]
)

class_tone_table = (
    class_tone_table
    .reindex(COMMON_CLASSES)
    .reindex(
        columns=TONE_ORDER
    )
    .fillna(0)
    .astype(int)
)

print(
    class_tone_table
)

class_tone_table.to_csv(
    REPORT_DIR /
    "ddi_common5_class_distribution_by_tone.csv"
)


# ============================================================
# CLASS PERCENTAGES WITHIN TONE
# ============================================================

class_tone_percent = (
    class_tone_table.div(
        class_tone_table.sum(
            axis=0
        ),
        axis=1
    ) * 100
)

class_tone_percent.to_csv(
    REPORT_DIR /
    "ddi_common5_class_percentage_by_tone.csv"
)


# ============================================================
# 2. PER-CLASS RECALL BY MODEL AND TONE
# ============================================================

recall_rows = []

for model_name in sorted(
    data["model"].unique()
):

    model_data = data[
        data["model"]
        == model_name
    ]

    for tone in TONE_ORDER:

        tone_data = model_data[
            model_data["skin_tone_group"]
            == tone
        ]

        for cls in COMMON_CLASSES:

            support = int(
                (
                    tone_data[
                        "true_class"
                    ]
                    == cls
                ).sum()
            )

            recall = per_class_recall(
                tone_data,
                cls
            )

            recall_rows.append({

                "model":
                    model_name,

                "skin_tone_group":
                    tone,

                "class":
                    cls,

                "support":
                    support,

                "recall":
                    recall
            })


recall_df = pd.DataFrame(
    recall_rows
)

recall_df.to_csv(
    REPORT_DIR /
    "ddi_common5_per_class_recall_by_tone.csv",
    index=False
)

print(
    "\nSaved per-class recall table."
)


# ============================================================
# 3. SUBGROUP METRICS + BOOTSTRAP CI
# ============================================================

subgroup_rows = []

for model_name in sorted(
    data["model"].unique()
):

    model_data = data[
        data["model"]
        == model_name
    ]

    for tone in TONE_ORDER:

        tone_data = model_data[
            model_data["skin_tone_group"]
            == tone
        ].reset_index(
            drop=True
        )

        if len(tone_data) == 0:

            continue

        acc_ci = bootstrap_metric(
            tone_data,
            accuracy_metric
        )

        f1_ci = bootstrap_metric(
            tone_data,
            macro_f1_metric
        )

        recall_ci = bootstrap_metric(
            tone_data,
            macro_recall_metric
        )

        subgroup_rows.append({

            "model":
                model_name,

            "skin_tone_group":
                tone,

            "n":
                len(tone_data),

            "accuracy":
                accuracy_score(
                    tone_data["true_class"],
                    tone_data["pred_class"]
                ),

            "accuracy_ci_lower":
                acc_ci["lower"],

            "accuracy_ci_upper":
                acc_ci["upper"],

            "macro_f1":
                macro_f1_metric(
                    tone_data
                ),

            "macro_f1_ci_lower":
                f1_ci["lower"],

            "macro_f1_ci_upper":
                f1_ci["upper"],

            "macro_recall":
                macro_recall_metric(
                    tone_data
                ),

            "macro_recall_ci_lower":
                recall_ci["lower"],

            "macro_recall_ci_upper":
                recall_ci["upper"]
        })


subgroup_df = pd.DataFrame(
    subgroup_rows
)

subgroup_df.to_csv(
    REPORT_DIR /
    "ddi_common5_skin_tone_bootstrap_ci.csv",
    index=False
)

print(
    "\n" + "=" * 78
)

print(
    "SUBGROUP METRICS WITH 95% CI"
)

print(
    "=" * 78
)

print(
    subgroup_df.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# ============================================================
# 4. PAIRWISE SKIN-TONE BOOTSTRAP GAPS
# ============================================================

pairwise_rows = []

comparisons = [

    (
        "Fitzpatrick V-VI",
        "Fitzpatrick I-II"
    ),

    (
        "Fitzpatrick V-VI",
        "Fitzpatrick III-IV"
    ),

    (
        "Fitzpatrick I-II",
        "Fitzpatrick III-IV"
    )
]


for model_name in sorted(
    data["model"].unique()
):

    model_data = data[
        data["model"]
        == model_name
    ]

    for tone_a, tone_b in comparisons:

        frame_a = model_data[
            model_data[
                "skin_tone_group"
            ]
            == tone_a
        ].reset_index(
            drop=True
        )

        frame_b = model_data[
            model_data[
                "skin_tone_group"
            ]
            == tone_b
        ].reset_index(
            drop=True
        )

        if (
            len(frame_a) == 0
            or len(frame_b) == 0
        ):

            continue

        for metric_name, metric_func in [

            (
                "accuracy",
                accuracy_metric
            ),

            (
                "macro_f1",
                macro_f1_metric
            ),

            (
                "macro_recall",
                macro_recall_metric
            )
        ]:

            result = bootstrap_difference(
                frame_a,
                frame_b,
                metric_func
            )

            pairwise_rows.append({

                "model":
                    model_name,

                "group_a":
                    tone_a,

                "group_b":
                    tone_b,

                "comparison":
                    f"{tone_a} - {tone_b}",

                "metric":
                    metric_name,

                "difference":
                    result[
                        "mean_difference"
                    ],

                "ci_lower":
                    result[
                        "lower"
                    ],

                "ci_upper":
                    result[
                        "upper"
                    ]
            })


pairwise_df = pd.DataFrame(
    pairwise_rows
)

pairwise_df.to_csv(
    REPORT_DIR /
    "ddi_common5_pairwise_skin_tone_bootstrap.csv",
    index=False
)

print(
    "\n" + "=" * 78
)

print(
    "PAIRWISE BOOTSTRAP GAPS"
)

print(
    "=" * 78
)

print(
    pairwise_df.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# ============================================================
# 5. CLASS-COMPOSITION-STANDARDIZED RECALL
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "CLASS-COMPOSITION STANDARDIZATION"
)

print(
    "=" * 78
)

# Pooled true-class distribution
pooled_counts = (
    data["true_class"]
    .value_counts()
    .reindex(
        COMMON_CLASSES
    )
    .fillna(0)
)

pooled_weights = (
    pooled_counts /
    pooled_counts.sum()
)

print(
    "\nPooled class weights:"
)

print(
    pooled_weights
)


standardized_rows = []

for model_name in sorted(
    data["model"].unique()
):

    model_data = data[
        data["model"]
        == model_name
    ]

    for tone in TONE_ORDER:

        tone_data = model_data[
            model_data[
                "skin_tone_group"
            ]
            == tone
        ]

        recalls = {}

        for cls in COMMON_CLASSES:

            recalls[cls] = (
                per_class_recall(
                    tone_data,
                    cls
                )
            )

        weighted_sum = 0.0
        total_weight = 0.0

        for cls in COMMON_CLASSES:

            r = recalls[cls]
            w = pooled_weights[cls]

            if not np.isnan(r):

                weighted_sum += (
                    r * w
                )

                total_weight += w

        standardized_recall = (
            weighted_sum /
            total_weight
            if total_weight > 0
            else np.nan
        )

        standardized_rows.append({

            "model":
                model_name,

            "skin_tone_group":
                tone,

            "standardized_recall":
                standardized_recall,

            **{
                f"recall_{cls}":
                    recalls[cls]
                for cls in COMMON_CLASSES
            }
        })


standardized_df = pd.DataFrame(
    standardized_rows
)

standardized_df.to_csv(
    REPORT_DIR /
    "ddi_common5_class_composition_standardized_recall.csv",
    index=False
)

print(
    standardized_df.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# ============================================================
# 6. STANDARDIZED RECALL GAPS
# ============================================================

standardized_gap_rows = []

for model_name in sorted(
    standardized_df["model"].unique()
):

    temp = standardized_df[
        standardized_df["model"]
        == model_name
    ]

    values = temp.set_index(
        "skin_tone_group"
    )["standardized_recall"]

    if all(
        tone in values.index
        for tone in TONE_ORDER
    ):

        standardized_gap_rows.append({

            "model":
                model_name,

            "I-II":
                values[
                    "Fitzpatrick I-II"
                ],

            "III-IV":
                values[
                    "Fitzpatrick III-IV"
                ],

            "V-VI":
                values[
                    "Fitzpatrick V-VI"
                ],

            "max_min_gap":
                values.max()
                - values.min()
        })


standardized_gap_df = pd.DataFrame(
    standardized_gap_rows
)

standardized_gap_df.to_csv(
    REPORT_DIR /
    "ddi_common5_standardized_recall_gaps.csv",
    index=False
)

print(
    "\nStandardized recall gaps:"
)

print(
    standardized_gap_df.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# ============================================================
# 7. HEATMAP: CLASS SUPPORT BY TONE
# ============================================================

plt.figure(
    figsize=(8, 6)
)

support_matrix = (
    class_tone_table
    .values
)

plt.imshow(
    support_matrix
)

plt.xticks(
    range(len(TONE_ORDER)),
    [
        "I-II",
        "III-IV",
        "V-VI"
    ]
)

plt.yticks(
    range(len(COMMON_CLASSES)),
    COMMON_CLASSES
)

plt.xlabel(
    "Fitzpatrick skin-tone group"
)

plt.ylabel(
    "Class"
)

plt.title(
    "DDI Common-5 Class Support by Skin Tone"
)

for i in range(
    support_matrix.shape[0]
):

    for j in range(
        support_matrix.shape[1]
    ):

        plt.text(
            j,
            i,
            str(
                support_matrix[i, j]
            ),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    FIG_DIR /
    "Figure_DDI_class_support_by_skin_tone.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 8. MACRO-F1 WITH 95% CI
# ============================================================

models = sorted(
    subgroup_df["model"].unique()
)

x = np.arange(
    len(TONE_ORDER)
)

width = 0.25

plt.figure(
    figsize=(11, 6)
)

for idx, model_name in enumerate(
    models
):

    temp = subgroup_df[
        subgroup_df["model"]
        == model_name
    ].set_index(
        "skin_tone_group"
    )

    means = []
    lower_err = []
    upper_err = []

    for tone in TONE_ORDER:

        row = temp.loc[tone]

        mean = row[
            "macro_f1"
        ]

        lower = row[
            "macro_f1_ci_lower"
        ]

        upper = row[
            "macro_f1_ci_upper"
        ]

        means.append(mean)

        lower_err.append(
            mean - lower
        )

        upper_err.append(
            upper - mean
        )

    yerr = np.array([
        lower_err,
        upper_err
    ])

    plt.errorbar(
        x + (
            idx - 1
        ) * width,
        means,
        yerr=yerr,
        fmt="o",
        capsize=4,
        label=model_name
    )


plt.xticks(
    x,
    [
        "Fitzpatrick I-II",
        "Fitzpatrick III-IV",
        "Fitzpatrick V-VI"
    ]
)

plt.ylabel(
    "Macro-F1"
)

plt.xlabel(
    "Skin-tone group"
)

plt.title(
    "DDI Common-5 Macro-F1 by Skin Tone\n"
    "with 95% Bootstrap Confidence Intervals"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    FIG_DIR /
    "Figure_DDI_common5_macroF1_bootstrap_CI.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 9. SAVE EXECUTION SUMMARY
# ============================================================

summary_lines = []

summary_lines.append(
    "DDI COMMON-5 STATISTICAL ANALYSIS"
)

summary_lines.append(
    "=" * 60
)

summary_lines.append(
    f"Total common-class rows: {len(data)}"
)

summary_lines.append(
    f"Models: {', '.join(sorted(data['model'].unique()))}"
)

summary_lines.append(
    f"Classes: {', '.join(COMMON_CLASSES)}"
)

summary_lines.append(
    f"Bootstrap iterations: {N_BOOTSTRAP}"
)

summary_lines.append(
    f"Random seed: {RANDOM_SEED}"
)

summary_lines.append(
    ""
)

summary_lines.append(
    "Skin-tone groups:"
)

for tone in TONE_ORDER:

    count = int(
        (
            data[
                "skin_tone_group"
            ]
            == tone
        ).sum()
    )

    summary_lines.append(
        f"  {tone}: {count}"
    )

summary_lines.append(
    ""
)

summary_lines.append(
    "Important interpretation note:"
)

summary_lines.append(
    "Subgroup differences are exploratory and "
    "should not be interpreted as causal evidence "
    "of skin-tone bias because class composition, "
    "sample size, and dataset/domain differences "
    "remain relevant."
)

summary_path = (
    REPORT_DIR /
    "DDI_STATISTICAL_ANALYSIS_SUMMARY.txt"
)

summary_path.write_text(
    "\n".join(summary_lines),
    encoding="utf-8"
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print(
    "\n" + "=" * 78
)

print(
    "FINAL STATISTICAL ANALYSIS COMPLETE"
)

print(
    "=" * 78
)

print(
    "\nImportant output files:"
)

print(
    "1.",
    REPORT_DIR /
    "ddi_common5_skin_tone_bootstrap_ci.csv"
)

print(
    "2.",
    REPORT_DIR /
    "ddi_common5_pairwise_skin_tone_bootstrap.csv"
)

print(
    "3.",
    REPORT_DIR /
    "ddi_common5_per_class_recall_by_tone.csv"
)

print(
    "4.",
    REPORT_DIR /
    "ddi_common5_class_distribution_by_tone.csv"
)

print(
    "5.",
    REPORT_DIR /
    "ddi_common5_class_composition_standardized_recall.csv"
)

print(
    "6.",
    FIG_DIR /
    "Figure_DDI_common5_macroF1_bootstrap_CI.png"
)

print(
    "7.",
    FIG_DIR /
    "Figure_DDI_class_support_by_skin_tone.png"
)

print(
    "\nAnalysis finished successfully."
)