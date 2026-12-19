from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

from scipy.stats import binomtest


# =========================================================
# PATH
# =========================================================

REPORT_DIR = Path(
    r"D:\SkinLesionResearch\reports"
)

RESNET_FILE = (
    REPORT_DIR /
    "resnet50_test_predictions.csv"
)

EFFICIENTNET_FILE = (
    REPORT_DIR /
    "efficientnet_b0_test_predictions.csv"
)

SWIN_FILE = (
    REPORT_DIR /
    "swin_t_test_predictions.csv"
)


# =========================================================
# CONFIG
# =========================================================

BOOTSTRAP_ITERATIONS = 1000
RANDOM_SEED = 42

rng = np.random.default_rng(
    RANDOM_SEED
)


# =========================================================
# LOAD
# =========================================================

print("=" * 80)
print("MODEL COMPARISON")
print("=" * 80)


resnet = pd.read_csv(
    RESNET_FILE
)

efficientnet = pd.read_csv(
    EFFICIENTNET_FILE
)

swin = pd.read_csv(
    SWIN_FILE
)


print(
    "ResNet-50:",
    len(resnet),
    "predictions"
)

print(
    "EfficientNet-B0:",
    len(efficientnet),
    "predictions"
)

print(
    "Swin-Tiny:",
    len(swin),
    "predictions"
)


# =========================================================
# COLUMN FINDER
# =========================================================

def find_column(
    df,
    candidates,
    file_name
):

    for column in candidates:

        if column in df.columns:
            return column

    raise ValueError(
        f"\nCould not find required column "
        f"in {file_name}\n"
        f"Available columns:\n"
        f"{list(df.columns)}"
    )


# =========================================================
# PREPARE DATA
# =========================================================

def prepare_predictions(
    df,
    model_name,
    file_name
):

    image_col = find_column(
        df,
        [
            "image_id",
            "image",
            "id"
        ],
        file_name
    )

    true_col = find_column(
        df,
        [
            "true_class",
            "true_label",
            "true_dx",
            "true",
            "target",
            "label",
            "actual_label",
            "ground_truth"
        ],
        file_name
    )

    pred_col = find_column(
        df,
        [
            "predicted_class",
            "predicted_label",
            "predicted_dx",
            "prediction",
            "pred",
            "pred_label",
            "predicted",
            "y_pred"
        ],
        file_name
    )

    print(
        f"\n{model_name}"
    )

    print(
        "Image column:",
        image_col
    )

    print(
        "True label column:",
        true_col
    )

    print(
        "Prediction column:",
        pred_col
    )

    result = df[
        [
            image_col,
            true_col,
            pred_col
        ]
    ].copy()

    result = result.rename(
        columns={
            image_col:
                "image_id",

            true_col:
                "true_label",

            pred_col:
                f"{model_name}_pred"
        }
    )

    return result


# =========================================================
# PREPARE ALL THREE
# =========================================================

resnet_clean = prepare_predictions(
    resnet,
    "resnet",
    "resnet50_test_predictions.csv"
)

efficientnet_clean = prepare_predictions(
    efficientnet,
    "efficientnet",
    "efficientnet_b0_test_predictions.csv"
)

swin_clean = prepare_predictions(
    swin,
    "swin",
    "swin_t_test_predictions.csv"
)


# =========================================================
# IMAGE ID CHECK
# =========================================================

if set(resnet_clean["image_id"]) != set(
    efficientnet_clean["image_id"]
):

    raise ValueError(
        "ResNet and EfficientNet image IDs do not match."
    )


if set(resnet_clean["image_id"]) != set(
    swin_clean["image_id"]
):

    raise ValueError(
        "ResNet and Swin image IDs do not match."
    )


# =========================================================
# MERGE
# =========================================================

merged = resnet_clean.merge(
    efficientnet_clean,
    on="image_id",
    how="inner",
    suffixes=(
        "_resnet",
        "_efficientnet"
    )
)

merged = merged.merge(
    swin_clean,
    on="image_id",
    how="inner"
)


print(
    "\nCommon test images:",
    len(merged)
)


# =========================================================
# TRUE LABEL CONSISTENCY
# =========================================================

if not (
    merged["true_label_resnet"]
    ==
    merged["true_label_efficientnet"]
).all():

    raise ValueError(
        "True labels differ between ResNet and EfficientNet."
    )


if not (
    merged["true_label_resnet"]
    ==
    merged["true_label"]
).all():

    raise ValueError(
        "True labels differ between models."
    )


y_true = merged[
    "true_label_resnet"
]


# =========================================================
# METRIC FUNCTION
# =========================================================

def calculate_metrics(
    y_true,
    y_pred
):

    return {

        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                y_pred
            ),

        "macro_f1":
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            ),

        "macro_precision":
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            ),

        "macro_recall":
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
    }


# =========================================================
# MODEL PERFORMANCE
# =========================================================

model_configs = [

    (
        "ResNet-50",
        "resnet_pred"
    ),

    (
        "EfficientNet-B0",
        "efficientnet_pred"
    ),

    (
        "Swin-Tiny",
        "swin_pred"
    )
]


results = []


for model_name, pred_column in model_configs:

    metrics = calculate_metrics(
        y_true,
        merged[pred_column]
    )

    metrics["model"] = model_name

    results.append(
        metrics
    )


comparison_df = pd.DataFrame(
    results
)


comparison_df = comparison_df[
    [
        "model",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall"
    ]
]


# =========================================================
# PRINT PERFORMANCE
# =========================================================

print(
    "\n"
    + "=" * 80
)

print(
    "MODEL PERFORMANCE"
)

print(
    "=" * 80
)

print(
    comparison_df.to_string(
        index=False
    )
)


# =========================================================
# PAIRED BOOTSTRAP
# =========================================================

def bootstrap_macro_f1_difference(
    y_true,
    pred_a,
    pred_b,
    iterations=1000
):

    y_true = np.array(
        y_true
    )

    pred_a = np.array(
        pred_a
    )

    pred_b = np.array(
        pred_b
    )

    n = len(
        y_true
    )

    observed_a = f1_score(
        y_true,
        pred_a,
        average="macro",
        zero_division=0
    )

    observed_b = f1_score(
        y_true,
        pred_b,
        average="macro",
        zero_division=0
    )

    observed_difference = (
        observed_a -
        observed_b
    )

    differences = []

    for _ in range(
        iterations
    ):

        indices = rng.integers(
            0,
            n,
            size=n
        )

        sample_true = (
            y_true[indices]
        )

        sample_a = (
            pred_a[indices]
        )

        sample_b = (
            pred_b[indices]
        )

        f1_a = f1_score(
            sample_true,
            sample_a,
            average="macro",
            zero_division=0
        )

        f1_b = f1_score(
            sample_true,
            sample_b,
            average="macro",
            zero_division=0
        )

        differences.append(
            f1_a - f1_b
        )

    differences = np.array(
        differences
    )

    ci_low = np.percentile(
        differences,
        2.5
    )

    ci_high = np.percentile(
        differences,
        97.5
    )

    return (
        observed_difference,
        ci_low,
        ci_high
    )


# =========================================================
# PAIRS
# =========================================================

pairs = [

    (
        "Swin-Tiny",
        "ResNet-50",
        "swin_pred",
        "resnet_pred"
    ),

    (
        "Swin-Tiny",
        "EfficientNet-B0",
        "swin_pred",
        "efficientnet_pred"
    ),

    (
        "ResNet-50",
        "EfficientNet-B0",
        "resnet_pred",
        "efficientnet_pred"
    )
]


# =========================================================
# BOOTSTRAP RESULTS
# =========================================================

bootstrap_results = []


print(
    "\n"
    + "=" * 80
)

print(
    "PAIRED BOOTSTRAP: MACRO-F1"
)

print(
    "=" * 80
)


for (
    model_a,
    model_b,
    pred_a_col,
    pred_b_col
) in pairs:

    (
        delta,
        ci_low,
        ci_high
    ) = bootstrap_macro_f1_difference(

        y_true,

        merged[pred_a_col],

        merged[pred_b_col],

        BOOTSTRAP_ITERATIONS
    )

    bootstrap_results.append({

        "model_a":
            model_a,

        "model_b":
            model_b,

        "delta_macro_f1":
            delta,

        "ci_95_low":
            ci_low,

        "ci_95_high":
            ci_high
    })

    print(
        f"\n{model_a} vs {model_b}"
    )

    print(
        f"Delta Macro-F1: {delta:.4f}"
    )

    print(
        f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]"
    )


bootstrap_df = pd.DataFrame(
    bootstrap_results
)


# =========================================================
# McNEMAR TEST
# =========================================================

def mcnemar_test(
    y_true,
    pred_a,
    pred_b
):

    y_true = np.array(
        y_true
    )

    pred_a = np.array(
        pred_a
    )

    pred_b = np.array(
        pred_b
    )

    a_correct = (
        pred_a == y_true
    )

    b_correct = (
        pred_b == y_true
    )

    a_correct_b_wrong = np.sum(
        a_correct &
        ~b_correct
    )

    a_wrong_b_correct = np.sum(
        ~a_correct &
        b_correct
    )

    discordant = (
        a_correct_b_wrong +
        a_wrong_b_correct
    )

    if discordant == 0:

        p_value = 1.0

    else:

        p_value = binomtest(
            min(
                a_correct_b_wrong,
                a_wrong_b_correct
            ),
            n=discordant,
            p=0.5,
            alternative="two-sided"
        ).pvalue

    return (
        a_correct_b_wrong,
        a_wrong_b_correct,
        p_value
    )


# =========================================================
# MCNEMAR RESULTS
# =========================================================

mcnemar_results = []


print(
    "\n"
    + "=" * 80
)

print(
    "McNEMAR TEST"
)

print(
    "=" * 80
)


for (
    model_a,
    model_b,
    pred_a_col,
    pred_b_col
) in pairs:

    (
        a_correct_b_wrong,
        a_wrong_b_correct,
        p_value
    ) = mcnemar_test(

        y_true,

        merged[pred_a_col],

        merged[pred_b_col]
    )

    mcnemar_results.append({

        "model_a":
            model_a,

        "model_b":
            model_b,

        "a_correct_b_wrong":
            a_correct_b_wrong,

        "a_wrong_b_correct":
            a_wrong_b_correct,

        "p_value":
            p_value
    })

    print(
        f"\n{model_a} vs {model_b}"
    )

    print(
        "A correct / B wrong:",
        a_correct_b_wrong
    )

    print(
        "A wrong / B correct:",
        a_wrong_b_correct
    )

    print(
        f"p-value: {p_value:.6f}"
    )


mcnemar_df = pd.DataFrame(
    mcnemar_results
)


# =========================================================
# SAVE RESULTS
# =========================================================

comparison_path = (
    REPORT_DIR /
    "model_comparison_summary.csv"
)

bootstrap_path = (
    REPORT_DIR /
    "paired_bootstrap_macro_f1.csv"
)

mcnemar_path = (
    REPORT_DIR /
    "mcnemar_results.csv"
)

merged_path = (
    REPORT_DIR /
    "model_prediction_comparison.csv"
)


comparison_df.to_csv(
    comparison_path,
    index=False
)

bootstrap_df.to_csv(
    bootstrap_path,
    index=False
)

mcnemar_df.to_csv(
    mcnemar_path,
    index=False
)

merged.to_csv(
    merged_path,
    index=False
)


# =========================================================
# DONE
# =========================================================

print(
    "\n"
    + "=" * 80
)

print(
    "COMPARISON COMPLETE"
)

print(
    "=" * 80
)

print(
    "\nSaved:"
)

print(
    comparison_path
)

print(
    bootstrap_path
)

print(
    mcnemar_path
)

print(
    merged_path
)

print(
    "\n"
    + "=" * 80
)