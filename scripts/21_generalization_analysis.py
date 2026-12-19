from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(
    r"D:\SkinLesionResearch"
)

REPORT_DIR = (
    PROJECT_ROOT / "reports"
)


# =========================================================
# FILES
# =========================================================

MODEL_FILES = {

    "ResNet-50": {
        "internal":
            REPORT_DIR /
            "resnet50_test_predictions.csv",

        "external":
            REPORT_DIR /
            "resnet50_bcn_predictions.csv"
    },

    "EfficientNet-B0": {
        "internal":
            REPORT_DIR /
            "efficientnet_b0_test_predictions.csv",

        "external":
            REPORT_DIR /
            "efficientnet_b0_bcn_predictions.csv"
    },

    "Swin-Tiny": {
        "internal":
            REPORT_DIR /
            "swin_t_test_predictions.csv",

        "external":
            REPORT_DIR /
            "swintiny_bcn_predictions.csv"
    }
}


# =========================================================
# CLASSES
# =========================================================

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]


# =========================================================
# HEADER
# =========================================================

print("=" * 80)
print("INTERNAL VS EXTERNAL GENERALIZATION ANALYSIS")
print("=" * 80)


# =========================================================
# COLUMN DETECTOR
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
        f"\nRequired column not found "
        f"in {file_name}\n"
        f"Available columns:\n"
        f"{list(df.columns)}"
    )


# =========================================================
# LOAD PREDICTIONS
# =========================================================

def load_predictions(
    path
):

    if not path.exists():

        raise FileNotFoundError(
            f"Missing file:\n{path}"
        )


    df = pd.read_csv(
        path
    )


    true_col = find_column(
        df,
        [
            "true_label",
            "true_class",
            "label"
        ],
        path.name
    )


    pred_col = find_column(
        df,
        [
            "predicted_label",
            "predicted_class",
            "prediction"
        ],
        path.name
    )


    probability_columns = []

    for class_name in CLASS_NAMES:

        column = (
            f"prob_{class_name}"
        )

        if column in df.columns:

            probability_columns.append(
                column
            )


    return (
        df,
        true_col,
        pred_col,
        probability_columns
    )


# =========================================================
# METRICS
# =========================================================

def calculate_metrics(
    df,
    true_col,
    pred_col,
    probability_columns
):

    y_true = (
        df[true_col]
        .astype(str)
        .values
    )

    y_pred = (
        df[pred_col]
        .astype(str)
        .values
    )


    metrics = {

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
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0
            ),

        "macro_precision":
            precision_score(
                y_true,
                y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0
            ),

        "macro_recall":
            recall_score(
                y_true,
                y_pred,
                labels=CLASS_NAMES,
                average="macro",
                zero_division=0
            )
    }


    # -----------------------------------------------------
    # AUROC
    # -----------------------------------------------------

    if len(
        probability_columns
    ) == len(CLASS_NAMES):

        y_prob = df[
            probability_columns
        ].values.astype(
            np.float64
        )


        y_prob = (
            y_prob /
            y_prob.sum(
                axis=1,
                keepdims=True
            )
        )


        try:

            metrics[
                "macro_auroc"
            ] = roc_auc_score(
                y_true,
                y_prob,
                labels=CLASS_NAMES,
                multi_class="ovr",
                average="macro"
            )

        except ValueError:

            metrics[
                "macro_auroc"
            ] = np.nan

    else:

        metrics[
            "macro_auroc"
        ] = np.nan


    return (
        y_true,
        y_pred,
        metrics
    )


# =========================================================
# PER-CLASS METRICS
# =========================================================

def calculate_per_class(
    y_true,
    y_pred
):

    f1_values = f1_score(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        average=None,
        zero_division=0
    )


    recall_values = recall_score(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        average=None,
        zero_division=0
    )


    precision_values = precision_score(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        average=None,
        zero_division=0
    )


    rows = []


    for i, class_name in enumerate(
        CLASS_NAMES
    ):

        rows.append({

            "class":
                class_name,

            "precision":
                precision_values[i],

            "recall":
                recall_values[i],

            "f1":
                f1_values[i]
        })


    return pd.DataFrame(
        rows
    )


# =========================================================
# STORAGE
# =========================================================

overall_rows = []

per_class_rows = []


# =========================================================
# PROCESS MODELS
# =========================================================

for model_name, files in (
    MODEL_FILES.items()
):

    print(
        "\n"
        + "=" * 80
    )

    print(
        model_name
    )

    print(
        "=" * 80
    )


    # -----------------------------------------------------
    # INTERNAL
    # -----------------------------------------------------

    (
        internal_df,
        internal_true_col,
        internal_pred_col,
        internal_prob_cols
    ) = load_predictions(
        files["internal"]
    )


    (
        internal_true,
        internal_pred,
        internal_metrics
    ) = calculate_metrics(
        internal_df,
        internal_true_col,
        internal_pred_col,
        internal_prob_cols
    )


    # -----------------------------------------------------
    # EXTERNAL
    # -----------------------------------------------------

    (
        external_df,
        external_true_col,
        external_pred_col,
        external_prob_cols
    ) = load_predictions(
        files["external"]
    )


    (
        external_true,
        external_pred,
        external_metrics
    ) = calculate_metrics(
        external_df,
        external_true_col,
        external_pred_col,
        external_prob_cols
    )


    # -----------------------------------------------------
    # PRINT
    # -----------------------------------------------------

    print(
        f"Internal images: {len(internal_df)}"
    )

    print(
        f"External images: {len(external_df)}"
    )


    print(
        f"\nInternal Macro-F1: "
        f"{internal_metrics['macro_f1']:.4f}"
    )

    print(
        f"External Macro-F1: "
        f"{external_metrics['macro_f1']:.4f}"
    )

    print(
        f"Macro-F1 Gap: "
        f"{internal_metrics['macro_f1'] - external_metrics['macro_f1']:.4f}"
    )


    print(
        f"\nInternal Balanced Accuracy: "
        f"{internal_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"External Balanced Accuracy: "
        f"{external_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy Gap: "
        f"{internal_metrics['balanced_accuracy'] - external_metrics['balanced_accuracy']:.4f}"
    )


    # -----------------------------------------------------
    # OVERALL ROW
    # -----------------------------------------------------

    overall_rows.append({

        "model":
            model_name,

        "internal_accuracy":
            internal_metrics[
                "accuracy"
            ],

        "external_accuracy":
            external_metrics[
                "accuracy"
            ],

        "accuracy_gap":
            (
                internal_metrics[
                    "accuracy"
                ]
                -
                external_metrics[
                    "accuracy"
                ]
            ),

        "internal_balanced_accuracy":
            internal_metrics[
                "balanced_accuracy"
            ],

        "external_balanced_accuracy":
            external_metrics[
                "balanced_accuracy"
            ],

        "balanced_accuracy_gap":
            (
                internal_metrics[
                    "balanced_accuracy"
                ]
                -
                external_metrics[
                    "balanced_accuracy"
                ]
            ),

        "internal_macro_f1":
            internal_metrics[
                "macro_f1"
            ],

        "external_macro_f1":
            external_metrics[
                "macro_f1"
            ],

        "macro_f1_gap":
            (
                internal_metrics[
                    "macro_f1"
                ]
                -
                external_metrics[
                    "macro_f1"
                ]
            ),

        "internal_macro_auroc":
            internal_metrics[
                "macro_auroc"
            ],

        "external_macro_auroc":
            external_metrics[
                "macro_auroc"
            ],

        "macro_auroc_gap":
            (
                internal_metrics[
                    "macro_auroc"
                ]
                -
                external_metrics[
                    "macro_auroc"
                ]
            )
    })


    # -----------------------------------------------------
    # PER-CLASS
    # -----------------------------------------------------

    internal_class = calculate_per_class(
        internal_true,
        internal_pred
    )


    external_class = calculate_per_class(
        external_true,
        external_pred
    )


    merged_class = internal_class.merge(
        external_class,
        on="class",
        suffixes=(
            "_internal",
            "_external"
        )
    )


    merged_class[
        "model"
    ] = model_name


    merged_class[
        "f1_gap"
    ] = (
        merged_class[
            "f1_internal"
        ]
        -
        merged_class[
            "f1_external"
        ]
    )


    merged_class[
        "recall_gap"
    ] = (
        merged_class[
            "recall_internal"
        ]
        -
        merged_class[
            "recall_external"
        ]
    )


    merged_class[
        "precision_gap"
    ] = (
        merged_class[
            "precision_internal"
        ]
        -
        merged_class[
            "precision_external"
        ]
    )


    per_class_rows.append(
        merged_class
    )


# =========================================================
# OVERALL TABLE
# =========================================================

overall_df = pd.DataFrame(
    overall_rows
)


# =========================================================
# PER CLASS TABLE
# =========================================================

per_class_df = pd.concat(
    per_class_rows,
    ignore_index=True
)


# =========================================================
# SAVE
# =========================================================

overall_path = (
    REPORT_DIR /
    "final_generalization_summary.csv"
)

per_class_path = (
    REPORT_DIR /
    "final_per_class_generalization_gap.csv"
)


overall_df.to_csv(
    overall_path,
    index=False
)


per_class_df.to_csv(
    per_class_path,
    index=False
)


# =========================================================
# PRINT FINAL TABLE
# =========================================================

print(
    "\n"
    + "=" * 80
)

print(
    "FINAL GENERALIZATION SUMMARY"
)

print(
    "=" * 80
)

print(
    overall_df.to_string(
        index=False
    )
)


print(
    "\n"
    + "=" * 80
)

print(
    "PER-CLASS GENERALIZATION GAP"
)

print(
    "=" * 80
)

print(
    per_class_df[
        [
            "model",
            "class",
            "f1_internal",
            "f1_external",
            "f1_gap",
            "recall_internal",
            "recall_external",
            "recall_gap"
        ]
    ].to_string(
        index=False
    )
)


# =========================================================
# DONE
# =========================================================

print(
    "\n"
    + "=" * 80
)

print(
    "GENERALIZATION ANALYSIS COMPLETE"
)

print(
    "=" * 80
)

print(
    "Saved:"
)

print(
    overall_path
)

print(
    per_class_path
)