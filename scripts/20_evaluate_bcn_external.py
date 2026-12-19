from pathlib import Path
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import timm

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_b0

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(
    r"D:\SkinLesionResearch"
)

BCN_ROOT = (
    PROJECT_ROOT /
    "data_external" /
    "BCN20000"
)

BCN_IMAGE_DIR = (
    BCN_ROOT /
    "bcn_20k_train"
)

BCN_CSV = (
    PROJECT_ROOT /
    "splits" /
    "bcn_external_eval_7class.csv"
)

MODEL_DIR = (
    PROJECT_ROOT /
    "models"
)

REPORT_DIR = (
    PROJECT_ROOT /
    "reports"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# MODEL CONFIGS
# =========================================================

MODEL_CONFIGS = {

    "ResNet-50": {
        "architecture": "resnet50",
        "framework": "timm",
        "checkpoint":
            MODEL_DIR /
            "resnet50_baseline_best.pth"
    },

    "EfficientNet-B0": {
        "architecture": "efficientnet_b0",
        "framework": "torchvision",
        "checkpoint":
            MODEL_DIR /
            "efficientnet_b0_baseline_best.pth"
    },

    "Swin-Tiny": {
        "architecture":
            "swin_tiny_patch4_window7_224",
        "framework": "timm",
        "checkpoint":
            MODEL_DIR /
            "swin_t_baseline_best.pth"
    }
}


# =========================================================
# CONFIG
# =========================================================

IMAGE_SIZE = 224
BATCH_SIZE = 4
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

USE_AMP = torch.cuda.is_available()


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
    name: i
    for i, name in enumerate(
        CLASS_NAMES
    )
}


# =========================================================
# TEST TRANSFORM
# =========================================================

test_transform = transforms.Compose([

    transforms.Resize(
        (256, 256)
    ),

    transforms.CenterCrop(
        IMAGE_SIZE
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# =========================================================
# HEADER
# =========================================================

print("=" * 80)
print("BCN20000 EXTERNAL EVALUATION")
print("=" * 80)

print(
    "\nDevice:",
    DEVICE
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# =========================================================
# PATH CHECK
# =========================================================

if not BCN_CSV.exists():

    raise FileNotFoundError(
        f"Missing BCN CSV:\n{BCN_CSV}"
    )


if not BCN_IMAGE_DIR.exists():

    raise FileNotFoundError(
        f"Missing BCN image directory:\n"
        f"{BCN_IMAGE_DIR}"
    )


for model_name, config in MODEL_CONFIGS.items():

    if not config["checkpoint"].exists():

        raise FileNotFoundError(
            f"Missing checkpoint for "
            f"{model_name}:\n"
            f"{config['checkpoint']}"
        )


# =========================================================
# DATASET
# =========================================================

class BCNExternalDataset(
    Dataset
):

    def __init__(
        self,
        csv_file,
        image_dir,
        transform
    ):

        self.df = (
            pd.read_csv(
                csv_file
            )
            .reset_index(
                drop=True
            )
        )

        self.image_dir = image_dir
        self.transform = transform


    def __len__(self):

        return len(self.df)


    def __getitem__(
        self,
        index
    ):

        row = self.df.iloc[index]

        filename = str(
            row["bcn_filename"]
        )

        label_name = str(
            row["mapped_label"]
        )

        image_path = (
            self.image_dir /
            filename
        )


        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found:\n"
                f"{image_path}"
            )


        with Image.open(
            image_path
        ) as img:

            image = img.convert(
                "RGB"
            )


        image = self.transform(
            image
        )


        if label_name not in CLASS_TO_INDEX:

            raise ValueError(
                f"Unknown label: {label_name}"
            )


        label = CLASS_TO_INDEX[
            label_name
        ]


        return (
            image,
            label,
            filename
        )


# =========================================================
# LOAD DATA
# =========================================================

print(
    "\n[1] Loading BCN external dataset..."
)

dataset = BCNExternalDataset(
    BCN_CSV,
    BCN_IMAGE_DIR,
    test_transform
)


loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)


print(
    "External images:",
    len(dataset)
)


# =========================================================
# MODEL BUILDER
# =========================================================

def build_model_from_checkpoint(
    model_name,
    architecture
):

    print(
        f"\nBuilding {model_name}..."
    )


    # =====================================================
    # RESNET-50
    # =====================================================

    if model_name == "ResNet-50":

        model = timm.create_model(
            architecture,
            pretrained=False,
            num_classes=len(CLASS_NAMES)
        )


        model.fc = nn.Sequential(

            nn.Dropout(
                p=0.3
            ),

            nn.Linear(
                model.fc.in_features,
                len(CLASS_NAMES)
            )
        )


        print(
            "Framework: timm"
        )

        print(
            "Head: Dropout(0.3) + Linear"
        )

        return model


    # =====================================================
    # EFFICIENTNET-B0
    # IMPORTANT:
    # Training checkpoint contains torchvision keys:
    # features.*
    # =====================================================

    if model_name == "EfficientNet-B0":

        model = efficientnet_b0(
            weights=None
        )


        in_features = (
            model.classifier[-1].in_features
        )


        model.classifier = nn.Sequential(

            nn.Dropout(
                p=0.3
            ),

            nn.Linear(
                in_features,
                len(CLASS_NAMES)
            )
        )


        print(
            "Framework: torchvision"
        )

        print(
            "Head: Dropout(0.3) + Linear"
        )

        return model


    # =====================================================
    # SWIN-TINY
    # =====================================================

    if model_name == "Swin-Tiny":

        model = timm.create_model(
            architecture,
            pretrained=False,
            num_classes=len(CLASS_NAMES)
        )


        print(
            "Framework: timm"
        )

        print(
            "Head: Standard Swin Linear"
        )

        return model


    raise ValueError(
        f"Unknown model: {model_name}"
    )


# =========================================================
# MODEL EVALUATION
# =========================================================

def evaluate_model(
    model_name,
    architecture,
    checkpoint_path
):

    print(
        "\n"
        + "=" * 80
    )

    print(
        f"EVALUATING: {model_name}"
    )

    print(
        "=" * 80
    )


    # -----------------------------------------------------
    # LOAD CHECKPOINT
    # -----------------------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu"
    )


    if (
        "model_state_dict"
        not in checkpoint
    ):

        raise KeyError(
            f"'model_state_dict' missing in:\n"
            f"{checkpoint_path}"
        )


    checkpoint_state = (
        checkpoint[
            "model_state_dict"
        ]
    )


    print(
        "Checkpoint:",
        checkpoint_path
    )

    print(
        "Checkpoint epoch:",
        checkpoint.get(
            "epoch",
            "N/A"
        )
    )

    if (
        "best_macro_f1"
        in checkpoint
    ):

        print(
            "Best validation Macro-F1:",
            checkpoint[
                "best_macro_f1"
            ]
        )


    # -----------------------------------------------------
    # BUILD EXACT ARCHITECTURE
    # -----------------------------------------------------

    model = build_model_from_checkpoint(
        model_name,
        architecture
    )


    # -----------------------------------------------------
    # LOAD WEIGHTS
    # -----------------------------------------------------

    try:

        model.load_state_dict(
            checkpoint_state,
            strict=True
        )

    except RuntimeError as e:

        print(
            "\nCheckpoint loading failed:"
        )

        print(e)

        raise


    print(
        "Checkpoint loaded successfully."
    )


    model = model.to(
        DEVICE
    )

    model.eval()


    # -----------------------------------------------------
    # INFERENCE
    # -----------------------------------------------------

    all_targets = []
    all_predictions = []
    all_probabilities = []
    all_filenames = []


    print(
        "\nRunning inference..."
    )


    with torch.no_grad():

        for batch_index, (
            images,
            labels,
            filenames
        ) in enumerate(
            loader,
            start=1
        ):

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )


            with torch.amp.autocast(
                device_type="cuda",
                enabled=USE_AMP
            ):

                outputs = model(
                    images
                )


            probabilities = torch.softmax(
                outputs.float(),
                dim=1
            )


            predictions = torch.argmax(
                probabilities,
                dim=1
            )


            all_targets.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_filenames.extend(
                filenames
            )


            if (
                batch_index % 250 == 0
            ):

                processed = min(
                    batch_index *
                    BATCH_SIZE,
                    len(dataset)
                )

                print(
                    f"  Processed "
                    f"{processed}/{len(dataset)}"
                )


    # =====================================================
    # ARRAYS
    # =====================================================

    y_true = np.array(
        all_targets
    )

    y_pred = np.array(
        all_predictions
    )

    y_prob = np.array(
        all_probabilities,
        dtype=np.float64
    )


    # =====================================================
    # PROBABILITY NORMALIZATION
    # =====================================================

    y_prob = (
        y_prob /
        y_prob.sum(
            axis=1,
            keepdims=True
        )
    )


    # =====================================================
    # METRICS
    # =====================================================

    accuracy = accuracy_score(
        y_true,
        y_pred
    )


    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            y_pred
        )
    )


    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )


    macro_precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )


    macro_recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )


    try:

        macro_auroc = roc_auc_score(
            y_true,
            y_prob,
            multi_class="ovr",
            average="macro"
        )

    except ValueError as e:

        print(
            "\nAUROC warning:"
        )

        print(e)

        macro_auroc = np.nan


    # =====================================================
    # OVERALL RESULTS
    # =====================================================

    print(
        "\n"
        + "-" * 80
    )

    print(
        f"{model_name} - BCN RESULTS"
    )

    print(
        "-" * 80
    )

    print(
        f"Accuracy:              {accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy:     {balanced_accuracy:.4f}"
    )

    print(
        f"Macro-F1:              {macro_f1:.4f}"
    )

    print(
        f"Macro Precision:       {macro_precision:.4f}"
    )

    print(
        f"Macro Recall:          {macro_recall:.4f}"
    )

    print(
        f"Macro AUROC (OvR):     {macro_auroc:.4f}"
    )


    # =====================================================
    # SAFE MODEL NAME
    # =====================================================

    safe_name = (
        model_name
        .lower()
        .replace("-", "")
        .replace(" ", "_")
        .replace("_tiny", "_t")
    )


    # =====================================================
    # CLASSIFICATION REPORT
    # =====================================================

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )


    report_df = (
        pd.DataFrame(
            report
        )
        .transpose()
    )


    report_df.to_csv(
        REPORT_DIR /
        f"{safe_name}_bcn_classification_report.csv"
    )


    # =====================================================
    # CONFUSION MATRIX
    # =====================================================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(
            len(CLASS_NAMES)
        )
    )


    cm_df = pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )


    cm_df.to_csv(
        REPORT_DIR /
        f"{safe_name}_bcn_confusion_matrix.csv"
    )


    # =====================================================
    # PREDICTIONS
    # =====================================================

    prediction_df = pd.DataFrame({

        "bcn_filename":
            all_filenames,

        "true_label": [
            CLASS_NAMES[i]
            for i in y_true
        ],

        "predicted_label": [
            CLASS_NAMES[i]
            for i in y_pred
        ]
    })


    for i, class_name in enumerate(
        CLASS_NAMES
    ):

        prediction_df[
            f"prob_{class_name}"
        ] = y_prob[:, i]


    prediction_df.to_csv(
        REPORT_DIR /
        f"{safe_name}_bcn_predictions.csv",
        index=False
    )


    # =====================================================
    # PER-CLASS
    # =====================================================

    print(
        "\n"
        + "-" * 80
    )

    print(
        "PER-CLASS RESULTS"
    )

    print(
        "-" * 80
    )


    for class_name in CLASS_NAMES:

        print(

            f"{class_name:6s} "
            f"Precision="
            f"{report[class_name]['precision']:.4f} "
            f"Recall="
            f"{report[class_name]['recall']:.4f} "
            f"F1="
            f"{report[class_name]['f1-score']:.4f} "
            f"Support="
            f"{int(report[class_name]['support'])}"

        )


    # =====================================================
    # CONFUSION MATRIX
    # =====================================================

    print(
        "\nConfusion Matrix:"
    )

    print(
        cm_df
    )


    # =====================================================
    # RETURN
    # =====================================================

    return {

        "model":
            model_name,

        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "macro_f1":
            macro_f1,

        "macro_precision":
            macro_precision,

        "macro_recall":
            macro_recall,

        "macro_auroc":
            macro_auroc
    }


# =========================================================
# RUN ALL MODELS
# =========================================================

print(
    "\n[2] Evaluating all trained models..."
)


results = []


for model_name, config in (
    MODEL_CONFIGS.items()
):

    result = evaluate_model(

        model_name,

        config[
            "architecture"
        ],

        config[
            "checkpoint"
        ]
    )

    results.append(
        result
    )


# =========================================================
# EXTERNAL SUMMARY
# =========================================================

external_df = pd.DataFrame(
    results
)


print(
    "\n"
    + "=" * 80
)

print(
    "BCN EXTERNAL MODEL COMPARISON"
)

print(
    "=" * 80
)

print(
    external_df.to_string(
        index=False
    )
)


external_metrics_path = (
    REPORT_DIR /
    "bcn_external_model_metrics.csv"
)


external_df.to_csv(
    external_metrics_path,
    index=False
)


# =========================================================
# INTERNAL METRICS
# =========================================================

print(
    "\n[3] Calculating generalization gaps..."
)


internal_files = {

    "ResNet-50":
        REPORT_DIR /
        "resnet50_final_test_metrics.csv",

    "EfficientNet-B0":
        REPORT_DIR /
        "efficientnet_b0_final_test_metrics.csv",

    "Swin-Tiny":
        REPORT_DIR /
        "swin_t_final_test_metrics.csv"
}


internal_rows = []


for model_name, path in (
    internal_files.items()
):

    if not path.exists():

        print(
            "Internal metrics not found:",
            path
        )

        continue


    data = pd.read_csv(
        path
    ).iloc[0]


    internal_rows.append({

        "model":
            model_name,

        "internal_accuracy":
            data.get(
                "accuracy",
                np.nan
            ),

        "internal_balanced_accuracy":
            data.get(
                "balanced_accuracy",
                np.nan
            ),

        "internal_macro_f1":
            data.get(
                "macro_f1",
                np.nan
            ),

        "internal_macro_precision":
            data.get(
                "macro_precision",
                np.nan
            ),

        "internal_macro_recall":
            data.get(
                "macro_recall",
                np.nan
            ),

        "internal_macro_auroc":
            data.get(
                "macro_auroc",
                np.nan
            )
    })


internal_df = pd.DataFrame(
    internal_rows
)


# =========================================================
# GENERALIZATION GAP
# =========================================================

if not internal_df.empty:

    generalization_df = (
        internal_df.merge(
            external_df,
            on="model",
            how="inner"
        )
    )


    generalization_df[
        "accuracy_gap"
    ] = (

        generalization_df[
            "internal_accuracy"
        ]

        -

        generalization_df[
            "accuracy"
        ]
    )


    generalization_df[
        "balanced_accuracy_gap"
    ] = (

        generalization_df[
            "internal_balanced_accuracy"
        ]

        -

        generalization_df[
            "balanced_accuracy"
        ]
    )


    generalization_df[
        "macro_f1_gap"
    ] = (

        generalization_df[
            "internal_macro_f1"
        ]

        -

        generalization_df[
            "macro_f1"
        ]
    )


    generalization_df[
        "macro_auroc_gap"
    ] = (

        generalization_df[
            "internal_macro_auroc"
        ]

        -

        generalization_df[
            "macro_auroc"
        ]
    )


    generalization_path = (
        REPORT_DIR /
        "bcn_generalization_gap.csv"
    )


    generalization_df.to_csv(
        generalization_path,
        index=False
    )


    print(
        "\n"
        + "=" * 80
    )

    print(
        "INTERNAL vs EXTERNAL GENERALIZATION"
    )

    print(
        "=" * 80
    )


    print(

        generalization_df[

            [
                "model",

                "internal_accuracy",
                "accuracy",
                "accuracy_gap",

                "internal_balanced_accuracy",
                "balanced_accuracy",
                "balanced_accuracy_gap",

                "internal_macro_f1",
                "macro_f1",
                "macro_f1_gap",

                "internal_macro_auroc",
                "macro_auroc",
                "macro_auroc_gap"
            ]

        ].to_string(
            index=False
        )
    )


else:

    print(
        "\nNo internal metric files found."
    )


# =========================================================
# FINAL
# =========================================================

print(
    "\n"
    + "=" * 80
)

print(
    "BCN EXTERNAL EVALUATION COMPLETE"
)

print(
    "=" * 80
)

print(
    "\nSaved:"
)

print(
    external_metrics_path
)

if not internal_df.empty:

    print(
        generalization_path
    )

print(
    "\nRaw BCN dataset was NOT modified."
)

print(
    "=" * 80
)