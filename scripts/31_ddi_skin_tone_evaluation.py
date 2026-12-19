from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

import timm

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)

import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

DDI_ROOT = ROOT / "data_skin_tone" / "DDI"
META_PATH = DDI_ROOT / "ddi_metadata.csv"

MODEL_DIR = ROOT / "models"

REPORT_DIR = ROOT / "reports" / "DDI"
FIG_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 16
NUM_WORKERS = 0
IMAGE_SIZE = 224

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]

CLASS_TO_IDX = {
    c: i for i, c in enumerate(CLASS_NAMES)
}


# ============================================================
# DDI -> HAM STRICT MAPPING
# ============================================================

DDI_TO_HAM = {

    # --------------------------------------------------------
    # AKIEC
    # --------------------------------------------------------

    "actinic-keratosis": "akiec",

    # --------------------------------------------------------
    # BCC
    # --------------------------------------------------------

    "basal-cell-carcinoma": "bcc",
    "basal-cell-carcinoma-nodular": "bcc",
    "basal-cell-carcinoma-superficial": "bcc",

    # --------------------------------------------------------
    # BKL
    # --------------------------------------------------------

    "seborrheic-keratosis": "bkl",
    "seborrheic-keratosis-irritated": "bkl",
    "benign-keratosis": "bkl",

    # --------------------------------------------------------
    # DF
    # --------------------------------------------------------

    "dermatofibroma": "df",

    # --------------------------------------------------------
    # MEL
    # --------------------------------------------------------

    "melanoma": "mel",
    "melanoma-in-situ": "mel",
    "melanoma-acral-lentiginous": "mel",
    "nodular-melanoma-(nm)": "mel",

    # --------------------------------------------------------
    # NV
    # --------------------------------------------------------

    "melanocytic-nevi": "nv",
    "dysplastic-nevus": "nv",
    "blue-nevus": "nv",
    "atypical-spindle-cell-nevus-of-reed": "nv",
    "pigmented-spindle-cell-nevus-of-reed": "nv",

    # --------------------------------------------------------
    # VASC
    # --------------------------------------------------------

    "angioma": "vasc",
    "arteriovenous-hemangioma": "vasc",
}


# ============================================================
# MODEL CHECKPOINTS
# ============================================================

CHECKPOINTS = {
    "ResNet-50":
        MODEL_DIR / "resnet50_baseline_best.pth",

    "EfficientNet-B0":
        MODEL_DIR / "efficientnet_b0_baseline_best.pth",

    "Swin-Tiny":
        MODEL_DIR / "swin_t_baseline_best.pth",
}


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ============================================================
# DATASET
# ============================================================

class DDIDataset(Dataset):

    def __init__(self, dataframe):

        self.df = dataframe.reset_index(
            drop=True
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        img_path = DDI_ROOT / row["DDI_file"]

        if not img_path.exists():
            raise FileNotFoundError(
                f"Image not found: {img_path}"
            )

        image = Image.open(
            img_path
        ).convert("RGB")

        image = transform(image)

        label = CLASS_TO_IDX[
            row["ham_class"]
        ]

        return (
            image,
            label,
            row["DDI_file"],
            str(row["skin_tone"])
        )


# ============================================================
# MODEL BUILDERS
# ============================================================

def build_resnet():
    """
    ResNet checkpoint was trained with:

        fc = Sequential(
            Dropout,
            Linear(2048, 7)
        )

    Therefore the architecture must match
    fc.1.weight and fc.1.bias in the checkpoint.
    """

    model = timm.create_model(
        "resnet50",
        pretrained=False,
        num_classes=7
    )

    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(
            model.fc.in_features,
            7
        )
    )

    return model


def build_efficientnet():

    model = models.efficientnet_b0(
        weights=None,
        num_classes=7
    )

    return model


def build_swin():

    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=7
    )

    return model


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def extract_state_dict(checkpoint):

    if not isinstance(checkpoint, dict):
        return checkpoint

    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]

    if "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]

    if (
        "model" in checkpoint
        and isinstance(
            checkpoint["model"],
            dict
        )
    ):
        return checkpoint["model"]

    return checkpoint


def clean_state_dict(state_dict):

    cleaned = {}

    for key, value in state_dict.items():

        new_key = key

        if new_key.startswith("module."):
            new_key = new_key[7:]

        if new_key.startswith("model."):
            new_key = new_key[6:]

        cleaned[new_key] = value

    return cleaned


def load_checkpoint(
    model,
    checkpoint_path,
    model_name
):

    print("\n" + "=" * 70)

    print(
        f"Loading {model_name}"
    )

    print(
        checkpoint_path
    )

    print("=" * 70)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    state_dict = extract_state_dict(
        checkpoint
    )

    state_dict = clean_state_dict(
        state_dict
    )

    missing, unexpected = (
        model.load_state_dict(
            state_dict,
            strict=False
        )
    )

    print(
        "Missing keys:",
        len(missing)
    )

    print(
        "Unexpected keys:",
        len(unexpected)
    )

    if missing:
        print(
            "Missing:",
            missing
        )

    if unexpected:
        print(
            "Unexpected:",
            unexpected
        )

    if len(missing) > 0 or len(unexpected) > 0:

        raise RuntimeError(
            f"{model_name} checkpoint "
            f"did not load cleanly."
        )

    model.to(DEVICE)
    model.eval()

    print(
        f"{model_name} checkpoint loaded successfully."
    )

    return model


# ============================================================
# METRICS
# ============================================================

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


# ============================================================
# INFERENCE
# ============================================================

@torch.no_grad()
def run_inference(
    model,
    loader,
    model_name
):

    rows = []

    processed = 0

    for (
        images,
        labels,
        files,
        skin_tones
    ) in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        logits = model(images)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = (
            probabilities.argmax(
                dim=1
            )
        )

        confidences = (
            probabilities.max(
                dim=1
            ).values
        )

        for i in range(
            len(labels)
        ):

            true_idx = int(
                labels[i]
            )

            pred_idx = int(
                predictions[i]
            )

            rows.append({

                "model":
                    model_name,

                "DDI_file":
                    files[i],

                "skin_tone":
                    str(skin_tones[i]),

                "true_class":
                    CLASS_NAMES[
                        true_idx
                    ],

                "pred_class":
                    CLASS_NAMES[
                        pred_idx
                    ],

                "correct":
                    int(
                        true_idx ==
                        pred_idx
                    ),

                "confidence":
                    float(
                        confidences[i]
                        .cpu()
                    )
            })

        processed += len(labels)

        print(
            f"\r{model_name}: "
            f"processed {processed}/{len(loader.dataset)}",
            end=""
        )

    print()

    return pd.DataFrame(
        rows
    )


# ============================================================
# MAIN
# ============================================================

print("=" * 75)
print("DDI SKIN-TONE EVALUATION")
print("=" * 75)

print(
    f"\nDevice: {DEVICE}"
)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# LOAD DDI METADATA
# ============================================================

df = pd.read_csv(
    META_PATH
)

print(
    "\nOriginal DDI images:",
    len(df)
)

required_columns = [
    "DDI_file",
    "skin_tone",
    "disease"
]

missing_columns = [
    c for c in required_columns
    if c not in df.columns
]

if missing_columns:

    raise ValueError(
        "Missing required columns: "
        + str(missing_columns)
    )


# ============================================================
# NORMALIZE METADATA
# ============================================================

df["DDI_file"] = (
    df["DDI_file"]
    .astype(str)
    .str.strip()
)

df["disease"] = (
    df["disease"]
    .astype(str)
    .str.strip()
)

df["skin_tone"] = (
    df["skin_tone"]
    .astype(str)
    .str.strip()
)


# ============================================================
# CHECK FILES
# ============================================================

available_files = {
    p.name
    for p in DDI_ROOT.rglob(
        "*.png"
    )
}

df["image_exists"] = (
    df["DDI_file"]
    .isin(available_files)
)

missing_images = df[
    ~df["image_exists"]
].copy()

print(
    "Matched images:",
    df["image_exists"].sum()
)

print(
    "Missing images:",
    len(missing_images)
)

if len(missing_images) > 0:

    print(
        missing_images[
            "DDI_file"
        ].tolist()
    )

    raise FileNotFoundError(
        "Some DDI images are missing."
    )


# ============================================================
# STRICT MAPPING
# ============================================================

df["ham_class"] = (
    df["disease"].map(
        DDI_TO_HAM
    )
)

mapped = df[
    df["ham_class"].notna()
].copy()

excluded = df[
    df["ham_class"].isna()
].copy()

print(
    "\nMapped images:",
    len(mapped)
)

print(
    "Excluded images:",
    len(excluded)
)


# ============================================================
# MAPPED CLASS DISTRIBUTION
# ============================================================

class_distribution = (
    mapped[
        "ham_class"
    ]
    .value_counts()
    .reindex(CLASS_NAMES)
    .fillna(0)
    .astype(int)
)

print(
    "\nMapped class distribution:"
)

print(
    class_distribution
)


# ============================================================
# SKIN-TONE MAPPING
# ============================================================

tone_map = {

    "12":
        "Fitzpatrick I-II",

    "34":
        "Fitzpatrick III-IV",

    "56":
        "Fitzpatrick V-VI",
}

mapped[
    "skin_tone_group"
] = (
    mapped["skin_tone"]
    .map(tone_map)
)

unknown_tones = mapped[
    mapped["skin_tone_group"].isna()
]

if len(unknown_tones) > 0:

    print(
        "\nWARNING: Unknown skin-tone codes:"
    )

    print(
        unknown_tones[
            "skin_tone"
        ].unique()
    )

    raise ValueError(
        "Unknown skin-tone values found."
    )


print(
    "\nSkin-tone distribution:"
)

print(
    mapped[
        "skin_tone_group"
    ]
    .value_counts()
)


# ============================================================
# SAVE STRICT DATASET
# ============================================================

mapped.to_csv(
    REPORT_DIR /
    "ddi_strict_7class_eval.csv",
    index=False
)

excluded.to_csv(
    REPORT_DIR /
    "ddi_excluded_images.csv",
    index=False
)


# ============================================================
# MAPPING SUMMARY
# ============================================================

mapping_summary = (
    mapped
    .groupby(
        [
            "ham_class",
            "disease"
        ]
    )
    .size()
    .reset_index(
        name="count"
    )
)

mapping_summary.to_csv(
    REPORT_DIR /
    "ddi_mapping_summary.csv",
    index=False
)


# ============================================================
# DATASET
# ============================================================

dataset = DDIDataset(
    mapped
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)


# ============================================================
# BUILD MODELS
# ============================================================

model_objects = {

    "ResNet-50":
        build_resnet(),

    "EfficientNet-B0":
        build_efficientnet(),

    "Swin-Tiny":
        build_swin()
}


# ============================================================
# LOAD + INFERENCE
# ============================================================

prediction_tables = []

for model_name, model in model_objects.items():

    model = load_checkpoint(
        model,
        CHECKPOINTS[
            model_name
        ],
        model_name
    )

    predictions = run_inference(
        model,
        loader,
        model_name
    )

    safe_name = (
        model_name
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    predictions.to_csv(
        REPORT_DIR /
        f"{safe_name}_ddi_predictions.csv",
        index=False
    )

    prediction_tables.append(
        predictions
    )

    # Free GPU memory
    del model

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================
# COMBINE PREDICTIONS
# ============================================================

all_predictions = pd.concat(
    prediction_tables,
    ignore_index=True
)

all_predictions.to_csv(
    REPORT_DIR /
    "ddi_all_model_predictions.csv",
    index=False
)


# ============================================================
# OVERALL METRICS
# ============================================================

overall_rows = []

for model_name in (
    all_predictions[
        "model"
    ].unique()
):

    temp = all_predictions[
        all_predictions["model"]
        == model_name
    ].copy()

    y_true = temp[
        "true_class"
    ].map(
        CLASS_TO_IDX
    )

    y_pred = temp[
        "pred_class"
    ].map(
        CLASS_TO_IDX
    )

    metrics = calculate_metrics(
        y_true,
        y_pred
    )

    metrics.update({

        "model":
            model_name,

        "n":
            len(temp)
    })

    overall_rows.append(
        metrics
    )


overall_df = pd.DataFrame(
    overall_rows
)

overall_df = overall_df[
    [
        "model",
        "n",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall"
    ]
]

overall_df.to_csv(
    REPORT_DIR /
    "ddi_overall_metrics.csv",
    index=False
)

print("\n" + "=" * 75)
print("OVERALL RESULTS")
print("=" * 75)

print(
    overall_df.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# ============================================================
# SKIN-TONE SUBGROUP METRICS
# ============================================================

tone_order = [

    "Fitzpatrick I-II",

    "Fitzpatrick III-IV",

    "Fitzpatrick V-VI"
]

tone_rows = []

for model_name in (
    all_predictions[
        "model"
    ].unique()
):

    model_predictions = (
        all_predictions[
            all_predictions["model"]
            == model_name
        ]
        .merge(
            mapped[
                [
                    "DDI_file",
                    "skin_tone_group"
                ]
            ],
            on="DDI_file",
            how="left"
        )
    )

    for tone in tone_order:

        temp = model_predictions[
            model_predictions[
                "skin_tone_group"
            ]
            == tone
        ].copy()

        if len(temp) == 0:
            continue

        y_true = temp[
            "true_class"
        ].map(
            CLASS_TO_IDX
        )

        y_pred = temp[
            "pred_class"
        ].map(
            CLASS_TO_IDX
        )

        metrics = calculate_metrics(
            y_true,
            y_pred
        )

        metrics.update({

            "model":
                model_name,

            "skin_tone_group":
                tone,

            "n":
                len(temp)
        })

        tone_rows.append(
            metrics
        )


tone_df = pd.DataFrame(
    tone_rows
)

tone_df = tone_df[
    [
        "model",
        "skin_tone_group",
        "n",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall"
    ]
]

tone_df.to_csv(
    REPORT_DIR /
    "ddi_skin_tone_metrics.csv",
    index=False
)

print("\n" + "=" * 75)
print("SKIN-TONE RESULTS")
print("=" * 75)

print(
    tone_df.to_string(
        index=False,
        float_format=lambda x:
            f"{x:.4f}"
    )
)


# ============================================================
# PER-CLASS METRICS
# ============================================================

per_class_rows = []

for model_name in (
    all_predictions[
        "model"
    ].unique()
):

    model_predictions = (
        all_predictions[
            all_predictions["model"]
            == model_name
        ]
        .merge(
            mapped[
                [
                    "DDI_file",
                    "skin_tone_group"
                ]
            ],
            on="DDI_file",
            how="left"
        )
    )

    for tone in tone_order:

        temp = model_predictions[
            model_predictions[
                "skin_tone_group"
            ]
            == tone
        ].copy()

        if len(temp) == 0:
            continue

        y_true = (
            temp["true_class"]
            .map(CLASS_TO_IDX)
            .values
        )

        y_pred = (
            temp["pred_class"]
            .map(CLASS_TO_IDX)
            .values
        )

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=list(
                range(
                    len(CLASS_NAMES)
                )
            )
        )

        for cls in CLASS_NAMES:

            cls_idx = CLASS_TO_IDX[
                cls
            ]

            support = int(
                cm[cls_idx, :].sum()
            )

            tp = int(
                cm[
                    cls_idx,
                    cls_idx
                ]
            )

            fp = int(
                cm[
                    :,
                    cls_idx
                ].sum()
                - tp
            )

            fn = int(
                cm[
                    cls_idx,
                    :
                ].sum()
                - tp
            )

            precision = (
                tp /
                (tp + fp)
                if (tp + fp) > 0
                else 0.0
            )

            recall = (
                tp /
                (tp + fn)
                if (tp + fn) > 0
                else 0.0
            )

            f1 = (
                2 *
                precision *
                recall /
                (precision + recall)
                if
                (precision + recall) > 0
                else 0.0
            )

            per_class_rows.append({

                "model":
                    model_name,

                "skin_tone_group":
                    tone,

                "class":
                    cls,

                "support":
                    support,

                "precision":
                    precision,

                "recall":
                    recall,

                "f1":
                    f1
            })


per_class_df = pd.DataFrame(
    per_class_rows
)

per_class_df.to_csv(
    REPORT_DIR /
    "ddi_per_class_skin_tone_metrics.csv",
    index=False
)


# ============================================================
# CONFUSION MATRICES
# ============================================================

for model_name in (
    all_predictions[
        "model"
    ].unique()
):

    model_predictions = (
        all_predictions[
            all_predictions["model"]
            == model_name
        ]
        .merge(
            mapped[
                [
                    "DDI_file",
                    "skin_tone_group"
                ]
            ],
            on="DDI_file",
            how="left"
        )
    )

    for tone in tone_order:

        temp = model_predictions[
            model_predictions[
                "skin_tone_group"
            ]
            == tone
        ]

        if len(temp) == 0:
            continue

        y_true = (
            temp["true_class"]
            .map(CLASS_TO_IDX)
        )

        y_pred = (
            temp["pred_class"]
            .map(CLASS_TO_IDX)
        )

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=list(
                range(7)
            )
        )

        plt.figure(
            figsize=(8, 7)
        )

        plt.imshow(
            cm
        )

        plt.xticks(
            range(7),
            CLASS_NAMES,
            rotation=45
        )

        plt.yticks(
            range(7),
            CLASS_NAMES
        )

        plt.xlabel(
            "Predicted"
        )

        plt.ylabel(
            "True"
        )

        plt.title(
            f"{model_name} - {tone}"
        )

        for i in range(7):

            for j in range(7):

                plt.text(
                    j,
                    i,
                    str(
                        cm[i, j]
                    ),
                    ha="center",
                    va="center"
                )

        plt.tight_layout()

        safe_model = (
            model_name
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        safe_tone = (
            tone
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        output_path = (
            FIG_DIR /
            f"{safe_model}_"
            f"{safe_tone}_"
            f"confusion_matrix.png"
        )

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


# ============================================================
# MACRO-F1 BY SKIN TONE
# ============================================================

plt.figure(
    figsize=(10, 6)
)

for model_name in (
    tone_df["model"].unique()
):

    temp = tone_df[
        tone_df["model"]
        == model_name
    ].copy()

    temp = temp.set_index(
        "skin_tone_group"
    )

    values = [

        temp.loc[
            tone,
            "macro_f1"
        ]
        if tone in temp.index
        else np.nan

        for tone in tone_order
    ]

    plt.plot(
        tone_order,
        values,
        marker="o",
        label=model_name
    )

plt.xlabel(
    "Skin-tone group"
)

plt.ylabel(
    "Macro-F1"
)

plt.title(
    "DDI Macro-F1 Across Fitzpatrick Skin-Tone Groups"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    FIG_DIR /
    "ddi_macro_f1_by_skin_tone.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# ACCURACY BY SKIN TONE
# ============================================================

plt.figure(
    figsize=(10, 6)
)

for model_name in (
    tone_df["model"].unique()
):

    temp = tone_df[
        tone_df["model"]
        == model_name
    ].copy()

    temp = temp.set_index(
        "skin_tone_group"
    )

    values = [

        temp.loc[
            tone,
            "accuracy"
        ]
        if tone in temp.index
        else np.nan

        for tone in tone_order
    ]

    plt.plot(
        tone_order,
        values,
        marker="o",
        label=model_name
    )

plt.xlabel(
    "Skin-tone group"
)

plt.ylabel(
    "Accuracy"
)

plt.title(
    "DDI Accuracy Across Fitzpatrick Skin-Tone Groups"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    FIG_DIR /
    "ddi_accuracy_by_skin_tone.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# BALANCED ACCURACY BY SKIN TONE
# ============================================================

plt.figure(
    figsize=(10, 6)
)

for model_name in (
    tone_df["model"].unique()
):

    temp = tone_df[
        tone_df["model"]
        == model_name
    ].copy()

    temp = temp.set_index(
        "skin_tone_group"
    )

    values = [

        temp.loc[
            tone,
            "balanced_accuracy"
        ]
        if tone in temp.index
        else np.nan

        for tone in tone_order
    ]

    plt.plot(
        tone_order,
        values,
        marker="o",
        label=model_name
    )

plt.xlabel(
    "Skin-tone group"
)

plt.ylabel(
    "Balanced Accuracy"
)

plt.title(
    "DDI Balanced Accuracy Across Fitzpatrick Skin-Tone Groups"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    FIG_DIR /
    "ddi_balanced_accuracy_by_skin_tone.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# SKIN-TONE PERFORMANCE GAPS
# ============================================================

gap_rows = []

for model_name in (
    tone_df["model"].unique()
):

    temp = tone_df[
        tone_df["model"]
        == model_name
    ].copy()

    if not all(
        tone in temp[
            "skin_tone_group"
        ].values
        for tone in tone_order
    ):
        continue

    gap_rows.append({

        "model":
            model_name,

        "max_macro_f1":
            temp["macro_f1"].max(),

        "min_macro_f1":
            temp["macro_f1"].min(),

        "macro_f1_gap":
            (
                temp["macro_f1"].max()
                -
                temp["macro_f1"].min()
            ),

        "max_accuracy":
            temp["accuracy"].max(),

        "min_accuracy":
            temp["accuracy"].min(),

        "accuracy_gap":
            (
                temp["accuracy"].max()
                -
                temp["accuracy"].min()
            ),

        "max_balanced_accuracy":
            temp[
                "balanced_accuracy"
            ].max(),

        "min_balanced_accuracy":
            temp[
                "balanced_accuracy"
            ].min(),

        "balanced_accuracy_gap":
            (
                temp[
                    "balanced_accuracy"
                ].max()
                -
                temp[
                    "balanced_accuracy"
                ].min()
            )
    })


gap_df = pd.DataFrame(
    gap_rows
)

gap_df.to_csv(
    REPORT_DIR /
    "ddi_skin_tone_performance_gap.csv",
    index=False
)

print(
    "\n" + "=" * 75
)

print(
    "SKIN-TONE PERFORMANCE GAPS"
)

print(
    "=" * 75
)

if len(gap_df) > 0:

    print(
        gap_df.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.4f}"
        )
    )

else:

    print(
        "No complete skin-tone "
        "groups found."
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print(
    "\n" + "=" * 75
)

print(
    "FINAL DDI SKIN-TONE SUMMARY"
)

print(
    "=" * 75
)

print(
    f"Original DDI images : {len(df)}"
)

print(
    f"Strict mapped images: {len(mapped)}"
)

print(
    f"Excluded images     : {len(excluded)}"
)

print(
    "\nMapped class counts:"
)

print(
    class_distribution
)

print(
    "\nSkin-tone counts:"
)

print(
    mapped[
        "skin_tone_group"
    ].value_counts()
)

print(
    "\nReports saved to:"
)

print(
    REPORT_DIR
)

print(
    "\nDDI SKIN-TONE EVALUATION COMPLETE."
)