from pathlib import Path
import warnings
import io

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

import timm

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

TEST_CSV = ROOT / "splits" / "test.csv"

HAM1 = Path(
    r"D:\dataverse_files\HAM10000_images_part_1"
)

HAM2 = Path(
    r"D:\dataverse_files\HAM10000_images_part_2"
)

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

OUT_DIR = REPORT_DIR / "robustness"

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0

GLOBAL_SEED = 42

CLASSES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

CLASS_TO_IDX = {
    cls: i
    for i, cls in enumerate(CLASSES)
}


# ============================================================
# NORMALIZATION
# ============================================================

NORMALIZE = transforms.Normalize(
    mean=[
        0.485,
        0.456,
        0.406,
    ],
    std=[
        0.229,
        0.224,
        0.225,
    ],
)


# ============================================================
# IMAGE INDEX
# ============================================================

def build_image_index():

    image_index = {}

    for folder in [HAM1, HAM2]:

        if not folder.exists():

            raise FileNotFoundError(
                f"Image folder not found:\n{folder}"
            )

        for path in folder.iterdir():

            if not path.is_file():
                continue

            if path.suffix.lower() not in [
                ".jpg",
                ".jpeg",
                ".png",
            ]:
                continue

            image_index[path.stem] = path

    print(
        f"Indexed images: {len(image_index)}"
    )

    return image_index


# ============================================================
# TEST DATA
# ============================================================

def load_test_data():

    df = pd.read_csv(TEST_CSV)

    required = [
        "image_id",
        "dx",
    ]

    for col in required:

        if col not in df.columns:

            raise ValueError(
                f"Missing column '{col}' "
                f"in {TEST_CSV}"
            )

    df = df[
        df["dx"].isin(CLASSES)
    ].copy()

    df["label_idx"] = (
        df["dx"]
        .map(CLASS_TO_IDX)
        .astype(int)
    )

    return df.reset_index(
        drop=True
    )


# ============================================================
# CORRUPTIONS
# ============================================================

def apply_corruption(
    image,
    corruption,
    severity,
    image_index,
):
    """
    Apply deterministic corruption.

    image_index is used only for deterministic
    per-image Gaussian noise.
    """

    # --------------------------------------------------------
    # CLEAN
    # --------------------------------------------------------

    if corruption == "clean":

        return image

    # --------------------------------------------------------
    # BRIGHTNESS
    # --------------------------------------------------------

    if corruption == "brightness":

        factors = {
            1: 0.80,
            2: 0.60,
            3: 0.40,
        }

        return ImageEnhance.Brightness(
            image
        ).enhance(
            factors[severity]
        )

    # --------------------------------------------------------
    # CONTRAST
    # --------------------------------------------------------

    if corruption == "contrast":

        factors = {
            1: 0.80,
            2: 0.60,
            3: 0.40,
        }

        return ImageEnhance.Contrast(
            image
        ).enhance(
            factors[severity]
        )

    # --------------------------------------------------------
    # BLUR
    # --------------------------------------------------------

    if corruption == "blur":

        radii = {
            1: 1.0,
            2: 2.0,
            3: 4.0,
        }

        return image.filter(
            ImageFilter.GaussianBlur(
                radius=radii[severity]
            )
        )

    # --------------------------------------------------------
    # GAUSSIAN NOISE
    # --------------------------------------------------------

    if corruption == "noise":

        sigma = {
            1: 10.0,
            2: 20.0,
            3: 35.0,
        }[severity]

        arr = np.asarray(
            image
        ).astype(
            np.float32
        )

        # Different but reproducible noise
        # for every image and severity.
        seed = (
            GLOBAL_SEED
            + image_index * 1000
            + severity
        )

        rng = np.random.default_rng(
            seed
        )

        noise = rng.normal(
            loc=0.0,
            scale=sigma,
            size=arr.shape,
        )

        arr = np.clip(
            arr + noise,
            0,
            255,
        ).astype(
            np.uint8
        )

        return Image.fromarray(
            arr
        )

    # --------------------------------------------------------
    # JPEG COMPRESSION
    # --------------------------------------------------------

    if corruption == "jpeg":

        quality = {
            1: 70,
            2: 40,
            3: 15,
        }[severity]

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=quality,
        )

        buffer.seek(0)

        return Image.open(
            buffer
        ).convert("RGB")

    # --------------------------------------------------------
    # HORIZONTAL FLIP
    # --------------------------------------------------------

    if corruption == "flip":

        return image.transpose(
            Image.Transpose.FLIP_LEFT_RIGHT
        )

    raise ValueError(
        f"Unknown corruption: {corruption}"
    )


# ============================================================
# DATASET
# ============================================================

class RobustnessDataset(
    Dataset
):

    def __init__(
        self,
        dataframe,
        image_index,
        corruption="clean",
        severity=0,
    ):

        self.df = (
            dataframe.reset_index(
                drop=True
            )
        )

        self.image_index = (
            image_index
        )

        self.corruption = corruption
        self.severity = severity

    def __len__(self):

        return len(self.df)

    def __getitem__(
        self,
        idx,
    ):

        row = self.df.iloc[idx]

        image_id = str(
            row["image_id"]
        )

        label = int(
            row["label_idx"]
        )

        if image_id not in self.image_index:

            raise FileNotFoundError(
                f"Image not found: "
                f"{image_id}"
            )

        image = Image.open(
            self.image_index[
                image_id
            ]
        ).convert("RGB")

        # ----------------------------------------------------
        # IMPORTANT:
        # Same resize as official test evaluation
        # ----------------------------------------------------

        image = image.resize(
            (
                IMAGE_SIZE,
                IMAGE_SIZE,
            ),
            Image.Resampling.BILINEAR,
        )

        image = apply_corruption(
            image,
            self.corruption,
            self.severity,
            idx,
        )

        tensor = transforms.ToTensor()(
            image
        )

        tensor = NORMALIZE(
            tensor
        )

        return (
            tensor,
            label,
            image_id,
        )


# ============================================================
# MODEL BUILDERS
# ============================================================

def load_state_dict_cpu(
    checkpoint_path
):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(
        checkpoint,
        dict,
    ):

        if (
            "model_state_dict"
            in checkpoint
        ):

            state_dict = (
                checkpoint[
                    "model_state_dict"
                ]
            )

        elif (
            "state_dict"
            in checkpoint
        ):

            state_dict = (
                checkpoint[
                    "state_dict"
                ]
            )

        else:

            state_dict = checkpoint

    else:

        state_dict = checkpoint

    cleaned = {}

    for key, value in state_dict.items():

        new_key = key

        if new_key.startswith(
            "module."
        ):

            new_key = new_key[
                len("module.") :
            ]

        cleaned[
            new_key
        ] = value

    return cleaned


def build_resnet():

    model = timm.create_model(
        "resnet50",
        pretrained=False,
        num_classes=7,
    )

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(
            model.fc.in_features,
            7,
        ),
    )

    state_dict = load_state_dict_cpu(
        MODEL_DIR /
        "resnet50_baseline_best.pth"
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    return model


def build_efficientnet():

    model = models.efficientnet_b0(
        weights=None
    )

    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(
            model.classifier[1].in_features,
            7,
        ),
    )

    state_dict = load_state_dict_cpu(
        MODEL_DIR /
        "efficientnet_b0_baseline_best.pth"
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    return model


def build_swin():

    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=7,
    )

    state_dict = load_state_dict_cpu(
        MODEL_DIR /
        "swin_t_baseline_best.pth"
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(
    model,
    model_name,
    dataset,
    corruption,
    severity,
):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    y_true = []
    y_pred = []
    y_prob = []

    with torch.inference_mode():

        for (
            images,
            labels,
            image_ids,
        ) in loader:

            images = images.to(
                DEVICE,
                non_blocking=True,
            )

            outputs = model(
                images
            )

            probabilities = (
                torch.softmax(
                    outputs,
                    dim=1,
                )
            )

            predictions = (
                torch.argmax(
                    probabilities,
                    dim=1,
                )
            )

            y_true.extend(
                labels.numpy().tolist()
            )

            y_pred.extend(
                predictions
                .cpu()
                .numpy()
                .tolist()
            )

            y_prob.append(
                probabilities
                .cpu()
                .numpy()
            )

    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=int,
    )

    y_prob = np.concatenate(
        y_prob,
        axis=0,
    )

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            y_pred,
        )
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    try:

        macro_auroc = (
            roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="macro",
                labels=list(
                    range(
                        len(CLASSES)
                    )
                ),
            )
        )

    except ValueError:

        macro_auroc = np.nan

    print(
        f"{model_name:18s} | "
        f"{corruption:12s} | "
        f"severity={severity} | "
        f"Acc={accuracy:.4f} | "
        f"BA={balanced_accuracy:.4f} | "
        f"F1={macro_f1:.4f} | "
        f"AUROC={macro_auroc:.4f}"
    )

    return {
        "model": model_name,
        "corruption": corruption,
        "severity": severity,
        "accuracy": accuracy,
        "balanced_accuracy":
            balanced_accuracy,
        "macro_f1": macro_f1,
        "macro_auroc":
            macro_auroc,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("FINAL ROBUSTNESS ANALYSIS")
    print("=" * 80)

    print(
        f"Device: {DEVICE}"
    )

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------

    image_index = (
        build_image_index()
    )

    test_df = load_test_data()

    print(
        f"Test images: {len(test_df)}"
    )

    # --------------------------------------------------------
    # MODELS
    # --------------------------------------------------------

    print(
        "\nLoading models..."
    )

    models_dict = {
        "ResNet-50":
            build_resnet(),

        "EfficientNet-B0":
            build_efficientnet(),

        "Swin-Tiny":
            build_swin(),
    }

    # --------------------------------------------------------
    # ROBUSTNESS CONDITIONS
    # --------------------------------------------------------

    conditions = [
        ("clean", 0),

        ("brightness", 1),
        ("brightness", 2),
        ("brightness", 3),

        ("contrast", 1),
        ("contrast", 2),
        ("contrast", 3),

        ("blur", 1),
        ("blur", 2),
        ("blur", 3),

        ("noise", 1),
        ("noise", 2),
        ("noise", 3),

        ("jpeg", 1),
        ("jpeg", 2),
        ("jpeg", 3),

        # Flip has no meaningful severity.
        ("flip", 1),
    ]

    results = []

    # --------------------------------------------------------
    # EVALUATE
    # --------------------------------------------------------

    for (
        corruption,
        severity,
    ) in conditions:

        print(
            "\n" + "=" * 80
        )

        print(
            f"{corruption.upper()} "
            f"| severity={severity}"
        )

        print(
            "=" * 80
        )

        dataset = RobustnessDataset(
            test_df,
            image_index,
            corruption=corruption,
            severity=severity,
        )

        for (
            model_name,
            model,
        ) in models_dict.items():

            result = evaluate_model(
                model,
                model_name,
                dataset,
                corruption,
                severity,
            )

            results.append(
                result
            )

    # --------------------------------------------------------
    # RESULTS DF
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    # --------------------------------------------------------
    # CLEAN BASELINE
    # --------------------------------------------------------

    clean = results_df[
        results_df["corruption"]
        == "clean"
    ][
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "macro_auroc",
        ]
    ].rename(
        columns={
            "accuracy":
                "clean_accuracy",

            "balanced_accuracy":
                "clean_balanced_accuracy",

            "macro_f1":
                "clean_macro_f1",

            "macro_auroc":
                "clean_macro_auroc",
        }
    )

    # --------------------------------------------------------
    # MERGE
    # --------------------------------------------------------

    final_df = results_df.merge(
        clean,
        on="model",
        how="left",
    )

    final_df[
        "accuracy_drop"
    ] = (
        final_df["clean_accuracy"]
        - final_df["accuracy"]
    )

    final_df[
        "balanced_accuracy_drop"
    ] = (
        final_df["clean_balanced_accuracy"]
        - final_df[
            "balanced_accuracy"
        ]
    )

    final_df[
        "macro_f1_drop"
    ] = (
        final_df["clean_macro_f1"]
        - final_df["macro_f1"]
    )

    final_df[
        "macro_auroc_drop"
    ] = (
        final_df["clean_macro_auroc"]
        - final_df["macro_auroc"]
    )

    # --------------------------------------------------------
    # SAVE RAW RESULTS
    # --------------------------------------------------------

    results_path = (
        REPORT_DIR /
        "final_robustness_results.csv"
    )

    final_df.to_csv(
        results_path,
        index=False,
    )

    # --------------------------------------------------------
    # WORST MACRO-F1
    # --------------------------------------------------------

    worst_rows = []

    for model_name in models_dict:

        temp = final_df[
            (
                final_df["model"]
                == model_name
            )
            & (
                final_df["corruption"]
                != "clean"
            )
        ]

        idx = temp[
            "macro_f1"
        ].idxmin()

        worst_rows.append(
            temp.loc[idx]
        )

    worst_df = pd.DataFrame(
        worst_rows
    )

    worst_path = (
        REPORT_DIR /
        "robustness_worst_cases.csv"
    )

    worst_df.to_csv(
        worst_path,
        index=False,
    )

    # --------------------------------------------------------
    # MEAN PERFORMANCE BY CORRUPTION
    # --------------------------------------------------------

    corruption_summary = (
        final_df[
            final_df["corruption"]
            != "clean"
        ]
        .groupby(
            [
                "model",
                "corruption",
            ]
        )
        .agg(
            mean_accuracy=(
                "accuracy",
                "mean",
            ),
            mean_balanced_accuracy=(
                "balanced_accuracy",
                "mean",
            ),
            mean_macro_f1=(
                "macro_f1",
                "mean",
            ),
            mean_auroc=(
                "macro_auroc",
                "mean",
            ),
            mean_accuracy_drop=(
                "accuracy_drop",
                "mean",
            ),
            mean_macro_f1_drop=(
                "macro_f1_drop",
                "mean",
            ),
        )
        .reset_index()
    )

    corruption_path = (
        REPORT_DIR /
        "robustness_by_corruption.csv"
    )

    corruption_summary.to_csv(
        corruption_path,
        index=False,
    )

    # --------------------------------------------------------
    # SEVERITY SUMMARY
    # --------------------------------------------------------

    severity_summary = (
        final_df[
            final_df["corruption"]
            != "clean"
        ]
        .groupby(
            [
                "model",
                "corruption",
                "severity",
            ]
        )
        .agg(
            accuracy=(
                "accuracy",
                "mean",
            ),
            balanced_accuracy=(
                "balanced_accuracy",
                "mean",
            ),
            macro_f1=(
                "macro_f1",
                "mean",
            ),
            macro_auroc=(
                "macro_auroc",
                "mean",
            ),
            accuracy_drop=(
                "accuracy_drop",
                "mean",
            ),
            balanced_accuracy_drop=(
                "balanced_accuracy_drop",
                "mean",
            ),
            macro_f1_drop=(
                "macro_f1_drop",
                "mean",
            ),
            macro_auroc_drop=(
                "macro_auroc_drop",
                "mean",
            ),
        )
        .reset_index()
    )

    severity_path = (
        REPORT_DIR /
        "robustness_by_severity.csv"
    )

    severity_summary.to_csv(
        severity_path,
        index=False,
    )

    # --------------------------------------------------------
    # PRINT CLEAN BASELINE
    # --------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "CLEAN BASELINE CHECK"
    )

    print(
        "=" * 80
    )

    print(
        clean.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # PRINT WORST CASES
    # --------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "WORST MACRO-F1 CASE"
    )

    print(
        "=" * 80
    )

    print(
        worst_df[
            [
                "model",
                "corruption",
                "severity",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "accuracy_drop",
                "macro_f1_drop",
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # PRINT CORRUPTION SUMMARY
    # --------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "MEAN PERFORMANCE BY CORRUPTION"
    )

    print(
        "=" * 80
    )

    print(
        corruption_summary.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # SAVE COMPLETE
    # --------------------------------------------------------

    print(
        "\nSaved:"
    )

    print(
        results_path
    )

    print(
        worst_path
    )

    print(
        corruption_path
    )

    print(
        severity_path
    )

    print(
        "\nFINAL ROBUSTNESS ANALYSIS COMPLETE"
    )


if __name__ == "__main__":
    main()