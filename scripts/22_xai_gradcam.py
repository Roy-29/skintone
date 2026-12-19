from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torchvision import models, transforms
import timm

from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

TEST_CSV = ROOT / "splits" / "test.csv"

HAM1 = Path(r"D:\dataverse_files\HAM10000_images_part_1")
HAM2 = Path(r"D:\dataverse_files\HAM10000_images_part_2")

# Root folder contains a nested folder with actual masks
MASK_DIR = Path(
    r"D:\dataverse_files\HAM10000_segmentations_lesion_tschandl"
)

MODEL_DIR = ROOT / "models"

OUT_DIR = ROOT / "reports" / "xai"
EXAMPLE_DIR = OUT_DIR / "examples"

OUT_DIR.mkdir(parents=True, exist_ok=True)
EXAMPLE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 224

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
    cls: idx for idx, cls in enumerate(CLASSES)
}

IDX_TO_CLASS = {
    idx: cls for idx, cls in enumerate(CLASSES)
}

# Initial validation run:
# maximum 20 images per class
MAX_PER_CLASS = 20

# Grad-CAM threshold
MASK_THRESHOLD = 0.5


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# IMAGE FINDER
# ============================================================

def find_image(image_id):
    """
    Find HAM10000 image in either image-part directory.
    """

    candidates = [
        HAM1 / f"{image_id}.jpg",
        HAM2 / f"{image_id}.jpg",
        HAM1 / f"{image_id}.jpeg",
        HAM2 / f"{image_id}.jpeg",
        HAM1 / f"{image_id}.png",
        HAM2 / f"{image_id}.png",
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Image not found: {image_id}"
    )


# ============================================================
# MASK FINDER
# ============================================================

def find_mask(image_id):
    """
    Find HAM10000 lesion segmentation mask recursively.

    Actual structure:

    HAM10000_segmentations_lesion_tschandl/
        HAM10000_segmentations_lesion_tschandl/
            ISIC_xxxxxxx_segmentation.png
    """

    # Exact expected filename
    target_name = f"{image_id}_segmentation.png"

    matches = list(
        MASK_DIR.rglob(target_name)
    )

    if matches:
        return matches[0]

    # Fallback search
    matches = list(
        MASK_DIR.rglob(f"{image_id}*")
    )

    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Mask not found for {image_id}\n"
        f"Searched inside: {MASK_DIR}"
    )


# ============================================================
# MODEL BUILDERS
# ============================================================

def build_resnet():
    """
    Build ResNet-50 exactly in the same framework/config
    used for the trained checkpoint.
    """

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

    checkpoint_path = (
        MODEL_DIR /
        "resnet50_baseline_best.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
    )

    state = checkpoint.get(
        "model_state_dict",
        checkpoint,
    )

    model.load_state_dict(
        state,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    # Grad-CAM++ target layer
    target_layer = model.layer4[-1]

    return model, target_layer


def build_efficientnet():
    """
    Build EfficientNet-B0 using torchvision because the
    trained checkpoint was created using torchvision.
    """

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

    checkpoint_path = (
        MODEL_DIR /
        "efficientnet_b0_baseline_best.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
    )

    state = checkpoint.get(
        "model_state_dict",
        checkpoint,
    )

    model.load_state_dict(
        state,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    # Grad-CAM++ target layer
    target_layer = model.features[-1]

    return model, target_layer


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

    df = pd.read_csv(TEST_CSV)

    print("\nTest CSV columns:")
    print(df.columns.tolist())

    # Find diagnosis column
    if "dx" in df.columns:
        label_col = "dx"
    elif "label" in df.columns:
        label_col = "label"
    elif "class" in df.columns:
        label_col = "class"
    else:
        raise ValueError(
            "Could not find diagnosis column.\n"
            "Expected one of: dx / label / class"
        )

    if "image_id" not in df.columns:
        raise ValueError(
            "test.csv must contain image_id column."
        )

    df = df[
        df[label_col].isin(CLASSES)
    ].copy()

    df["true_label"] = df[label_col].astype(str)

    # Keep limited number per class for initial run
    if MAX_PER_CLASS is not None:

        pieces = []

        for cls in CLASSES:

            temp = df[
                df["true_label"] == cls
            ].copy()

            if len(temp) > MAX_PER_CLASS:
                temp = temp.iloc[
                    :MAX_PER_CLASS
                ]

            pieces.append(temp)

        df = pd.concat(
            pieces,
            ignore_index=True,
        )

    return df


# ============================================================
# MASK PROCESSING
# ============================================================

def load_mask(mask_path):

    mask = Image.open(
        mask_path
    ).convert("L")

    mask = mask.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.NEAREST,
    )

    mask = np.asarray(
        mask
    ).astype(np.float32) / 255.0

    mask = (
        mask >= MASK_THRESHOLD
    ).astype(np.uint8)

    return mask


# ============================================================
# METRICS
# ============================================================

def dice_score(
    pred_mask,
    true_mask,
):

    pred_mask = pred_mask.astype(bool)
    true_mask = true_mask.astype(bool)

    intersection = np.logical_and(
        pred_mask,
        true_mask,
    ).sum()

    denominator = (
        pred_mask.sum()
        + true_mask.sum()
    )

    if denominator == 0:
        return 1.0

    return (
        2.0 * intersection
    ) / denominator


def iou_score(
    pred_mask,
    true_mask,
):

    pred_mask = pred_mask.astype(bool)
    true_mask = true_mask.astype(bool)

    intersection = np.logical_and(
        pred_mask,
        true_mask,
    ).sum()

    union = np.logical_or(
        pred_mask,
        true_mask,
    ).sum()

    if union == 0:
        return 1.0

    return intersection / union


# ============================================================
# XAI PROCESSING
# ============================================================

def process_model(
    model_name,
    model,
    target_layer,
    df,
):

    print("\n" + "=" * 80)
    print(model_name)
    print("=" * 80)

    cam = GradCAMPlusPlus(
        model=model,
        target_layers=[
            target_layer
        ],
    )

    results = []

    safe_model_name = (
        model_name
        .replace("-", "_")
        .replace(" ", "_")
    )

    model_dir = (
        EXAMPLE_DIR /
        safe_model_name
    )

    correct_dir = (
        model_dir / "correct"
    )

    wrong_dir = (
        model_dir / "wrong"
    )

    correct_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    wrong_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Limit saved visual examples
    MAX_CORRECT_EXAMPLES = 20
    MAX_WRONG_EXAMPLES = 20

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc=f"{model_name} XAI",
    ):

        image_id = str(
            row["image_id"]
        )

        true_label = str(
            row["true_label"]
        )

        # ----------------------------------------------------
        # FIND FILES
        # ----------------------------------------------------

        image_path = find_image(
            image_id
        )

        mask_path = find_mask(
            image_id
        )

        # ----------------------------------------------------
        # LOAD IMAGE
        # ----------------------------------------------------

        original = Image.open(
            image_path
        ).convert("RGB")

        original_resized = (
            original.resize(
                (
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ),
                Image.Resampling.BILINEAR,
            )
        )

        rgb = (
            np.asarray(
                original_resized
            ).astype(np.float32)
            / 255.0
        )

        input_tensor = (
            transform(
                original
            )
            .unsqueeze(0)
            .to(DEVICE)
        )

        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        with torch.no_grad():

            output = model(
                input_tensor
            )

            probabilities = (
                torch.softmax(
                    output,
                    dim=1,
                )
            )

        pred_idx = int(
            torch.argmax(
                probabilities,
                dim=1,
            ).item()
        )

        pred_label = (
            IDX_TO_CLASS[
                pred_idx
            ]
        )

        confidence = float(
            probabilities[
                0,
                pred_idx
            ].item()
        )

        # ----------------------------------------------------
        # GRAD-CAM++
        # ----------------------------------------------------

        targets = [
            ClassifierOutputTarget(
                pred_idx
            )
        ]

        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=targets,
        )[0]

        cam_map = np.asarray(
            grayscale_cam
        ).astype(np.float32)

        # CAM activation threshold
        cam_binary = (
            cam_map >= MASK_THRESHOLD
        ).astype(np.uint8)

        # ----------------------------------------------------
        # TRUE LESION MASK
        # ----------------------------------------------------

        true_mask = load_mask(
            mask_path
        )

        # ----------------------------------------------------
        # XAI METRICS
        # ----------------------------------------------------

        dice = dice_score(
            cam_binary,
            true_mask,
        )

        iou = iou_score(
            cam_binary,
            true_mask,
        )

        is_correct = (
            pred_label == true_label
        )

        # ----------------------------------------------------
        # SAVE EXAMPLE
        # ----------------------------------------------------

        if is_correct:

            existing_count = len(
                list(
                    correct_dir.glob(
                        "*.jpg"
                    )
                )
            )

            should_save = (
                existing_count
                < MAX_CORRECT_EXAMPLES
            )

            target_folder = (
                correct_dir
            )

        else:

            existing_count = len(
                list(
                    wrong_dir.glob(
                        "*.jpg"
                    )
                )
            )

            should_save = (
                existing_count
                < MAX_WRONG_EXAMPLES
            )

            target_folder = (
                wrong_dir
            )

        if should_save:

            # CAM overlay
            overlay = show_cam_on_image(
                rgb,
                cam_map,
                use_rgb=True,
            )

            # ------------------------------------------------
            # 3 PANEL
            #
            # [original | Grad-CAM++ | mask]
            # ------------------------------------------------

            panel = np.zeros(
                (
                    IMAGE_SIZE,
                    IMAGE_SIZE * 3,
                    3,
                ),
                dtype=np.uint8,
            )

            # Original
            panel[
                :,
                :IMAGE_SIZE
            ] = (
                rgb * 255
            ).astype(np.uint8)

            # CAM
            panel[
                :,
                IMAGE_SIZE:IMAGE_SIZE * 2
            ] = overlay

            # Ground-truth mask
            mask_rgb = np.stack(
                [
                    true_mask * 255,
                    true_mask * 255,
                    true_mask * 255,
                ],
                axis=-1,
            ).astype(np.uint8)

            panel[
                :,
                IMAGE_SIZE * 2:
            ] = mask_rgb

            status = (
                "correct"
                if is_correct
                else "wrong"
            )

            filename = (
                f"{image_id}"
                f"_true-{true_label}"
                f"_pred-{pred_label}"
                f"_conf-{confidence:.3f}"
                f"_dice-{dice:.3f}"
                f"_iou-{iou:.3f}"
                f"_{status}.jpg"
            )

            Image.fromarray(
                panel
            ).save(
                target_folder / filename,
                quality=95,
            )

        # ----------------------------------------------------
        # SAVE RESULT ROW
        # ----------------------------------------------------

        results.append(
            {
                "model": model_name,
                "image_id": image_id,
                "true_label": true_label,
                "pred_label": pred_label,
                "correct": is_correct,
                "confidence": confidence,
                "dice": dice,
                "iou": iou,
            }
        )

    # Release Grad-CAM hooks
    try:
        cam.activations_and_grads.release()
    except Exception:
        pass

    return pd.DataFrame(results)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("XAI ANALYSIS - GRAD-CAM++")
    print("=" * 80)

    print(
        f"Device: {DEVICE}"
    )

    if torch.cuda.is_available():

        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    # --------------------------------------------------------
    # LOAD TEST DATA
    # --------------------------------------------------------

    test_df = load_test_data()

    print(
        f"\nXAI images: {len(test_df)}"
    )

    print(
        "\nClass distribution:"
    )

    print(
        test_df[
            "true_label"
        ]
        .value_counts()
        .sort_index()
    )

    # --------------------------------------------------------
    # RESNET-50
    # --------------------------------------------------------

    print(
        "\nLoading ResNet-50..."
    )

    resnet, resnet_layer = (
        build_resnet()
    )

    resnet_results = (
        process_model(
            "ResNet-50",
            resnet,
            resnet_layer,
            test_df,
        )
    )

    del resnet

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # EFFICIENTNET-B0
    # --------------------------------------------------------

    print(
        "\nLoading EfficientNet-B0..."
    )

    efficientnet, efficientnet_layer = (
        build_efficientnet()
    )

    efficientnet_results = (
        process_model(
            "EfficientNet-B0",
            efficientnet,
            efficientnet_layer,
            test_df,
        )
    )

    del efficientnet

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # COMBINE
    # --------------------------------------------------------

    results = pd.concat(
        [
            resnet_results,
            efficientnet_results,
        ],
        ignore_index=True,
    )

    # --------------------------------------------------------
    # OVERALL METRICS
    # --------------------------------------------------------

    overall = (
        results
        .groupby("model")
        .agg(
            images=(
                "image_id",
                "count",
            ),
            accuracy=(
                "correct",
                "mean",
            ),
            mean_dice=(
                "dice",
                "mean",
            ),
            median_dice=(
                "dice",
                "median",
            ),
            mean_iou=(
                "iou",
                "mean",
            ),
            median_iou=(
                "iou",
                "median",
            ),
            mean_confidence=(
                "confidence",
                "mean",
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # PER-CLASS METRICS
    # --------------------------------------------------------

    per_class = (
        results
        .groupby(
            [
                "model",
                "true_label",
            ]
        )
        .agg(
            images=(
                "image_id",
                "count",
            ),
            accuracy=(
                "correct",
                "mean",
            ),
            mean_dice=(
                "dice",
                "mean",
            ),
            median_dice=(
                "dice",
                "median",
            ),
            mean_iou=(
                "iou",
                "mean",
            ),
            median_iou=(
                "iou",
                "median",
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # CORRECT VS WRONG
    # --------------------------------------------------------

    correctness = (
        results
        .groupby(
            [
                "model",
                "correct",
            ]
        )
        .agg(
            images=(
                "image_id",
                "count",
            ),
            mean_dice=(
                "dice",
                "mean",
            ),
            mean_iou=(
                "iou",
                "mean",
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # SAVE CSV FILES
    # --------------------------------------------------------

    results.to_csv(
        OUT_DIR /
        "gradcam_all_results.csv",
        index=False,
    )

    overall.to_csv(
        OUT_DIR /
        "gradcam_overall_metrics.csv",
        index=False,
    )

    per_class.to_csv(
        OUT_DIR /
        "gradcam_per_class_metrics.csv",
        index=False,
    )

    correctness.to_csv(
        OUT_DIR /
        "gradcam_correct_vs_wrong.csv",
        index=False,
    )

    # --------------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "XAI SUMMARY"
    )

    print(
        "=" * 80
    )

    print(
        overall.to_string(
            index=False
        )
    )

    print(
        "\nSaved:"
    )

    print(
        OUT_DIR /
        "gradcam_all_results.csv"
    )

    print(
        OUT_DIR /
        "gradcam_overall_metrics.csv"
    )

    print(
        OUT_DIR /
        "gradcam_per_class_metrics.csv"
    )

    print(
        OUT_DIR /
        "gradcam_correct_vs_wrong.csv"
    )

    print(
        "\nExample figures:"
    )

    print(
        EXAMPLE_DIR
    )

    print(
        "\nXAI ANALYSIS COMPLETE"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()