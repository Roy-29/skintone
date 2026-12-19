from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
import timm

from torchvision import transforms

from pytorch_grad_cam.utils.image import show_cam_on_image


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

TEST_CSV = ROOT / "splits" / "test.csv"

HAM1 = Path(r"D:\dataverse_files\HAM10000_images_part_1")
HAM2 = Path(r"D:\dataverse_files\HAM10000_images_part_2")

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

IDX_TO_CLASS = {
    i: cls for i, cls in enumerate(CLASSES)
}

MAX_PER_CLASS = 20

MASK_THRESHOLD = 0.5

# Swin-Tiny at 224x224:
# patch size = 4
# resolutions:
# stage 1 = 56x56
# stage 2 = 28x28
# stage 3 = 14x14
# stage 4 = 7x7
STAGE_RESOLUTIONS = [
    (56, 56),
    (28, 28),
    (14, 14),
    (7, 7),
]

WINDOW_SIZE = 7

# Residual contribution used in rollout
RESIDUAL_RATIO = 0.5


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

    target_name = (
        f"{image_id}_segmentation.png"
    )

    matches = list(
        MASK_DIR.rglob(target_name)
    )

    if matches:
        return matches[0]

    matches = list(
        MASK_DIR.rglob(f"{image_id}*")
    )

    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Mask not found for {image_id}"
    )


# ============================================================
# LOAD MASK
# ============================================================

def load_mask(mask_path):

    mask = Image.open(
        mask_path
    ).convert("L")

    mask = mask.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.NEAREST,
    )

    mask = (
        np.asarray(mask)
        .astype(np.float32)
        / 255.0
    )

    return (
        mask >= MASK_THRESHOLD
    ).astype(np.uint8)


# ============================================================
# METRICS
# ============================================================

def dice_score(pred_mask, true_mask):

    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)

    intersection = np.logical_and(
        pred,
        true,
    ).sum()

    denominator = (
        pred.sum()
        + true.sum()
    )

    if denominator == 0:
        return 1.0

    return (
        2.0 * intersection
    ) / denominator


def iou_score(pred_mask, true_mask):

    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)

    intersection = np.logical_and(
        pred,
        true,
    ).sum()

    union = np.logical_or(
        pred,
        true,
    ).sum()

    if union == 0:
        return 1.0

    return intersection / union


# ============================================================
# WINDOW OPERATIONS
# ============================================================

def window_partition(x, window_size):
    """
    x:
        [H, W]
    or
        [H, W, C]

    Returns:
        [num_windows, window_size*window_size]
    """

    H, W = x.shape[:2]

    if x.ndim == 2:

        x = x.view(
            H // window_size,
            window_size,
            W // window_size,
            window_size,
        )

        windows = (
            x.permute(
                0,
                2,
                1,
                3,
            )
            .contiguous()
            .view(
                -1,
                window_size * window_size,
            )
        )

        return windows

    raise ValueError(
        "Unsupported tensor shape."
    )


def window_reverse(
    windows,
    H,
    W,
    window_size,
):

    x = (
        windows
        .view(
            H // window_size,
            W // window_size,
            window_size,
            window_size,
        )
        .permute(
            0,
            2,
            1,
            3,
        )
        .contiguous()
        .view(
            H,
            W,
        )
    )

    return x


# ============================================================
# REVERSE ONE SWIN ATTENTION BLOCK
# ============================================================

def reverse_attention_block(
    relevance,
    attention,
    H,
    W,
    shift_size,
    residual_ratio=0.5,
):
    """
    Back-propagates relevance through one Swin window
    attention block.

    relevance:
        [H, W]

    attention:
        [num_windows, heads, N, N]
    """

    device = relevance.device

    # --------------------------------------------------------
    # Shift handling
    # --------------------------------------------------------

    if shift_size > 0:

        relevance_shifted = torch.roll(
            relevance,
            shifts=(
                -shift_size,
                -shift_size,
            ),
            dims=(
                0,
                1,
            ),
        )

    else:

        relevance_shifted = relevance

    # --------------------------------------------------------
    # Partition relevance into windows
    # --------------------------------------------------------

    rel_windows = window_partition(
        relevance_shifted,
        WINDOW_SIZE,
    )

    # --------------------------------------------------------
    # Average heads
    # --------------------------------------------------------

    attn = attention.mean(
        dim=1
    )

    # --------------------------------------------------------
    # Add residual identity
    # --------------------------------------------------------

    N = attn.shape[-1]

    identity = torch.eye(
        N,
        device=device,
        dtype=attn.dtype,
    )

    attn = (
        residual_ratio * identity.unsqueeze(0)
        + (1.0 - residual_ratio) * attn
    )

    # Normalize rows
    attn = (
        attn
        / (
            attn.sum(
                dim=-1,
                keepdim=True,
            )
            + 1e-8
        )
    )

    # --------------------------------------------------------
    # Backward relevance propagation
    # --------------------------------------------------------

    # source relevance = A^T * target relevance
    rel_windows = (
        torch.bmm(
            attn.transpose(
                1,
                2,
            ),
            rel_windows.unsqueeze(-1),
        )
        .squeeze(-1)
    )

    # --------------------------------------------------------
    # Merge windows
    # --------------------------------------------------------

    relevance_shifted = window_reverse(
        rel_windows,
        H,
        W,
        WINDOW_SIZE,
    )

    # --------------------------------------------------------
    # Undo Swin shift
    # --------------------------------------------------------

    if shift_size > 0:

        relevance = torch.roll(
            relevance_shifted,
            shifts=(
                shift_size,
                shift_size,
            ),
            dims=(
                0,
                1,
            ),
        )

    else:

        relevance = relevance_shifted

    return relevance


# ============================================================
# BUILD SWIN
# ============================================================

def build_swin():

    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=7,
    )

    checkpoint_path = (
        MODEL_DIR /
        "swin_t_baseline_best.pth"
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

    return model


# ============================================================
# REGISTER ATTENTION HOOKS
# ============================================================

def register_attention_hooks(model):

    attention_store = []

    hooks = []

    for stage_idx, stage in enumerate(
        model.layers
    ):

        H, W = STAGE_RESOLUTIONS[
            stage_idx
        ]

        for block_idx, block in enumerate(
            stage.blocks
        ):

            shift_size = block.shift_size

            if isinstance(
                shift_size,
                tuple,
            ):
                shift_size = int(
                    shift_size[0]
                )
            else:
                shift_size = int(
                    shift_size
                )

            def make_hook(
                stage_idx,
                block_idx,
                H,
                W,
                shift_size,
            ):

                def hook(
                    module,
                    inputs,
                    output,
                ):

                    attention_store.append(
                        {
                            "stage": stage_idx,
                            "block": block_idx,
                            "H": H,
                            "W": W,
                            "shift_size": shift_size,
                            "attention": output.detach(),
                        }
                    )

                return hook

            handle = (
                block.attn.attn_drop.register_forward_hook(
                    make_hook(
                        stage_idx,
                        block_idx,
                        H,
                        W,
                        shift_size,
                    )
                )
            )

            hooks.append(handle)

    return (
        attention_store,
        hooks,
    )


# ============================================================
# ATTENTION ROLLOUT
# ============================================================

def compute_attention_rollout(
    attention_store
):

    # Sort in forward order
    attention_store = sorted(
        attention_store,
        key=lambda x: (
            x["stage"],
            x["block"],
        ),
    )

    # --------------------------------------------------------
    # Start from final 7x7 feature map
    # --------------------------------------------------------

    relevance = torch.ones(
        (
            7,
            7,
        ),
        device=DEVICE,
        dtype=torch.float32,
    )

    relevance = (
        relevance
        / relevance.sum()
    )

    current_stage = 3

    # Process blocks backwards
    for item in reversed(
        attention_store
    ):

        stage = item["stage"]

        H = item["H"]
        W = item["W"]

        attention = item[
            "attention"
        ]

        # If stage changes, we have crossed a patch
        # merging operation.
        while current_stage > stage:

            relevance = (
                relevance
                .repeat_interleave(
                    2,
                    dim=0,
                )
                .repeat_interleave(
                    2,
                    dim=1,
                )
            )

            relevance = (
                relevance
                / 4.0
            )

            current_stage -= 1

        relevance = (
            reverse_attention_block(
                relevance,
                attention,
                H,
                W,
                item[
                    "shift_size"
                ],
                RESIDUAL_RATIO,
            )
        )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    relevance = torch.clamp(
        relevance,
        min=0,
    )

    relevance = (
        relevance
        - relevance.min()
    )

    max_value = relevance.max()

    if max_value > 0:

        relevance = (
            relevance
            / max_value
        )

    # --------------------------------------------------------
    # Upsample to image resolution
    # --------------------------------------------------------

    relevance = (
        relevance
        .unsqueeze(0)
        .unsqueeze(0)
    )

    relevance = F.interpolate(
        relevance,
        size=(
            IMAGE_SIZE,
            IMAGE_SIZE,
        ),
        mode="bilinear",
        align_corners=False,
    )

    relevance = (
        relevance[0, 0]
        .detach()
        .cpu()
        .numpy()
    )

    relevance = (
        relevance
        - relevance.min()
    )

    if relevance.max() > 0:

        relevance = (
            relevance
            / relevance.max()
        )

    return relevance


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

    df = pd.read_csv(
        TEST_CSV
    )

    if "dx" not in df.columns:

        raise ValueError(
            "Expected 'dx' column."
        )

    df = df[
        df["dx"].isin(CLASSES)
    ].copy()

    df["true_label"] = (
        df["dx"].astype(str)
    )

    pieces = []

    for cls in CLASSES:

        temp = df[
            df["true_label"] == cls
        ].copy()

        if (
            MAX_PER_CLASS is not None
            and len(temp) > MAX_PER_CLASS
        ):
            temp = temp.iloc[
                :MAX_PER_CLASS
            ]

        pieces.append(temp)

    return pd.concat(
        pieces,
        ignore_index=True,
    )


# ============================================================
# PROCESS ONE MODEL
# ============================================================

def process_swin(
    model,
    df,
):

    print(
        "\n" + "=" * 80
    )

    print(
        "Swin-Tiny Attention Rollout"
    )

    print(
        "=" * 80
    )

    results = []

    model_dir = (
        EXAMPLE_DIR /
        "Swin_Tiny"
    )

    correct_dir = (
        model_dir /
        "correct"
    )

    wrong_dir = (
        model_dir /
        "wrong"
    )

    correct_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    wrong_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    MAX_CORRECT = 20
    MAX_WRONG = 20

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc="Swin Attention Rollout",
    ):

        image_id = str(
            row["image_id"]
        )

        true_label = str(
            row["true_label"]
        )

        image_path = find_image(
            image_id
        )

        mask_path = find_mask(
            image_id
        )

        # ----------------------------------------------------
        # IMAGE
        # ----------------------------------------------------

        original = Image.open(
            image_path
        ).convert("RGB")

        resized = original.resize(
            (
                IMAGE_SIZE,
                IMAGE_SIZE,
            ),
            Image.Resampling.BILINEAR,
        )

        rgb = (
            np.asarray(
                resized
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
        # ATTENTION HOOKS
        # ----------------------------------------------------

        (
            attention_store,
            hooks,
        ) = register_attention_hooks(
            model
        )

        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        with torch.no_grad():

            output = model(
                input_tensor
            )

            probabilities = torch.softmax(
                output,
                dim=1,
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
        # REMOVE HOOKS
        # ----------------------------------------------------

        for handle in hooks:
            handle.remove()

        # ----------------------------------------------------
        # CHECK ATTENTION
        # ----------------------------------------------------

        if len(
            attention_store
        ) == 0:

            raise RuntimeError(
                "No Swin attention maps captured."
            )

        # ----------------------------------------------------
        # ROLLOUT
        # ----------------------------------------------------

        rollout_map = (
            compute_attention_rollout(
                attention_store
            )
        )

        # ----------------------------------------------------
        # TRUE MASK
        # ----------------------------------------------------

        true_mask = load_mask(
            mask_path
        )

        # ----------------------------------------------------
        # BINARY ROLLOUT
        # ----------------------------------------------------

        rollout_binary = (
            rollout_map
            >= MASK_THRESHOLD
        ).astype(np.uint8)

        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        dice = dice_score(
            rollout_binary,
            true_mask,
        )

        iou = iou_score(
            rollout_binary,
            true_mask,
        )

        is_correct = (
            pred_label == true_label
        )

        # Attention mass inside lesion
        lesion_pixels = (
            true_mask.astype(bool)
        )

        if lesion_pixels.sum() > 0:

            lesion_attention = float(
                rollout_map[
                    lesion_pixels
                ].mean()
            )

        else:

            lesion_attention = 0.0

        # ----------------------------------------------------
        # EXAMPLE VISUALIZATION
        # ----------------------------------------------------

        if is_correct:

            count = len(
                list(
                    correct_dir.glob(
                        "*.jpg"
                    )
                )
            )

            save_example = (
                count < MAX_CORRECT
            )

            target_folder = (
                correct_dir
            )

        else:

            count = len(
                list(
                    wrong_dir.glob(
                        "*.jpg"
                    )
                )
            )

            save_example = (
                count < MAX_WRONG
            )

            target_folder = (
                wrong_dir
            )

        if save_example:

            overlay = show_cam_on_image(
                rgb,
                rollout_map,
                use_rgb=True,
            )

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
                :IMAGE_SIZE,
            ] = (
                rgb * 255
            ).astype(np.uint8)

            # Attention rollout
            panel[
                :,
                IMAGE_SIZE:IMAGE_SIZE * 2,
            ] = overlay

            # Ground truth mask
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
        # RESULT
        # ----------------------------------------------------

        results.append(
            {
                "model": "Swin-Tiny",
                "image_id": image_id,
                "true_label": true_label,
                "pred_label": pred_label,
                "correct": is_correct,
                "confidence": confidence,
                "dice": dice,
                "iou": iou,
                "lesion_attention": lesion_attention,
            }
        )

        del attention_store

    return pd.DataFrame(
        results
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print(
        "XAI ANALYSIS - SWIN-TINY ATTENTION ROLLOUT"
    )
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

    df = load_test_data()

    print(
        f"\nXAI images: {len(df)}"
    )

    print(
        "\nClass distribution:"
    )

    print(
        df["true_label"]
        .value_counts()
        .sort_index()
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print(
        "\nLoading Swin-Tiny..."
    )

    model = build_swin()

    # --------------------------------------------------------
    # XAI
    # --------------------------------------------------------

    results = process_swin(
        model,
        df,
    )

    # --------------------------------------------------------
    # OVERALL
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
            mean_lesion_attention=(
                "lesion_attention",
                "mean",
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # PER CLASS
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
            mean_lesion_attention=(
                "lesion_attention",
                "mean",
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
            mean_lesion_attention=(
                "lesion_attention",
                "mean",
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    results.to_csv(
        OUT_DIR /
        "swin_attention_rollout_all_results.csv",
        index=False,
    )

    overall.to_csv(
        OUT_DIR /
        "swin_attention_rollout_overall_metrics.csv",
        index=False,
    )

    per_class.to_csv(
        OUT_DIR /
        "swin_attention_rollout_per_class_metrics.csv",
        index=False,
    )

    correctness.to_csv(
        OUT_DIR /
        "swin_attention_rollout_correct_vs_wrong.csv",
        index=False,
    )

    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "SWIN XAI SUMMARY"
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
        "swin_attention_rollout_all_results.csv"
    )

    print(
        OUT_DIR /
        "swin_attention_rollout_overall_metrics.csv"
    )

    print(
        OUT_DIR /
        "swin_attention_rollout_per_class_metrics.csv"
    )

    print(
        OUT_DIR /
        "swin_attention_rollout_correct_vs_wrong.csv"
    )

    print(
        "\nExamples:"
    )

    print(
        EXAMPLE_DIR /
        "Swin_Tiny"
    )

    print(
        "\nSWIN ATTENTION ROLLOUT COMPLETE"
    )


if __name__ == "__main__":
    main()