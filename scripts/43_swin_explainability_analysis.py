
# ============================================================
# 43_swin_explainability_analysis.py
#
# Explainability analysis for three Swin-Tiny variants
#
# Methods:
#   1. Grad-CAM
#   2. LayerCAM
#
# Targets:
#   1. Predicted class
#   2. Ground-truth class
#
# Sampling:
#   1. All three models correct
#   2. All three models incorrect
#   3. Mixed correctness
#
# Dataset:
#   Labeled BCN external evaluation subset
#
# No training or fine-tuning.
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

import json
import re
import hashlib
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

from torchvision import transforms

from PIL import Image

from scipy.stats import spearmanr


# ============================================================
# 2. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

METADATA_PATH = (
    ROOT / "splits" / "bcn_external_eval_7class.csv"
)

IMAGE_ROOT = (
    ROOT / "data_external" / "BCN20000" / "bcn_20k_train"
)

MODEL_DIR = ROOT / "models"

OUTPUT_DIR = (
    ROOT / "reports" / "three_swin_variants_explainability"
)

GRADCAM_DIR = OUTPUT_DIR / "gradcam"

LAYERCAM_DIR = OUTPUT_DIR / "layercam"

MAP_DIR = OUTPUT_DIR / "raw_heatmaps"

for directory in [
    OUTPUT_DIR,
    GRADCAM_DIR,
    LAYERCAM_DIR,
    MAP_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ------------------------------------------------------------
# Model checkpoints
# ------------------------------------------------------------

CHECKPOINTS = {

    "Baseline_Swin":
        MODEL_DIR / "swin_t_baseline_best.pth",

    "ClassBalanced_Swin":
        MODEL_DIR / "swin_t_classbalanced_best.pth",

    "CorrectedCE_Recovery":
        MODEL_DIR / "swin_t_ce_corrected_resume_best.pth",

}


# ------------------------------------------------------------
# Existing prediction files
# ------------------------------------------------------------

PREDICTION_FILES = {

    "Baseline_Swin":
        ROOT / "reports/corrected_bcn_external/swintiny_bcn_predictions.csv",

    "ClassBalanced_Swin":
        ROOT / "reports/classbalanced_swin_evaluation/external_bcn/predictions.csv",

    "CorrectedCE_Recovery":
        ROOT / "reports/corrected_ce_swin_recovery_evaluation/external_bcn_subset/predictions.csv",

}


# ------------------------------------------------------------
# Class order
# ------------------------------------------------------------

CLASSES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

N_CLASSES = len(CLASSES)

MODEL_NAMES = list(CHECKPOINTS.keys())


# ------------------------------------------------------------
# Preprocessing
# ------------------------------------------------------------

RESIZE_SIZE = 256
IMAGE_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ------------------------------------------------------------
# Selection
# ------------------------------------------------------------

N_PER_CLASS_GROUP = 2

SELECTION_GROUPS = [
    "all_correct",
    "all_incorrect",
    "mixed_outcome",
]

SEED = 20261106


# ------------------------------------------------------------
# Device
# ------------------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


print("=" * 72)
print("THREE SWIN VARIANTS - EXPLAINABILITY ANALYSIS")
print("=" * 72)

print("Device:", DEVICE)
print("Output:", OUTPUT_DIR)


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def find_col(df, candidates):

    for col in candidates:

        if col in df.columns:
            return col

    raise ValueError(
        f"Required column not found: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


def filename_key(value):

    return (
        str(value)
        .replace("\\", "/")
        .strip()
        .split("/")[-1]
        .lower()
    )


def normalize_label(value):

    if pd.isna(value):
        return ""

    if isinstance(
        value,
        (int, np.integer, float, np.floating)
    ):

        idx = int(value)

        if 0 <= idx < N_CLASSES:
            return CLASSES[idx]

    value = str(value).strip().lower()

    if value.endswith(".0") and value[:-2].isdigit():

        idx = int(value[:-2])

        if 0 <= idx < N_CLASSES:
            return CLASSES[idx]

    return value


def safe_filename(value):

    value = str(value)

    value = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        value
    )

    return value[:160]


def stable_hash(value):

    return hashlib.sha256(
        str(value).encode("utf-8")
    ).hexdigest()


# ============================================================
# 4. VERIFY FILES
# ============================================================

print("\n[1] VERIFYING FILES")

for model_name, checkpoint_path in CHECKPOINTS.items():

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint missing:\n{checkpoint_path}"
        )

    print(
        "Checkpoint verified:",
        model_name
    )


for model_name, prediction_path in PREDICTION_FILES.items():

    if not prediction_path.exists():

        raise FileNotFoundError(
            f"Prediction file missing:\n{prediction_path}"
        )

    print(
        "Prediction CSV verified:",
        model_name
    )


if not METADATA_PATH.exists():

    raise FileNotFoundError(METADATA_PATH)

if not IMAGE_ROOT.exists():

    raise FileNotFoundError(IMAGE_ROOT)


# ============================================================
# 5. LOAD CHECKPOINT STATE DICTIONARY
# ============================================================

def extract_state_dict(checkpoint_path):

    try:

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

    except TypeError:

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu"
        )

    state = checkpoint

    if isinstance(state, dict):

        possible_keys = [
            "model_state_dict",
            "state_dict",
            "model",
            "net",
            "model_weights",
        ]

        for key in possible_keys:

            if (
                key in state
                and isinstance(state[key], dict)
            ):

                state = state[key]
                break

    if not isinstance(state, dict):

        raise ValueError(
            f"Invalid checkpoint: {checkpoint_path}"
        )

    state = {
        key: value
        for key, value in state.items()
        if torch.is_tensor(value)
    }

    if not state:

        raise ValueError(
            f"Empty state dictionary: {checkpoint_path}"
        )

    prefixes = [
        "module.",
        "_orig_mod.",
        "model.",
        "net.",
    ]

    for prefix in prefixes:

        if all(
            key.startswith(prefix)
            for key in state
        ):

            state = {
                key[len(prefix):]: value
                for key, value in state.items()
            }

    return state


# ============================================================
# 6. BUILD TIMM SWIN-TINY
# ============================================================

def build_swin(checkpoint_path):

    try:

        import timm

    except ImportError as exc:

        raise ImportError(
            "Install timm using: pip install timm"
        ) from exc

    model = timm.create_model(

        "swin_tiny_patch4_window7_224",

        pretrained=False,

        num_classes=N_CLASSES,

    )

    state = extract_state_dict(
        checkpoint_path
    )

    incompatible = model.load_state_dict(
        state,
        strict=False
    )

    allowed_missing = [
        "relative_position_index",
        "attn_mask",
        "num_batches_tracked",
    ]

    missing = [
        key
        for key in incompatible.missing_keys
        if not any(
            item in key
            for item in allowed_missing
        )
    ]

    unexpected = [
        key
        for key in incompatible.unexpected_keys
        if not any(
            item in key
            for item in allowed_missing
        )
    ]

    if missing or unexpected:

        raise RuntimeError(
            f"Checkpoint mismatch:\n{checkpoint_path}\n"
            f"Missing keys: {missing[:20]}\n"
            f"Unexpected keys: {unexpected[:20]}"
        )

    model.to(DEVICE)

    model.eval()

    return model


# ============================================================
# 7. LOAD MODELS AND CAM TARGET LAYERS
# ============================================================

print("\n[2] LOADING MODELS")

MODELS = {}

TARGET_LAYERS = {}

for model_name, checkpoint_path in CHECKPOINTS.items():

    print("\nLoading:", model_name)

    model = build_swin(
        checkpoint_path
    )

    if not hasattr(model, "layers"):

        raise RuntimeError(
            f"{model_name}: timm Swin layers not found."
        )

    target_layer = (
        model.layers[-1].blocks[-1].norm2
    )

    MODELS[model_name] = model

    TARGET_LAYERS[model_name] = target_layer

    print("Loaded:", model_name)

    print(
        "Target layer:",
        "layers[-1].blocks[-1].norm2"
    )


# ============================================================
# 8. LOAD METADATA
# ============================================================

print("\n[3] LOADING METADATA")

meta = pd.read_csv(
    METADATA_PATH
)

filename_col = find_col(
    meta,
    [
        "bcn_filename",
        "image_identifier",
        "filename",
        "image_id",
    ]
)

label_col = find_col(
    meta,
    [
        "mapped_label",
        "true_label",
        "label",
        "diagnosis",
    ]
)

if "lesion_id" not in meta.columns:

    raise ValueError(
        "Metadata must contain lesion_id."
    )

if meta["lesion_id"].isna().any():

    raise ValueError(
        "Missing lesion_id detected."
    )

meta["image_key"] = (
    meta[filename_col].map(filename_key)
)

meta["true_label"] = (
    meta[label_col].map(normalize_label)
)

meta["lesion_id"] = (
    meta["lesion_id"].astype(str).str.strip()
)

if meta["image_key"].duplicated().any():

    raise ValueError(
        "Duplicate filenames found in metadata."
    )

if meta["image_key"].eq("").any():

    raise ValueError(
        "Blank image filename found."
    )

if meta["lesion_id"].eq("").any():

    raise ValueError(
        "Blank lesion ID found."
    )

unknown_classes = (
    set(meta["true_label"]) - set(CLASSES)
)

if unknown_classes:

    raise ValueError(
        f"Unknown classes: {unknown_classes}"
    )

N_IMAGES = len(meta)

print("Images:", N_IMAGES)

print(
    "Unique lesions:",
    meta["lesion_id"].nunique()
)


# ============================================================
# 9. INDEX IMAGE FILES
# ============================================================

print("\n[4] INDEXING IMAGE FILES")

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

image_file_map = {}

for path in IMAGE_ROOT.rglob("*"):

    if not path.is_file():
        continue

    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    key = path.name.lower()

    if key in image_file_map:

        raise RuntimeError(
            f"Duplicate image basename found:\n"
            f"{image_file_map[key]}\n{path}"
        )

    image_file_map[key] = path


missing_images = [
    key
    for key in meta["image_key"]
    if key not in image_file_map
]

if missing_images:

    raise FileNotFoundError(
        f"{len(missing_images)} images missing.\n"
        f"Examples: {missing_images[:10]}"
    )


# ------------------------------------------------------------
# IMPORTANT FIX:
# Attach image_path to metadata BEFORE creating prediction_frame.
# ------------------------------------------------------------

meta["image_path"] = (
    meta["image_key"].map(image_file_map)
)

if meta["image_path"].isna().any():

    raise ValueError(
        "Some metadata rows do not have image_path."
    )

meta["image_path"] = meta["image_path"].map(
    lambda value: Path(value)
)

print(
    "All images located:",
    len(meta)
)


# ============================================================
# 10. LOAD AND ALIGN MODEL PREDICTIONS
# ============================================================

print("\n[5] LOADING MODEL PREDICTIONS")

# IMPORTANT FIX:
# Include image_path in prediction_frame.
# The previous script omitted it here.

prediction_frame = meta[
    [
        "image_key",
        "true_label",
        "lesion_id",
        "image_path",
    ]
].copy()


for model_name, prediction_path in PREDICTION_FILES.items():

    pred = pd.read_csv(
        prediction_path
    )

    fname_col = find_col(
        pred,
        [
            "bcn_filename",
            "image_identifier",
            "image_id",
            "filename",
            "file_name",
        ]
    )

    pred["image_key"] = (
        pred[fname_col].map(filename_key)
    )

    if pred["image_key"].duplicated().any():

        raise ValueError(
            f"{model_name}: duplicate prediction filenames."
        )

    expected_keys = set(
        prediction_frame["image_key"]
    )

    observed_keys = set(
        pred["image_key"]
    )

    if expected_keys != observed_keys:

        raise ValueError(
            f"{model_name}: filename mismatch.\n"
            f"Missing: {len(expected_keys-observed_keys)}\n"
            f"Extra: {len(observed_keys-expected_keys)}"
        )

    pred = (
        pred.set_index("image_key")
        .loc[prediction_frame["image_key"].tolist()]
        .reset_index()
    )

    # Validate true labels when available.
    stored_true_col = next(
        (
            col
            for col in [
                "true_label",
                "true_class",
                "mapped_label",
                "true_label_index",
            ]
            if col in pred.columns
        ),
        None
    )

    if stored_true_col:

        stored_labels = (
            pred[stored_true_col]
            .map(normalize_label)
            .to_numpy()
        )

        if not np.array_equal(
            stored_labels,
            prediction_frame["true_label"].to_numpy()
        ):

            raise ValueError(
                f"{model_name}: true-label mismatch."
            )

    pred_col = find_col(
        pred,
        [
            "predicted_label",
            "predicted_class",
            "predicted_label_index",
        ]
    )

    predicted_labels = (
        pred[pred_col]
        .map(normalize_label)
        .to_numpy()
    )

    invalid_labels = (
        set(predicted_labels) - set(CLASSES)
    )

    if invalid_labels:

        raise ValueError(
            f"{model_name}: invalid predicted labels "
            f"{invalid_labels}"
        )

    prediction_frame[
        f"pred_{model_name}"
    ] = predicted_labels

    print(
        f"Aligned {model_name}: {len(pred)} images"
    )


# Final check for the original image paths.
if "image_path" not in prediction_frame.columns:

    raise RuntimeError(
        "image_path was lost while preparing prediction_frame."
    )

if prediction_frame["image_path"].isna().any():

    raise RuntimeError(
        "prediction_frame contains missing image paths."
    )


# ============================================================
# 11. BUILD OUTCOME GROUPS
# ============================================================

print("\n[6] BUILDING OUTCOME GROUPS")

correctness_columns = []

for model_name in MODEL_NAMES:

    prediction_col = f"pred_{model_name}"

    correct_col = f"correct_{model_name}"

    prediction_frame[correct_col] = (

        prediction_frame[prediction_col]

        == prediction_frame["true_label"]

    )

    correctness_columns.append(
        correct_col
    )


correctness_matrix = (
    prediction_frame[correctness_columns]
    .to_numpy(dtype=bool)
)

all_correct = (
    correctness_matrix.all(axis=1)
)

all_incorrect = (
    (~correctness_matrix).all(axis=1)
)

mixed = (
    ~all_correct & ~all_incorrect
)

prediction_frame["outcome_group"] = np.select(

    [
        all_correct,
        all_incorrect,
        mixed,
    ],

    [
        "all_correct",
        "all_incorrect",
        "mixed_outcome",
    ],

    default="unknown",

)

print(
    prediction_frame["outcome_group"].value_counts()
)


# ============================================================
# 12. SELECT REPRESENTATIVE IMAGES
# ============================================================

print("\n[7] SELECTING REPRESENTATIVE IMAGES")

selected_rows = []

used_lesions = set()

for class_name in CLASSES:

    for group_name in SELECTION_GROUPS:

        candidates = prediction_frame[

            (prediction_frame["true_label"] == class_name)

            &

            (prediction_frame["outcome_group"] == group_name)

        ].copy()

        candidates["selection_hash"] = (
            candidates["image_key"].map(stable_hash)
        )

        candidates = candidates.sort_values(
            "selection_hash"
        )

        selected_count = 0

        for _, row in candidates.iterrows():

            lesion_id = str(
                row["lesion_id"]
            )

            if lesion_id in used_lesions:
                continue

            # Explicitly preserve image path.
            selected_row = row.to_dict()

            selected_row["image_path"] = Path(
                row["image_path"]
            )

            selected_rows.append(
                selected_row
            )

            used_lesions.add(
                lesion_id
            )

            selected_count += 1

            if selected_count >= N_PER_CLASS_GROUP:
                break

        print(
            f"{class_name:6s} | "
            f"{group_name:15s} | "
            f"Selected={selected_count}"
        )


selected_df = pd.DataFrame(
    selected_rows
)

if selected_df.empty:

    raise RuntimeError(
        "No explainability examples selected."
    )

# Defensive assertion for the exact error encountered previously.
required_columns = [
    "image_key",
    "true_label",
    "lesion_id",
    "image_path",
    "outcome_group",
]

missing_columns = [
    col
    for col in required_columns
    if col not in selected_df.columns
]

if missing_columns:

    raise RuntimeError(
        f"Selected dataframe missing columns: {missing_columns}"
    )

if selected_df["image_path"].isna().any():

    raise RuntimeError(
        "Selected dataframe has missing image paths."
    )

selected_df["image_path"] = (
    selected_df["image_path"].map(Path)
)

selected_df.to_csv(

    OUTPUT_DIR / "explainability_sample_selection.csv",

    index=False

)

print(
    "\nTotal selected images:",
    len(selected_df)
)

print(
    "Unique selected lesions:",
    selected_df["lesion_id"].nunique()
)

print(
    "Selected dataframe columns:",
    selected_df.columns.tolist()
)


# ============================================================
# 13. PREPROCESSING
# ============================================================

resize_transform = transforms.Resize(
    (RESIZE_SIZE, RESIZE_SIZE)
)

center_crop_transform = transforms.CenterCrop(
    IMAGE_SIZE
)

tensor_transform = transforms.ToTensor()

normalize_transform = transforms.Normalize(
    mean=MEAN,
    std=STD
)


def load_image_and_tensor(image_path):

    image_path = Path(
        image_path
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Selected image does not exist:\n{image_path}"
        )

    with Image.open(image_path) as source:

        image = source.convert("RGB")

    # Same evaluation preprocessing.
    image = resize_transform(image)

    image = center_crop_transform(image)

    display_image = (

        np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

    )

    tensor = tensor_transform(
        image
    )

    tensor = normalize_transform(
        tensor
    )

    tensor = tensor.unsqueeze(0)

    return (
        display_image,
        tensor.to(DEVICE)
    )


# ============================================================
# 14. CONVERT SWIN FEATURES TO NCHW
# ============================================================

def to_nchw(feature_tensor):

    if feature_tensor.ndim == 4:

        batch, dim_1, dim_2, dim_3 = (
            feature_tensor.shape
        )

        # Timm Swin commonly uses NHWC at block norm layers.
        # Example: [1, 7, 7, 768]

        if (
            dim_3 > dim_1
            and dim_3 > dim_2
        ):

            return feature_tensor.permute(
                0, 3, 1, 2
            )

        # Already NCHW.
        return feature_tensor

    if feature_tensor.ndim == 3:

        # B x Tokens x Channels
        batch, token_count, channels = (
            feature_tensor.shape
        )

        height = int(
            np.sqrt(token_count)
        )

        if height * height != token_count:

            raise ValueError(
                f"Token count is not square: {token_count}"
            )

        return (

            feature_tensor.transpose(1, 2)

            .reshape(
                batch,
                channels,
                height,
                height
            )

        )

    raise ValueError(
        f"Unsupported feature shape: "
        f"{tuple(feature_tensor.shape)}"
    )


# ============================================================
# 15. NORMALIZE CAM
# ============================================================

def normalize_cam(cam):

    cam = torch.relu(
        cam
    )

    minimum = cam.min()

    maximum = cam.max()

    cam = cam - minimum

    cam = cam / (
        maximum - minimum + 1e-8
    )

    return cam


# ============================================================
# 16. COMPUTE GRAD-CAM AND LAYERCAM
# ============================================================

def compute_targeted_cams(

    model,

    target_layer,

    input_tensor,

    target_classes,

):

    captured = {}

    def forward_hook(
        module,
        inputs,
        output
    ):

        if not torch.is_tensor(output):

            raise RuntimeError(
                "Target layer output is not a tensor."
            )

        captured["activation"] = output


    hook_handle = (
        target_layer.register_forward_hook(
            forward_hook
        )
    )

    try:

        model.zero_grad(
            set_to_none=True
        )

        with torch.enable_grad():

            logits = model(
                input_tensor
            )

            if logits.ndim != 2:

                raise RuntimeError(
                    f"Expected logits [B,C]. Got {logits.shape}"
                )

            activation = captured.get(
                "activation"
            )

            if activation is None:

                raise RuntimeError(
                    "Target layer activation not captured."
                )

            if not activation.requires_grad:

                raise RuntimeError(
                    "Activation does not require gradients."
                )

            activations = to_nchw(
                activation
            )

            unique_targets = list(
                dict.fromkeys(
                    int(x)
                    for x in target_classes
                )
            )

            target_results = {}

            for target_position, class_idx in enumerate(
                unique_targets
            ):

                if not 0 <= class_idx < N_CLASSES:

                    raise ValueError(
                        f"Invalid CAM class: {class_idx}"
                    )

                gradients = torch.autograd.grad(

                    outputs=logits[0, class_idx],

                    inputs=activation,

                    retain_graph=(
                        target_position
                        < len(unique_targets) - 1
                    ),

                    create_graph=False,

                    allow_unused=False,

                )[0]

                gradients = to_nchw(
                    gradients
                )

                # ------------------------------------------------
                # Grad-CAM
                # ------------------------------------------------

                weights = gradients.mean(
                    dim=(2, 3),
                    keepdim=True
                )

                gradcam = torch.sum(
                    weights * activations,
                    dim=1
                )

                gradcam = torch.relu(
                    gradcam
                )

                gradcam = F.interpolate(

                    gradcam.unsqueeze(1),

                    size=(
                        IMAGE_SIZE,
                        IMAGE_SIZE
                    ),

                    mode="bilinear",

                    align_corners=False,

                ).squeeze(1)

                gradcam = normalize_cam(
                    gradcam[0]
                )

                # ------------------------------------------------
                # LayerCAM
                # ------------------------------------------------

                positive_gradients = torch.relu(
                    gradients
                )

                layercam = torch.sum(

                    positive_gradients * activations,

                    dim=1

                )

                layercam = torch.relu(
                    layercam
                )

                layercam = F.interpolate(

                    layercam.unsqueeze(1),

                    size=(
                        IMAGE_SIZE,
                        IMAGE_SIZE
                    ),

                    mode="bilinear",

                    align_corners=False,

                ).squeeze(1)

                layercam = normalize_cam(
                    layercam[0]
                )

                target_results[class_idx] = {

                    "gradcam": (
                        gradcam.detach()
                        .cpu()
                        .numpy()
                    ),

                    "layercam": (
                        layercam.detach()
                        .cpu()
                        .numpy()
                    ),

                }

            probabilities = torch.softmax(
                logits.detach(),
                dim=1
            )[0].cpu().numpy()

            predicted_idx = int(
                probabilities.argmax()
            )

            return {

                "probabilities": probabilities,

                "predicted_idx": predicted_idx,

                "target_results": target_results,

            }

    finally:

        hook_handle.remove()

        model.zero_grad(
            set_to_none=True
        )


# ============================================================
# 17. CREATE OVERLAY
# ============================================================

def create_overlay(
    rgb_image,
    heatmap,
    alpha=0.45
):

    color_map = plt.get_cmap(
        "jet"
    )

    colored_heatmap = color_map(
        heatmap
    )[..., :3]

    overlay = (

        (1.0 - alpha) * rgb_image

        +

        alpha * colored_heatmap

    )

    return np.clip(
        overlay,
        0.0,
        1.0
    )


# ============================================================
# 18. HEATMAP DESCRIPTIVE STATISTICS
# ============================================================

def heatmap_entropy(heatmap):

    values = np.asarray(
        heatmap,
        dtype=np.float64
    )

    values = np.maximum(
        values,
        0
    )

    total = values.sum()

    if total <= 1e-12:
        return np.nan

    probabilities = (
        values.ravel() / total
    )

    probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -np.sum(
        probabilities * np.log(
            probabilities
        )
    )

    maximum_entropy = np.log(
        values.size
    )

    if maximum_entropy <= 0:
        return np.nan

    return float(
        entropy / maximum_entropy
    )


def top10_heatmap_mass(heatmap):

    values = np.maximum(
        np.asarray(heatmap, dtype=np.float64),
        0
    )

    total = values.sum()

    if total <= 1e-12:
        return np.nan

    flat = values.ravel()

    top_count = max(
        1,
        int(np.ceil(len(flat) * 0.10))
    )

    top_values = np.partition(
        flat,
        -top_count
    )[-top_count:]

    return float(
        top_values.sum() / total
    )


# ============================================================
# 19. MAP SIMILARITY
# ============================================================

def heatmap_similarity(
    map_a,
    map_b
):

    a = np.asarray(
        map_a
    ).ravel()

    b = np.asarray(
        map_b
    ).ravel()

    if (
        np.std(a) < 1e-10
        or np.std(b) < 1e-10
    ):

        return np.nan

    result = spearmanr(
        a,
        b
    )

    return float(
        result.statistic
    )


# ============================================================
# 20. CREATE COMPARISON FIGURES
# ============================================================

def create_comparison_figure(

    rgb_image,

    case_id,

    class_name,

    outcome_group,

    model_results,

    heatmap_type,

    save_path,

):

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(18, 9)
    )

    # --------------------------------------------------------
    # Original image
    # --------------------------------------------------------

    axes[0, 0].imshow(
        rgb_image
    )

    axes[0, 0].set_title(
        f"Original image\nTrue class: {class_name}"
    )

    axes[1, 0].imshow(
        rgb_image
    )

    axes[1, 0].set_title(
        f"Outcome: {outcome_group}"
    )

    axes[0, 0].axis("off")
    axes[1, 0].axis("off")


    # --------------------------------------------------------
    # Three model overlays
    # --------------------------------------------------------

    for model_position, model_name in enumerate(
        MODEL_NAMES,
        start=1
    ):

        result = model_results[
            model_name
        ]

        predicted_idx = result[
            "predicted_idx"
        ]

        true_idx = result[
            "true_idx"
        ]

        # Row 1: predicted-class explanation.
        predicted_map = result[
            "maps"
        ][predicted_idx][
            heatmap_type
        ]

        predicted_overlay = create_overlay(
            rgb_image,
            predicted_map
        )

        axes[0, model_position].imshow(
            predicted_overlay
        )

        axes[0, model_position].set_title(

            f"{model_name}\n"

            f"Predicted: {CLASSES[predicted_idx]}\n"

            f"Confidence: "
            f"{result['probabilities'][predicted_idx]:.3f}"

        )

        # Row 2: ground-truth class explanation.
        true_map = result[
            "maps"
        ][true_idx][
            heatmap_type
        ]

        true_overlay = create_overlay(
            rgb_image,
            true_map
        )

        axes[1, model_position].imshow(
            true_overlay
        )

        axes[1, model_position].set_title(

            f"{model_name}\n"

            f"True target: {CLASSES[true_idx]}\n"

            f"Correct: "
            f"{result['predicted_idx'] == true_idx}"

        )

        axes[0, model_position].axis("off")
        axes[1, model_position].axis("off")


    fig.suptitle(
        f"{heatmap_type.upper()} Comparison | {case_id}",
        fontsize=13
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    fig.savefig(
        save_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 21. RUN EXPLAINABILITY ANALYSIS
# ============================================================

print("\n[8] RUNNING GRAD-CAM AND LAYERCAM")

explanation_rows = []

similarity_rows = []

case_summary_rows = []

total_cases = len(
    selected_df
)


for sample_position, (_, row) in enumerate(
    selected_df.iterrows(),
    start=1
):

    image_key = str(
        row["image_key"]
    )

    # --------------------------------------------------------
    # IMPORTANT FIX:
    # Resolve image path from the verified image file map.
    # Do not depend only on row["image_path"].
    # --------------------------------------------------------

    image_path = image_file_map.get(
        image_key
    )

    if image_path is None:

        raise FileNotFoundError(
            f"Image path could not be resolved: {image_key}"
        )

    image_path = Path(
        image_path
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image file does not exist: {image_path}"
        )

    true_label = normalize_label(
        row["true_label"]
    )

    true_idx = CLASSES.index(
        true_label
    )

    outcome_group = str(
        row["outcome_group"]
    )

    stem = Path(
        image_key
    ).stem

    case_id = safe_filename(

        f"{true_label}_"

        f"{outcome_group}_"

        f"{stem}"

    )

    print(
        f"\nCase {sample_position}/{total_cases}: "
        f"{case_id}"
    )

    print(
        "Image:",
        image_path
    )

    rgb_image, input_tensor = (
        load_image_and_tensor(
            image_path
        )
    )

    model_results = {}

    true_class_maps = {}


    # ========================================================
    # 22. PROCESS EACH MODEL
    # ========================================================

    for model_name in MODEL_NAMES:

        model = MODELS[
            model_name
        ]

        target_layer = TARGET_LAYERS[
            model_name
        ]

        stored_prediction = CLASSES.index(
            normalize_label(
                row[f"pred_{model_name}"]
            )
        )

        result = compute_targeted_cams(

            model,

            target_layer,

            input_tensor,

            target_classes=[
                stored_prediction,
                true_idx,
            ],

        )

        actual_prediction = result[
            "predicted_idx"
        ]

        # Verify prediction consistency.
        if actual_prediction != stored_prediction:

            raise RuntimeError(

                f"Prediction mismatch for {model_name}.\n"

                f"Image: {image_key}\n"

                f"CSV prediction: "
                f"{CLASSES[stored_prediction]}\n"

                f"Checkpoint prediction: "
                f"{CLASSES[actual_prediction]}\n"

            )

        target_maps = result[
            "target_results"
        ]

        if stored_prediction not in target_maps:

            raise RuntimeError(
                "Predicted-class heatmap missing."
            )

        if true_idx not in target_maps:

            raise RuntimeError(
                "True-class heatmap missing."
            )

        model_results[model_name] = {

            "predicted_idx": actual_prediction,

            "true_idx": true_idx,

            "probabilities": result[
                "probabilities"
            ],

            "maps": target_maps,

        }

        true_class_maps[
            model_name
        ] = target_maps[
            true_idx
        ]["gradcam"]


        # ====================================================
        # 23. STORE EXPLANATION METADATA
        # ====================================================

        targets = [

            (
                "predicted_class",
                actual_prediction
            ),

            (
                "true_class",
                true_idx
            ),

        ]

        for target_type, target_idx in targets:

            target_map = target_maps[
                target_idx
            ]

            gradcam = target_map[
                "gradcam"
            ]

            layercam = target_map[
                "layercam"
            ]

            explanation_rows.append({

                "case_id": case_id,

                "image_key": image_key,

                "image_path": str(image_path),

                "lesion_id": row["lesion_id"],

                "outcome_group": outcome_group,

                "true_label": true_label,

                "model": model_name,

                "predicted_label": CLASSES[
                    actual_prediction
                ],

                "correct": (
                    actual_prediction == true_idx
                ),

                "target_type": target_type,

                "target_class": CLASSES[target_idx],

                "target_probability": float(
                    result["probabilities"][target_idx]
                ),

                "predicted_class_confidence": float(
                    result["probabilities"][actual_prediction]
                ),

                # Descriptive map statistics.
                "gradcam_normalized_entropy": (
                    heatmap_entropy(gradcam)
                ),

                "gradcam_top10_mass": (
                    top10_heatmap_mass(gradcam)
                ),

                "layercam_normalized_entropy": (
                    heatmap_entropy(layercam)
                ),

                "layercam_top10_mass": (
                    top10_heatmap_mass(layercam)
                ),

            })


    # ========================================================
    # 24. PAIRWISE TRUE-CLASS GRAD-CAM SIMILARITY
    # ========================================================

    model_pairs = [

        (
            "Baseline_Swin",
            "ClassBalanced_Swin"
        ),

        (
            "Baseline_Swin",
            "CorrectedCE_Recovery"
        ),

        (
            "ClassBalanced_Swin",
            "CorrectedCE_Recovery"
        ),

    ]

    for model_a, model_b in model_pairs:

        similarity = heatmap_similarity(

            true_class_maps[model_a],

            true_class_maps[model_b],

        )

        similarity_rows.append({

            "case_id": case_id,

            "image_key": image_key,

            "lesion_id": row["lesion_id"],

            "true_class": true_label,

            "outcome_group": outcome_group,

            "model_a": model_a,

            "model_b": model_b,

            "true_class_gradcam_spearman": similarity,

        })


    # ========================================================
    # 25. SAVE GRAD-CAM FIGURE
    # ========================================================

    gradcam_path = (
        GRADCAM_DIR / f"{case_id}_gradcam.png"
    )

    create_comparison_figure(

        rgb_image,

        case_id,

        true_label,

        outcome_group,

        model_results,

        "gradcam",

        gradcam_path,

    )


    # ========================================================
    # 26. SAVE LAYERCAM FIGURE
    # ========================================================

    layercam_path = (
        LAYERCAM_DIR / f"{case_id}_layercam.png"
    )

    create_comparison_figure(

        rgb_image,

        case_id,

        true_label,

        outcome_group,

        model_results,

        "layercam",

        layercam_path,

    )


    # ========================================================
    # 27. SAVE RAW HEATMAPS
    # ========================================================

    heatmap_arrays = {}

    for model_name in MODEL_NAMES:

        maps = model_results[
            model_name
        ]["maps"]

        for target_idx, method_maps in maps.items():

            for method_name, heatmap in method_maps.items():

                key = (

                    f"{model_name}_"

                    f"{CLASSES[target_idx]}_"

                    f"{method_name}"

                )

                heatmap_arrays[key] = (
                    heatmap.astype(np.float32)
                )


    np.savez_compressed(

        MAP_DIR / f"{case_id}_maps.npz",

        **heatmap_arrays

    )


    # ========================================================
    # 28. SAVE CASE SUMMARY
    # ========================================================

    case_summary_rows.append({

        "case_id": case_id,

        "image_key": image_key,

        "image_path": str(image_path),

        "lesion_id": row["lesion_id"],

        "true_label": true_label,

        "outcome_group": outcome_group,

        "gradcam_file": str(gradcam_path),

        "layercam_file": str(layercam_path),

        "raw_heatmaps_file": str(
            MAP_DIR / f"{case_id}_maps.npz"
        ),

    })


    # Incremental save: retain completed case results
    # even if a later image fails.
    pd.DataFrame(
        explanation_rows
    ).to_csv(
        OUTPUT_DIR / "explanation_predictions_and_targets.csv",
        index=False
    )

    pd.DataFrame(
        similarity_rows
    ).to_csv(
        OUTPUT_DIR / "gradcam_cross_model_similarity.csv",
        index=False
    )

    pd.DataFrame(
        case_summary_rows
    ).to_csv(
        OUTPUT_DIR / "explainability_case_summary.csv",
        index=False
    )

    print(
        f"Completed case {sample_position}/{total_cases}"
    )

    print(
        "Saved Grad-CAM, LayerCAM and raw heatmaps."
    )


# ============================================================
# 29. FINAL EXPLANATION TABLES
# ============================================================

print("\n[9] SAVING FINAL RESULTS")

pd.DataFrame(
    explanation_rows
).to_csv(

    OUTPUT_DIR / "explanation_predictions_and_targets.csv",

    index=False

)


pd.DataFrame(
    similarity_rows
).to_csv(

    OUTPUT_DIR / "gradcam_cross_model_similarity.csv",

    index=False

)


pd.DataFrame(
    case_summary_rows
).to_csv(

    OUTPUT_DIR / "explainability_case_summary.csv",

    index=False

)


# ============================================================
# 30. SELECTION SUMMARY
# ============================================================

selection_summary = (

    selected_df

    .groupby(
        [
            "true_label",
            "outcome_group"
        ]
    )

    .size()

    .reset_index(
        name="selected_images"
    )

)

selection_summary.to_csv(

    OUTPUT_DIR / "explainability_selection_summary.csv",

    index=False

)


# ============================================================
# 31. GRAD-CAM SIMILARITY SUMMARY
# ============================================================

similarity_df = pd.DataFrame(
    similarity_rows
)

if not similarity_df.empty:

    similarity_summary = (

        similarity_df

        .groupby(
            [
                "model_a",
                "model_b"
            ]
        )["true_class_gradcam_spearman"]

        .agg(
            [
                "count",
                "mean",
                "median",
                "std"
            ]
        )

        .reset_index()

    )

else:

    similarity_summary = pd.DataFrame()


similarity_summary.to_csv(

    OUTPUT_DIR / "gradcam_similarity_summary.csv",

    index=False

)


# ============================================================
# 32. PROTOCOL AUDIT
# ============================================================

print("\n[10] WRITING PROTOCOL AUDIT")

audit = {

    "experiment": (
        "Three Swin variants explainability analysis"
    ),

    "dataset": (
        "Labeled BCN external evaluation subset"
    ),

    "metadata_path": str(
        METADATA_PATH
    ),

    "image_root": str(
        IMAGE_ROOT
    ),

    "number_of_dataset_images": int(
        N_IMAGES
    ),

    "number_of_unique_dataset_lesions": int(
        meta["lesion_id"].nunique()
    ),

    "number_of_selected_images": int(
        len(selected_df)
    ),

    "number_of_unique_selected_lesions": int(
        selected_df["lesion_id"].nunique()
    ),

    "classes": CLASSES,

    "models": {

        name: str(path)

        for name, path in CHECKPOINTS.items()

    },

    "target_layer": (
        "model.layers[-1].blocks[-1].norm2"
    ),

    "methods": [
        "Grad-CAM",
        "LayerCAM",
    ],

    "target_types": [
        "predicted_class",
        "true_class",
    ],

    "selection_groups": SELECTION_GROUPS,

    "selection_strategy": (

        "Deterministic SHA-256 ordering; "
        "up to two images per class and outcome group; "
        "maximum one image per lesion."
    ),

    "preprocessing": {

        "resize": [
            RESIZE_SIZE,
            RESIZE_SIZE
        ],

        "center_crop": [
            IMAGE_SIZE,
            IMAGE_SIZE
        ],

        "normalization": (
            "ImageNet mean and standard deviation"
        ),

    },

    "map_similarity": {

        "method": "Spearman correlation",

        "target": "True-class Grad-CAM maps",

        "interpretation": (
            "Descriptive spatial similarity only; "
            "not localization accuracy."
        ),

    },

    "segmentation_masks_used": False,

    "model_training_performed": False,

    "fine_tuning_performed": False,

    "external_label_based_model_selection": False,

    "limitations": [

        "CAM maps are qualitative feature attribution outputs.",

        "No lesion segmentation masks were used.",

        "No localization accuracy, Dice, or IoU claim is supported.",

        "Map similarity does not establish explanation faithfulness.",

        "Selected images are illustrative, not a prevalence sample.",

        "Patient-level clustering was unavailable.",

        "The labeled BCN subset is not the official BCN20000 test set.",

    ],

}


with open(

    OUTPUT_DIR / "explainability_protocol_audit.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        audit,
        file,
        indent=2
    )


# ============================================================
# 33. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("EXPLAINABILITY ANALYSIS COMPLETE")

print("=" * 72)

print(
    "Dataset images:",
    N_IMAGES
)

print(
    "Dataset lesions:",
    meta["lesion_id"].nunique()
)

print(
    "Selected images:",
    len(selected_df)
)

print(
    "Unique selected lesions:",
    selected_df["lesion_id"].nunique()
)

print(
    "Models:",
    len(MODEL_NAMES)
)

print(
    "Methods: Grad-CAM and LayerCAM"
)

print(
    "Targets: Predicted class and true class"
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGrad-CAM folder:")
print(GRADCAM_DIR)

print("\nLayerCAM folder:")
print(LAYERCAM_DIR)

print("\nRaw heatmaps folder:")
print(MAP_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):

    if file.is_file():

        print("-", file.name)

print("\nNo model training or fine-tuning was performed.")

print("=" * 72)
