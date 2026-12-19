
# ============================================================
# 44_swin_explanation_faithfulness.py
#
# DELETION-INSERTION EXPLANATION FAITHFULNESS ANALYSIS
#
# Models:
#   1. Baseline Swin-Tiny
#   2. Class-Balanced Swin-Tiny
#   3. Corrected CE Recovery Swin-Tiny
#
# Explanation methods:
#   1. Grad-CAM
#   2. LayerCAM
#   3. Random spatial ordering control
#
# Feature resolutions:
#   1. Stage 3: 14x14
#   2. Stage 4:  7x7
#
# Target:
#   Model-predicted class
#
# Optional target:
#   Ground-truth class
#
# Perturbation:
#   Gaussian blurred baseline
#
# Metrics:
#   Deletion AUC (lower is better)
#   Insertion AUC (higher is better)
#
# Compatibility:
#   NumPy versions without np.trapz()
#
# No model training or fine-tuning.
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

import os
import json
import hashlib
import time
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

from torchvision import transforms

from PIL import Image, ImageFilter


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

EXPLAINABILITY_DIR = (
    ROOT / "reports" / "three_swin_variants_explainability"
)

SELECTED_CASES_PATH = (
    EXPLAINABILITY_DIR
    / "explainability_sample_selection.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "three_swin_faithfulness"
)

CASE_CACHE_DIR = (
    OUTPUT_DIR / "case_cache"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CASE_CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. MODEL CHECKPOINTS
# ============================================================

CHECKPOINTS = {

    "Baseline_Swin":
        MODEL_DIR / "swin_t_baseline_best.pth",

    "ClassBalanced_Swin":
        MODEL_DIR / "swin_t_classbalanced_best.pth",

    "CorrectedCE_Recovery":
        MODEL_DIR / "swin_t_ce_corrected_resume_best.pth",

}


# ============================================================
# 4. EXISTING PREDICTION FILES
# ============================================================

PREDICTION_FILES = {

    "Baseline_Swin":
        ROOT / "reports/corrected_bcn_external/swintiny_bcn_predictions.csv",

    "ClassBalanced_Swin":
        ROOT / "reports/classbalanced_swin_evaluation/external_bcn/predictions.csv",

    "CorrectedCE_Recovery":
        ROOT / "reports/corrected_ce_swin_recovery_evaluation/external_bcn_subset/predictions.csv",

}


# ============================================================
# 5. CLASS CONFIGURATION
# ============================================================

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

PROB_COLS = [
    f"prob_{c}" for c in CLASSES
]

MODEL_NAMES = list(CHECKPOINTS.keys())


# ============================================================
# 6. IMAGE PREPROCESSING
# ============================================================

RESIZE_SIZE = 256
IMAGE_SIZE = 224

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


# ============================================================
# 7. EXPERIMENT CONFIGURATION
# ============================================================

# Evaluates 0%, 10%, ..., 100%.
N_STEPS = 10

# Gaussian blur baseline.
BLUR_RADIUS = 16

# Random control repeats.
N_RANDOM_ORDERS = 3

# GPU inference batch size.
PERTURB_BATCH_SIZE = 8

# Optional ground-truth target analysis.
INCLUDE_TRUE_CLASS_TARGET = False

# Compare probabilities against original CSV.
PREDICTION_MAE_TOLERANCE = 0.02

SEED = 20261106

CACHE_PROTOCOL_VERSION = (
    "faithfulness_blur_patch_v2"
)


# ============================================================
# 8. FEATURE LAYER CONFIGURATION
# ============================================================

LAYER_CONFIG = {

    "stage3_14x14": {

        "layer_index": -2,

        "expected_grid": 14,

        "stride": 16,

    },

    "stage4_7x7": {

        "layer_index": -1,

        "expected_grid": 7,

        "stride": 32,

    },

}


# ============================================================
# 9. DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


print("=" * 76)

print("THREE SWIN VARIANTS - EXPLANATION FAITHFULNESS")

print("=" * 76)

print("Device:", DEVICE)

print("Selected images:", SELECTED_CASES_PATH)

print("Output:", OUTPUT_DIR)

print("Perturbation steps:", N_STEPS)

print("Blur radius:", BLUR_RADIUS)

print("Random controls:", N_RANDOM_ORDERS)


# ============================================================
# 10. GENERAL HELPERS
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

    # Numeric strings, e.g. "0", "1", ..., "6".
    if value.isdigit():

        idx = int(value)

        if 0 <= idx < N_CLASSES:

            return CLASSES[idx]

    return value


def safe_filename(value):

    import re

    return re.sub(

        r"[^A-Za-z0-9_.-]+",

        "_",

        str(value)

    )[:160]


def stable_seed(value):

    digest = hashlib.sha256(

        str(value).encode("utf-8")

    ).hexdigest()

    return (

        SEED + int(digest[:8], 16)

    ) % (2**32)


def file_signature(path):

    path = Path(path)

    stat = path.stat()

    return {

        "path": str(path.resolve()),

        "size": int(stat.st_size),

        "mtime_ns": int(stat.st_mtime_ns),

    }


def atomic_csv_save(df, destination):

    destination = Path(destination)

    temp_path = destination.with_name(

        destination.stem + ".tmp.csv"

    )

    df.to_csv(

        temp_path,

        index=False

    )

    os.replace(

        temp_path,

        destination

    )


# ============================================================
# 11. NUMPY-VERSION-INDEPENDENT AUC FUNCTION
# ============================================================

def trapezoid_auc(y, x):
    """
    Calculate trapezoidal area using NumPy operations.

    Compatible with NumPy versions that do not expose
    np.trapz().

    Both x and y must be one-dimensional.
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
            "x values must be in ascending order."
        )

    # Trapezoidal integration:
    #
    # Area = Sum [ (y[i] + y[i+1]) / 2 * dx[i] ]

    area = np.sum(

        0.5 * (y[:-1] + y[1:]) * dx

    )

    return float(area)


# ============================================================
# 12. VERIFY INPUT FILES
# ============================================================

print("\n[1] VERIFYING INPUT FILES")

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
        "Prediction verified:",
        model_name
    )


for path in [

    METADATA_PATH,

    SELECTED_CASES_PATH,

    IMAGE_ROOT,

]:

    if not path.exists():

        raise FileNotFoundError(path)


# ============================================================
# 13. CHECKPOINT STATE DICTIONARY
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
# 14. BUILD TIMM SWIN MODEL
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

            word in key

            for word in allowed_missing

        )

    ]

    unexpected = [

        key

        for key in incompatible.unexpected_keys

        if not any(

            word in key

            for word in allowed_missing

        )

    ]

    if missing or unexpected:

        raise RuntimeError(

            f"Checkpoint mismatch: {checkpoint_path}\n"

            f"Missing keys: {missing[:20]}\n"

            f"Unexpected keys: {unexpected[:20]}"

        )

    model.to(DEVICE)

    model.eval()

    return model


# ============================================================
# 15. LOAD ALL THREE MODELS
# ============================================================

print("\n[2] LOADING MODELS")

MODELS = {}

TARGET_LAYERS = {}

for model_name, checkpoint_path in CHECKPOINTS.items():

    print("\nLoading:", model_name)

    model = build_swin(
        checkpoint_path
    )

    MODELS[model_name] = model

    if not hasattr(model, "layers"):

        raise RuntimeError(

            f"{model_name}: Swin layers not found."

        )

    TARGET_LAYERS[model_name] = {

        layer_name: (

            model.layers[

                config["layer_index"]

            ].blocks[-1].norm2

        )

        for layer_name, config in LAYER_CONFIG.items()

    }

    print("Loaded:", model_name)

    for layer_name, layer in (
        TARGET_LAYERS[model_name].items()
    ):

        print(
            " ",
            layer_name,
            "->",
            layer
        )


# ============================================================
# 16. LOAD BCN METADATA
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
        "Metadata missing lesion_id."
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
        "Duplicate metadata image keys."
    )

unknown = (
    set(meta["true_label"]) - set(CLASSES)
)

if unknown:

    raise ValueError(
        f"Unknown classes: {unknown}"
    )

N_IMAGES = len(meta)

print("Images:", N_IMAGES)

print(
    "Unique lesions:",
    meta["lesion_id"].nunique()
)


# ============================================================
# 17. INDEX IMAGE FILES
# ============================================================

print("\n[4] INDEXING IMAGES")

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

            f"Duplicate image basename:\n"

            f"{image_file_map[key]}\n{path}"

        )

    image_file_map[key] = path


meta["image_path"] = (
    meta["image_key"].map(image_file_map)
)

if meta["image_path"].isna().any():

    missing = meta.loc[

        meta["image_path"].isna(),

        "image_key"

    ].tolist()

    raise FileNotFoundError(
        f"Missing images: {missing[:10]}"
    )

meta["image_path"] = (
    meta["image_path"].map(Path)
)

print(
    "Metadata images indexed:",
    len(meta)
)


# ============================================================
# 18. ALIGN PREDICTIONS
# ============================================================

print("\n[5] ALIGNING MODEL PREDICTIONS")

prediction_frame = meta[

    [

        "image_key",

        "true_label",

        "lesion_id",

        "image_path",

    ]

].copy()


stored_probabilities = {}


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
            f"{model_name}: duplicate prediction keys."
        )

    if set(pred["image_key"]) != set(meta["image_key"]):

        raise ValueError(
            f"{model_name}: prediction filename set mismatch."
        )

    pred = (

        pred.set_index("image_key")

        .loc[
            prediction_frame["image_key"].tolist()
        ]

        .reset_index()

    )

    missing_columns = [

        col

        for col in PROB_COLS

        if col not in pred.columns

    ]

    if missing_columns:

        raise ValueError(

            f"{model_name}: missing columns {missing_columns}"

        )

    probs = (

        pred[PROB_COLS]

        .apply(
            pd.to_numeric,
            errors="coerce"
        )

        .to_numpy(
            dtype=np.float32
        )

    )

    if not np.isfinite(probs).all():

        raise ValueError(
            f"{model_name}: invalid probabilities."
        )

    if not np.allclose(

        probs.sum(axis=1),

        1.0,

        atol=1e-3

    ):

        raise ValueError(
            f"{model_name}: probability sum error."
        )

    pred_col = find_col(

        pred,

        [

            "predicted_label",

            "predicted_class",

            "predicted_label_index",

        ]

    )

    pred_labels = (
        pred[pred_col].map(normalize_label)
    )

    if not set(pred_labels).issubset(
        set(CLASSES)
    ):

        raise ValueError(
            f"{model_name}: invalid predicted labels."
        )

    # Verify stored prediction equals probability argmax.
    calculated_labels = np.array(
        CLASSES
    )[probs.argmax(axis=1)]

    if not np.array_equal(

        calculated_labels,

        pred_labels.to_numpy()

    ):

        raise ValueError(

            f"{model_name}: stored predicted labels "
            "do not match probability argmax."

        )

    prediction_frame[
        f"pred_{model_name}"
    ] = pred_labels.to_numpy()

    stored_probabilities[
        model_name
    ] = {

        key: probs[i]

        for i, key in enumerate(
            meta["image_key"]
        )

    }

    # Optional true-label validation.
    true_col = next(

        (

            c

            for c in [

                "true_label",

                "true_class",

                "mapped_label",

                "true_label_index",

            ]

            if c in pred.columns

        ),

        None

    )

    if true_col:

        stored_labels = (
            pred[true_col]
            .map(normalize_label)
            .to_numpy()
        )

        if not np.array_equal(

            stored_labels,

            meta["true_label"].to_numpy()

        ):

            raise ValueError(
                f"{model_name}: true-label mismatch."
            )

    print(
        "Aligned:",
        model_name,
        len(pred)
    )


# ============================================================
# 19. LOAD PREVIOUSLY SELECTED 42 IMAGES
# ============================================================

print("\n[6] LOADING SELECTED CASES")

selection = pd.read_csv(
    SELECTED_CASES_PATH
)

required_columns = [

    "image_key",

    "true_label",

    "lesion_id",

    "outcome_group",

]

missing_columns = [

    col

    for col in required_columns

    if col not in selection.columns

]

if missing_columns:

    raise ValueError(
        f"Selection CSV missing columns: {missing_columns}"
    )

selection["image_key"] = (
    selection["image_key"].map(filename_key)
)

if selection["image_key"].duplicated().any():

    raise ValueError(
        "Duplicate image keys in selected cases."
    )

if len(selection) != 42:

    warnings.warn(
        f"Expected 42 cases, found {len(selection)}."
    )

selected_keys = (
    selection["image_key"].tolist()
)

if not set(selected_keys).issubset(
    set(prediction_frame["image_key"])
):

    raise ValueError(
        "Some selected images are missing from metadata."
    )

selected_df = (

    prediction_frame

    .set_index("image_key")

    .loc[selected_keys]

    .reset_index()

)

selection_info = (
    selection.set_index("image_key")
)

for _, row in selected_df.iterrows():

    saved = selection_info.loc[
        row["image_key"]
    ]

    if str(row["true_label"]) != str(saved["true_label"]):

        raise ValueError(
            f"Label mismatch: {row['image_key']}"
        )

    if str(row["lesion_id"]) != str(saved["lesion_id"]):

        raise ValueError(
            f"Lesion mismatch: {row['image_key']}"
        )

    selected_df.loc[

        selected_df["image_key"] == row["image_key"],

        "outcome_group"

    ] = saved["outcome_group"]


if selected_df["lesion_id"].nunique() != len(selected_df):

    raise ValueError(
        "Repeated lesion IDs in selected sample."
    )


def make_case_id(row):

    return safe_filename(

        f"{row['true_label']}_"

        f"{row['outcome_group']}_"

        f"{Path(row['image_key']).stem}"

    )


selected_df["case_id"] = (
    selected_df.apply(
        make_case_id,
        axis=1
    )
)

print(
    "Selected cases:",
    len(selected_df)
)

print(
    "Unique selected lesions:",
    selected_df["lesion_id"].nunique()
)


# ============================================================
# 20. CACHE SIGNATURE
# ============================================================

signature_payload = {

    "protocol": CACHE_PROTOCOL_VERSION,

    "checkpoints": {

        name: file_signature(path)

        for name, path in CHECKPOINTS.items()

    },

    "predictions": {

        name: file_signature(path)

        for name, path in PREDICTION_FILES.items()

    },

    "metadata": file_signature(
        METADATA_PATH
    ),

    "selected_cases": file_signature(
        SELECTED_CASES_PATH
    ),

    "image_size": IMAGE_SIZE,

    "resize_size": RESIZE_SIZE,

    "n_steps": N_STEPS,

    "blur_radius": BLUR_RADIUS,

    "random_orders": N_RANDOM_ORDERS,

    "include_true_class": (
        INCLUDE_TRUE_CLASS_TARGET
    ),

    "layer_config": LAYER_CONFIG,

    "mean": MEAN.tolist(),

    "std": STD.tolist(),

}

CACHE_SIGNATURE = hashlib.sha256(

    json.dumps(

        signature_payload,

        sort_keys=True,

        default=str

    ).encode("utf-8")

).hexdigest()


print(
    "Cache signature:",
    CACHE_SIGNATURE[:16]
)


# ============================================================
# 21. PREPROCESSING
# ============================================================

resize_transform = transforms.Resize(

    (RESIZE_SIZE, RESIZE_SIZE)

)

center_crop_transform = transforms.CenterCrop(

    IMAGE_SIZE

)

to_tensor_transform = transforms.ToTensor()

normalize_transform = transforms.Normalize(

    mean=MEAN.tolist(),

    std=STD.tolist()

)


def load_rgb_and_tensor(image_path):

    image_path = Path(
        image_path
    )

    if not image_path.exists():

        raise FileNotFoundError(
            image_path
        )

    with Image.open(image_path) as source:

        image = source.convert("RGB")

    image = resize_transform(
        image
    )

    image = center_crop_transform(
        image
    )

    rgb = (

        np.asarray(

            image,

            dtype=np.float32

        ) / 255.0

    )

    tensor = to_tensor_transform(
        image
    )

    tensor = normalize_transform(
        tensor
    )

    return (

        rgb,

        tensor.unsqueeze(0).to(DEVICE)

    )


def rgb_batch_to_tensor(rgb_batch):

    array = np.stack(
        rgb_batch
    ).astype(
        np.float32,
        copy=False
    )

    tensor = torch.from_numpy(

        np.ascontiguousarray(

            array.transpose(
                0,
                3,
                1,
                2
            )

        )

    ).to(DEVICE)

    mean = torch.as_tensor(

        MEAN,

        device=DEVICE

    ).view(
        1, 3, 1, 1
    )

    std = torch.as_tensor(

        STD,

        device=DEVICE

    ).view(
        1, 3, 1, 1
    )

    return (
        tensor - mean
    ) / std


# ============================================================
# 22. BLURRED BASELINE
# ============================================================

def make_blur_baseline(rgb):

    image_uint8 = (

        np.clip(
            rgb * 255.0,
            0,
            255
        )

        .round()

        .astype(np.uint8)

    )

    image = Image.fromarray(
        image_uint8,
        mode="RGB"
    )

    blurred = image.filter(

        ImageFilter.GaussianBlur(

            radius=BLUR_RADIUS

        )

    )

    return (

        np.asarray(
            blurred,
            dtype=np.float32
        ) / 255.0

    )


# ============================================================
# 23. MODEL FORWARD FUNCTION
# ============================================================

def get_logits(model, x):

    output = model(x)

    if isinstance(output, dict):

        if "logits" in output:

            output = output["logits"]

        elif "output" in output:

            output = output["output"]

        else:

            raise RuntimeError(
                "Unknown model output dictionary."
            )

    if isinstance(output, (tuple, list)):

        output = output[0]

    if not torch.is_tensor(output):

        raise RuntimeError(
            "Model output must be a tensor."
        )

    if output.ndim != 2:

        raise RuntimeError(
            f"Expected [B,C] output, got {output.shape}"
        )

    if output.shape[1] != N_CLASSES:

        raise RuntimeError(
            f"Expected {N_CLASSES} classes."
        )

    return output


# ============================================================
# 24. VALIDATE ORIGINAL PREDICTIONS
# ============================================================

print("\n[7] VALIDATING SELECTED IMAGE PREDICTIONS")


@torch.inference_mode()
def validate_original_prediction(

    model,

    input_tensor,

    model_name,

    image_key

):

    logits = get_logits(
        model,
        input_tensor
    )

    probabilities = torch.softmax(

        logits,

        dim=1

    )[0].cpu().numpy()

    predicted_idx = int(
        probabilities.argmax()
    )

    predicted_label = (
        CLASSES[predicted_idx]
    )

    stored_prob = stored_probabilities[
        model_name
    ][image_key]

    stored_label = (
        CLASSES[int(stored_prob.argmax())]
    )

    mae = float(

        np.mean(

            np.abs(

                probabilities - stored_prob

            )

        )

    )

    max_abs = float(

        np.max(

            np.abs(

                probabilities - stored_prob

            )

        )

    )

    if predicted_label != stored_label:

        raise RuntimeError(

            f"Prediction mismatch: {model_name}\n"

            f"Image: {image_key}\n"

            f"Stored: {stored_label}\n"

            f"Checkpoint: {predicted_label}"

        )

    if mae > PREDICTION_MAE_TOLERANCE:

        raise RuntimeError(

            f"Probability mismatch: {model_name}\n"

            f"Image: {image_key}\n"

            f"MAE: {mae:.8f}"

        )

    return {

        "model": model_name,

        "image_key": image_key,

        "prediction": predicted_label,

        "stored_prediction": stored_label,

        "probability_mae": mae,

        "maximum_absolute_difference": max_abs,

        "passed": True,

    }


validation_rows = []

for _, row in selected_df.iterrows():

    _, input_tensor = load_rgb_and_tensor(
        row["image_path"]
    )

    for model_name, model in MODELS.items():

        result = validate_original_prediction(

            model,

            input_tensor,

            model_name,

            row["image_key"]

        )

        validation_rows.append(
            result
        )

    print(
        "Prediction check passed:",
        row["case_id"]
    )


pd.DataFrame(
    validation_rows
).to_csv(

    OUTPUT_DIR / "original_prediction_validation.csv",

    index=False

)


# ============================================================
# 25. CONVERT FEATURES TO NCHW
# ============================================================

def to_nchw(feature):

    if feature.ndim == 4:

        b, d1, d2, d3 = feature.shape

        # Timm Swin norm2 normally returns NHWC.

        if (

            d3 > d1

            and d3 > d2

        ):

            return feature.permute(
                0, 3, 1, 2
            )

        return feature

    if feature.ndim == 3:

        b, token_count, channels = (
            feature.shape
        )

        size = int(
            np.sqrt(token_count)
        )

        if size * size != token_count:

            raise ValueError(
                f"Invalid token count: {token_count}"
            )

        return (

            feature.transpose(1, 2)

            .reshape(
                b,
                channels,
                size,
                size
            )

        )

    raise ValueError(
        f"Unsupported feature shape: {feature.shape}"
    )


# ============================================================
# 26. CAM NORMALIZATION
# ============================================================

def normalize_cam(cam):

    cam = torch.relu(
        cam
    )

    min_value = cam.min()

    max_value = cam.max()

    cam = cam - min_value

    cam = cam / (
        max_value - min_value + 1e-8
    )

    return cam


# ============================================================
# 27. COMPUTE GRAD-CAM AND LAYERCAM
# ============================================================

def compute_multilayer_cams(

    model,

    target_layers,

    input_tensor,

    target_classes

):

    captured = {}

    handles = []


    def make_hook(name):

        def hook(module, inputs, output):

            if not torch.is_tensor(output):

                raise RuntimeError(
                    f"Invalid activation at {name}"
                )

            captured[name] = output

        return hook


    for layer_name, module in target_layers.items():

        handle = module.register_forward_hook(
            make_hook(layer_name)
        )

        handles.append(
            handle
        )


    try:

        model.zero_grad(
            set_to_none=True
        )

        with torch.enable_grad():

            logits = get_logits(

                model,

                input_tensor

            )

            probabilities = torch.softmax(

                logits.detach(),

                dim=1

            )[0].cpu().numpy()

            predicted_idx = int(
                probabilities.argmax()
            )

            activations = {}

            for layer_name in target_layers:

                activation = captured.get(
                    layer_name
                )

                if activation is None:

                    raise RuntimeError(

                        f"Activation unavailable: {layer_name}"

                    )

                if not activation.requires_grad:

                    raise RuntimeError(

                        f"Activation has no gradient: {layer_name}"

                    )

                activations[layer_name] = activation


            targets = list(
                dict.fromkeys(
                    int(x)
                    for x in target_classes
                )
            )

            all_maps = {}

            for target_position, target_idx in enumerate(targets):

                gradients = torch.autograd.grad(

                    outputs=logits[0, target_idx],

                    inputs=[

                        activations[name]

                        for name in target_layers

                    ],

                    retain_graph=(

                        target_position
                        < len(targets) - 1

                    ),

                    create_graph=False,

                    allow_unused=False,

                )

                maps_for_target = {}


                for layer_position, layer_name in enumerate(
                    target_layers
                ):

                    feature = to_nchw(

                        activations[layer_name]

                    )

                    gradient = to_nchw(

                        gradients[layer_position]

                    )

                    expected_grid = LAYER_CONFIG[
                        layer_name
                    ]["expected_grid"]

                    actual_grid = (
                        int(feature.shape[-2]),
                        int(feature.shape[-1])
                    )

                    if actual_grid != (
                        expected_grid,
                        expected_grid
                    ):

                        raise RuntimeError(

                            f"Unexpected feature grid: {layer_name}\n"

                            f"Expected: {expected_grid}x{expected_grid}\n"

                            f"Actual: {actual_grid}"

                        )


                    # --------------------------------------------
                    # Grad-CAM
                    # --------------------------------------------

                    weights = gradient.mean(

                        dim=(2, 3),

                        keepdim=True

                    )

                    gradcam = torch.sum(

                        weights * feature,

                        dim=1

                    )

                    gradcam = normalize_cam(
                        gradcam[0]
                    )


                    # --------------------------------------------
                    # LayerCAM
                    # --------------------------------------------

                    positive_gradient = torch.relu(
                        gradient
                    )

                    layercam = torch.sum(

                        positive_gradient * feature,

                        dim=1

                    )

                    layercam = normalize_cam(
                        layercam[0]
                    )


                    maps_for_target[layer_name] = {

                        "GradCAM": (

                            gradcam.detach()
                            .cpu()
                            .numpy()

                        ),

                        "LayerCAM": (

                            layercam.detach()
                            .cpu()
                            .numpy()

                        ),

                    }


                all_maps[target_idx] = (
                    maps_for_target
                )


            return {

                "probabilities": probabilities,

                "predicted_idx": predicted_idx,

                "maps": all_maps,

            }

    finally:

        for handle in handles:

            handle.remove()

        model.zero_grad(
            set_to_none=True
        )


# ============================================================
# 28. CREATE FEATURE-GRID MASK
# ============================================================

def spatial_mask_from_order(

    grid_h,

    grid_w,

    order,

    number_selected

):

    if IMAGE_SIZE % grid_h != 0:

        raise ValueError(
            "Image height must divide feature grid."
        )

    if IMAGE_SIZE % grid_w != 0:

        raise ValueError(
            "Image width must divide feature grid."
        )

    grid_mask = np.zeros(

        (grid_h, grid_w),

        dtype=bool

    )

    if number_selected > 0:

        grid_mask.flat[
            order[:number_selected]
        ] = True

    patch_h = (
        IMAGE_SIZE // grid_h
    )

    patch_w = (
        IMAGE_SIZE // grid_w
    )

    pixel_mask = np.repeat(

        np.repeat(

            grid_mask,

            patch_h,

            axis=0

        ),

        patch_w,

        axis=1

    )

    if pixel_mask.shape != (

        IMAGE_SIZE,

        IMAGE_SIZE

    ):

        raise RuntimeError(
            "Incorrect pixel mask shape."
        )

    return pixel_mask


# ============================================================
# 29. GENERATE DELETION AND INSERTION IMAGES
# ============================================================

def generate_perturbation_images(

    original,

    baseline,

    order,

    grid_h,

    grid_w

):

    n_positions = (
        grid_h * grid_w
    )

    requested_fractions = np.linspace(

        0.0,

        1.0,

        N_STEPS + 1

    )

    deletion_images = []

    insertion_images = []

    actual_fractions = []

    selected_counts = []


    for fraction in requested_fractions:

        number_selected = int(

            round(

                fraction * n_positions

            )

        )

        number_selected = min(

            max(number_selected, 0),

            n_positions

        )

        mask = spatial_mask_from_order(

            grid_h,

            grid_w,

            order,

            number_selected

        )

        # -----------------------------------------------
        # DELETION
        # Start from original image and replace the
        # selected regions with blurred baseline pixels.
        # -----------------------------------------------

        deleted = original.copy()

        deleted[mask] = baseline[mask]

        deletion_images.append(
            deleted
        )


        # -----------------------------------------------
        # INSERTION
        # Start from blurred baseline and restore the
        # selected original regions.
        # -----------------------------------------------

        inserted = baseline.copy()

        inserted[mask] = original[mask]

        insertion_images.append(
            inserted
        )


        actual_fractions.append(

            number_selected / n_positions

        )

        selected_counts.append(
            number_selected
        )


    return {

        "deletion_images": deletion_images,

        "insertion_images": insertion_images,

        "requested_fractions": (
            requested_fractions
        ),

        "actual_fractions": np.asarray(

            actual_fractions,

            dtype=np.float32

        ),

        "selected_counts": np.asarray(

            selected_counts,

            dtype=np.int32

        ),

    }


# ============================================================
# 30. BATCH INFERENCE ON PERTURBED IMAGES
# ============================================================

@torch.inference_mode()
def evaluate_perturbed_images(

    model,

    images,

    target_class

):

    probabilities = []

    for start in range(

        0,

        len(images),

        PERTURB_BATCH_SIZE

    ):

        batch_images = images[

            start:

            start + PERTURB_BATCH_SIZE

        ]

        batch_tensor = rgb_batch_to_tensor(
            batch_images
        )

        logits = get_logits(

            model,

            batch_tensor

        )

        probs = torch.softmax(

            logits,

            dim=1

        )[:, target_class]

        probabilities.extend(

            probs.detach()

            .cpu()

            .numpy()

            .tolist()

        )

    return np.asarray(

        probabilities,

        dtype=np.float64

    )


# ============================================================
# 31. EVALUATE ONE DELETION / INSERTION RANKING
# ============================================================

def evaluate_ranking(

    model,

    original,

    baseline,

    order,

    grid_h,

    grid_w,

    target_class

):

    perturbed = generate_perturbation_images(

        original,

        baseline,

        order,

        grid_h,

        grid_w

    )

    all_images = (

        perturbed["deletion_images"]

        +

        perturbed["insertion_images"]

    )

    all_probabilities = evaluate_perturbed_images(

        model,

        all_images,

        target_class

    )

    n_points = N_STEPS + 1

    deletion_probabilities = (
        all_probabilities[:n_points]
    )

    insertion_probabilities = (
        all_probabilities[n_points:]
    )

    x = perturbed[
        "actual_fractions"
    ]

    # IMPORTANT:
    # Do not use np.trapz here.
    # Use the compatibility helper instead.

    deletion_auc = trapezoid_auc(

        deletion_probabilities,

        x

    )

    insertion_auc = trapezoid_auc(

        insertion_probabilities,

        x

    )

    return {

        "deletion_auc": deletion_auc,

        "insertion_auc": insertion_auc,

        "deletion_probabilities": (
            deletion_probabilities
        ),

        "insertion_probabilities": (
            insertion_probabilities
        ),

        "actual_fractions": x,

        "requested_fractions": (
            perturbed["requested_fractions"]
        ),

        "selected_counts": (
            perturbed["selected_counts"]
        ),

    }


# ============================================================
# 32. GENERATE RANDOM FEATURE-CELL ORDERINGS
# ============================================================

def create_random_orders(

    case_id,

    layer_name

):

    grid_size = LAYER_CONFIG[
        layer_name
    ]["expected_grid"]

    n_positions = (
        grid_size * grid_size
    )

    rng = np.random.default_rng(

        stable_seed(

            f"{case_id}_{layer_name}_random"

        )

    )

    return [

        rng.permutation(
            n_positions
        )

        for _ in range(N_RANDOM_ORDERS)

    ]


# ============================================================
# 33. FORMAT CURVE DATA
# ============================================================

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


def curve_rows_from_result(

    result,

    case_id,

    lesion_id,

    outcome_group,

    model_name,

    layer_name,

    method,

    random_repeat,

    target_mode,

    target_class

):

    rows = []

    for curve_type, values in [

        (

            "deletion",

            result["deletion_probabilities"]

        ),

        (

            "insertion",

            result["insertion_probabilities"]

        ),

    ]:

        for step in range(
            N_STEPS + 1
        ):

            rows.append({

                "case_id": case_id,

                "lesion_id": lesion_id,

                "outcome_group": outcome_group,

                "model": model_name,

                "layer": layer_name,

                "feature_grid": (

                    f"{LAYER_CONFIG[layer_name]['expected_grid']}x"

                    f"{LAYER_CONFIG[layer_name]['expected_grid']}"

                ),

                "method": method,

                "random_repeat": random_repeat,

                "target_mode": target_mode,

                "target_class": CLASSES[target_class],

                "curve_type": curve_type,

                "step": step,

                "requested_fraction": float(

                    result["requested_fractions"][step]

                ),

                "actual_fraction": float(

                    result["actual_fractions"][step]

                ),

                "number_of_selected_patches": int(

                    result["selected_counts"][step]

                ),

                "target_probability": float(

                    values[step]

                ),

            })

    return rows


# ============================================================
# 34. CASE CACHE VALIDATION
# ============================================================

def load_valid_case_cache(path):

    path = Path(
        path
    )

    if not path.exists():

        return None

    try:

        df = pd.read_csv(
            path
        )

        if df.empty:

            return None

        required = [

            "case_id",

            "model",

            "layer",

            "method",

            "curve_type",

            "target_probability",

            "actual_fraction",

            "cache_signature",

        ]

        if not set(required).issubset(
            set(df.columns)
        ):

            return None

        if not df["cache_signature"].astype(str).eq(
            CACHE_SIGNATURE
        ).all():

            return None

        if not np.isfinite(

            df["target_probability"].to_numpy(
                dtype=float
            )

        ).all():

            return None

        return df

    except Exception:

        return None


# ============================================================
# 35. MAIN EXPERIMENT
# ============================================================

print("\n[8] RUNNING DELETION / INSERTION ANALYSIS")

start_time = time.time()

completed_cases = 0

skipped_cases = 0


for case_position, (_, row) in enumerate(

    selected_df.iterrows(),

    start=1

):

    case_id = str(
        row["case_id"]
    )

    lesion_id = str(
        row["lesion_id"]
    )

    outcome_group = str(
        row["outcome_group"]
    )

    true_idx = CLASSES.index(

        normalize_label(
            row["true_label"]
        )

    )

    cache_path = (

        CASE_CACHE_DIR

        / f"{case_id}.csv"

    )


    # --------------------------------------------------------
    # A. RESUME COMPLETED CASE
    # --------------------------------------------------------

    existing_cache = load_valid_case_cache(
        cache_path
    )

    if existing_cache is not None:

        skipped_cases += 1

        print(

            f"\n[{case_position}/{len(selected_df)}] "

            f"Skipping completed case: {case_id}"

        )

        continue


    print(

        f"\n[{case_position}/{len(selected_df)}] "

        f"Processing: {case_id}"

    )


    # --------------------------------------------------------
    # B. LOAD IMAGE
    # --------------------------------------------------------

    image_path = Path(
        row["image_path"]
    )

    original, input_tensor = (
        load_rgb_and_tensor(
            image_path
        )
    )

    baseline = make_blur_baseline(
        original
    )


    # --------------------------------------------------------
    # C. CURRENT CASE DATA
    # --------------------------------------------------------

    case_curve_rows = []


    # Same random spatial orderings shared by all models.
    random_orders = {

        layer_name: create_random_orders(

            case_id,

            layer_name

        )

        for layer_name in LAYER_CONFIG

    }


    # --------------------------------------------------------
    # D. MODEL LOOP
    # --------------------------------------------------------

    for model_name, model in MODELS.items():

        target_layers = TARGET_LAYERS[
            model_name
        ]

        predicted_label = normalize_label(

            row[f"pred_{model_name}"]

        )

        predicted_idx = CLASSES.index(
            predicted_label
        )


        target_specs = [

            (

                "predicted",

                predicted_idx

            ),

        ]

        if INCLUDE_TRUE_CLASS_TARGET:

            target_specs.append(

                (

                    "true",

                    true_idx

                )

            )


        target_classes = [

            class_idx

            for _, class_idx in target_specs

        ]


        # ----------------------------------------------------
        # E. COMPUTE MAPS AT BOTH FEATURE LEVELS
        # ----------------------------------------------------

        cam_result = compute_multilayer_cams(

            model,

            target_layers,

            input_tensor,

            target_classes

        )

        if cam_result["predicted_idx"] != predicted_idx:

            raise RuntimeError(

                f"Prediction mismatch: {model_name}\n"

                f"Image: {case_id}\n"

                f"CSV: {predicted_label}\n"

                f"Checkpoint: "
                f"{CLASSES[cam_result['predicted_idx']]}"

            )

        all_maps = cam_result[
            "maps"
        ]


        # ----------------------------------------------------
        # F. TARGET CLASS LOOP
        # ----------------------------------------------------

        for target_mode, target_idx in target_specs:

            if target_idx not in all_maps:

                raise RuntimeError(
                    f"CAM target missing: {target_idx}"
                )

            maps_for_target = all_maps[
                target_idx
            ]


            # ------------------------------------------------
            # G. FEATURE LEVEL LOOP
            # ------------------------------------------------

            for layer_name, method_maps in maps_for_target.items():

                grid_size = LAYER_CONFIG[
                    layer_name
                ]["expected_grid"]

                print(

                    f"  {model_name} | "

                    f"{target_mode}:{CLASSES[target_idx]} | "

                    f"{layer_name}"

                )


                # ------------------------------------------------
                # H. GRAD-CAM AND LAYERCAM
                # ------------------------------------------------

                for method in [

                    "GradCAM",

                    "LayerCAM",

                ]:

                    cam = method_maps[
                        method
                    ]

                    if cam.shape != (

                        grid_size,

                        grid_size

                    ):

                        raise RuntimeError(

                            f"CAM shape mismatch: "

                            f"{method} {cam.shape}"

                        )

                    # Sort the strongest feature cells first.
                    order = np.argsort(

                        -cam.ravel(),

                        kind="stable"

                    )

                    result = evaluate_ranking(

                        model,

                        original,

                        baseline,

                        order,

                        grid_size,

                        grid_size,

                        target_idx

                    )

                    case_curve_rows.extend(

                        curve_rows_from_result(

                            result,

                            case_id,

                            lesion_id,

                            outcome_group,

                            model_name,

                            layer_name,

                            method,

                            0,

                            target_mode,

                            target_idx

                        )

                    )


                # ------------------------------------------------
                # I. RANDOM CONTROL
                # ------------------------------------------------

                for random_index, random_order in enumerate(

                    random_orders[layer_name],

                    start=1

                ):

                    result = evaluate_ranking(

                        model,

                        original,

                        baseline,

                        random_order,

                        grid_size,

                        grid_size,

                        target_idx

                    )

                    case_curve_rows.extend(

                        curve_rows_from_result(

                            result,

                            case_id,

                            lesion_id,

                            outcome_group,

                            model_name,

                            layer_name,

                            "Random",

                            random_index,

                            target_mode,

                            target_idx

                        )

                    )


    # --------------------------------------------------------
    # J. SAVE CASE CACHE
    # --------------------------------------------------------

    case_df = pd.DataFrame(
        case_curve_rows
    )

    if case_df.empty:

        raise RuntimeError(
            f"No results generated for {case_id}"
        )

    case_df["cache_signature"] = (
        CACHE_SIGNATURE
    )

    atomic_csv_save(

        case_df,

        cache_path

    )

    completed_cases += 1

    print(

        f"Completed case: {case_position}/{len(selected_df)}"

    )

    print(
        "Saved curve points:",
        len(case_df)
    )

    print(
        "Cache:",
        cache_path.name
    )


# ============================================================
# 36. MERGE COMPLETED CASE CACHES
# ============================================================

print("\n[9] MERGING CASE CACHES")

all_case_frames = []

missing_caches = []

for _, row in selected_df.iterrows():

    cache_path = (

        CASE_CACHE_DIR

        / f"{row['case_id']}.csv"

    )

    cached = load_valid_case_cache(
        cache_path
    )

    if cached is None:

        missing_caches.append(
            str(row["case_id"])
        )

    else:

        all_case_frames.append(
            cached
        )


if missing_caches:

    raise RuntimeError(

        "Incomplete case caches:\n"

        + "\n".join(missing_caches)

    )


curves_df = pd.concat(

    all_case_frames,

    ignore_index=True

)

if curves_df.empty:

    raise RuntimeError(
        "No curve records available."
    )

atomic_csv_save(

    curves_df,

    OUTPUT_DIR / "faithfulness_curves.csv"

)

print(
    "Total curve points:",
    len(curves_df)
)


# ============================================================
# 37. COMPUTE PER-CASE DELETION / INSERTION AUC
# ============================================================

print("\n[10] CALCULATING AUC METRICS")

auc_rows = []

grouped_curves = curves_df.groupby(

    CURVE_KEYS + ["curve_type"],

    dropna=False

)


for group_key, group in grouped_curves:

    group = group.sort_values(
        "actual_fraction"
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

            f"Expected {N_STEPS + 1} curve points; "

            f"found {len(x)} for {group_key}"

        )

    if np.any(np.diff(x) < 0):

        raise ValueError(
            f"Unordered curve fractions: {group_key}"
        )

    # NumPy-compatible AUC.
    auc = trapezoid_auc(
        y,
        x
    )

    row_dict = dict(

        zip(

            CURVE_KEYS + ["curve_type"],

            group_key

        )

    )

    row_dict.update({

        "auc": auc,

        "start_probability": float(
            y[0]
        ),

        "end_probability": float(
            y[-1]
        ),

        "probability_change": float(
            y[-1] - y[0]
        ),

        "curve_points": int(
            len(y)
        ),

    })

    auc_rows.append(
        row_dict
    )


auc_df = pd.DataFrame(
    auc_rows
)


# ============================================================
# 38. PIVOT DELETION AND INSERTION AUC
# ============================================================

print("\n[11] CREATING CASE METRICS")

case_metrics = (

    auc_df

    .pivot_table(

        index=CURVE_KEYS,

        columns="curve_type",

        values="auc",

        aggfunc="first"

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

if (

    "deletion_auc" not in case_metrics.columns

    or

    "insertion_auc" not in case_metrics.columns

):

    raise RuntimeError(
        "Deletion/insertion AUC missing."
    )


atomic_csv_save(

    case_metrics,

    OUTPUT_DIR / "faithfulness_case_metrics.csv"

)


# ============================================================
# 39. SUMMARY BY MODEL, LAYER AND METHOD
# ============================================================

print("\n[12] CREATING SUMMARY")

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


# ============================================================
# 40. RANDOM CONTROL COMPARISON
# ============================================================

print("\n[13] COMPARING CAM WITH RANDOM CONTROL")

random_metrics = case_metrics[

    case_metrics["method"] == "Random"

].copy()


random_reference = (

    random_metrics

    .groupby(

        [

            "case_id",

            "lesion_id",

            "outcome_group",

            "model",

            "layer",

            "target_mode",

            "target_class",

        ],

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


cam_metrics = case_metrics[

    case_metrics["method"].isin(

        [

            "GradCAM",

            "LayerCAM",

        ]

    )

].copy()


comparison_df = cam_metrics.merge(

    random_reference,

    on=[

        "case_id",

        "lesion_id",

        "outcome_group",

        "model",

        "layer",

        "target_mode",

        "target_class",

    ],

    how="inner",

    validate="one_to_one"

)


# Positive deletion advantage means lower deletion AUC than random.
comparison_df[
    "deletion_auc_advantage_vs_random"
] = (

    comparison_df["random_deletion_auc"]

    -

    comparison_df["deletion_auc"]

)


# Positive insertion advantage means higher insertion AUC than random.
comparison_df[
    "insertion_auc_advantage_vs_random"
] = (

    comparison_df["insertion_auc"]

    -

    comparison_df["random_insertion_auc"]

)


atomic_csv_save(

    comparison_df,

    OUTPUT_DIR / "faithfulness_vs_random_per_case.csv"

)


# ============================================================
# 41. RANDOM CONTROL SUMMARY
# ============================================================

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

            lambda values: float(

                np.mean(values > 0)

            )

        ),

        proportion_better_insertion=(

            "insertion_auc_advantage_vs_random",

            lambda values: float(

                np.mean(values > 0)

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
# 42. MEAN DELETION / INSERTION CURVES
# ============================================================

print("\n[14] CALCULATING MEAN CURVES")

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
# 43. PLOT MEAN DELETION / INSERTION CURVES
# ============================================================

print("\n[15] GENERATING DELETION / INSERTION PLOTS")

for layer_name in LAYER_CONFIG:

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

        ax.set_xlim(
            0,
            1
        )

        ax.set_ylim(
            0,
            1
        )

        ax.set_title(

            f"{curve_type.title()} Curve - {layer_name}"

        )

        ax.grid(
            alpha=0.25
        )

        ax.legend(
            fontsize=8
        )

        fig.tight_layout()

        fig.savefig(

            OUTPUT_DIR / (

                f"{curve_type}_curve_"

                f"{layer_name}.png"

            ),

            dpi=220,

            bbox_inches="tight"

        )

        plt.close(fig)


# ============================================================
# 44. PLOT AUC COMPARISON
# ============================================================

print("\n[16] GENERATING AUC COMPARISON PLOTS")

for layer_name in LAYER_CONFIG:

    for auc_column, plot_title, filename in [

        (

            "deletion_auc",

            "Deletion AUC (lower is better)",

            "deletion_auc_summary",

        ),

        (

            "insertion_auc",

            "Insertion AUC (higher is better)",

            "insertion_auc_summary",

        ),

    ]:

        subset = case_metrics[

            (case_metrics["layer"] == layer_name)

            &

            (case_metrics["target_mode"] == "predicted")

        ]

        pivot = subset.pivot_table(

            index=[

                "model",

                "method",

            ],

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
# 45. ENDPOINT SUMMARY
# ============================================================

print("\n[17] CREATING ENDPOINT SUMMARY")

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
# 46. PROTOCOL AUDIT
# ============================================================

print("\n[18] WRITING PROTOCOL AUDIT")

audit = {

    "experiment": (
        "Deletion-insertion explanation faithfulness analysis"
    ),

    "dataset": (
        "Labeled BCN external evaluation subset"
    ),

    "metadata": str(
        METADATA_PATH
    ),

    "image_root": str(
        IMAGE_ROOT
    ),

    "selected_cases": str(
        SELECTED_CASES_PATH
    ),

    "number_of_selected_images": int(
        len(selected_df)
    ),

    "number_of_unique_selected_lesions": int(
        selected_df["lesion_id"].nunique()
    ),

    "models": {

        name: str(path)

        for name, path in CHECKPOINTS.items()

    },

    "methods": [

        "GradCAM",

        "LayerCAM",

        "Random spatial ordering control",

    ],

    "feature_layers": LAYER_CONFIG,

    "target_mode": "predicted class",

    "include_true_class_target": (
        INCLUDE_TRUE_CLASS_TARGET
    ),

    "baseline": {

        "type": "Gaussian blur",

        "radius": BLUR_RADIUS,

        "image_size": [
            IMAGE_SIZE,
            IMAGE_SIZE
        ],

    },

    "perturbation": {

        "steps": N_STEPS,

        "requested_fractions": [

            float(x)

            for x in np.linspace(
                0,
                1,
                N_STEPS + 1
            )

        ],

        "unit": "Native CAM spatial feature-grid cells",

        "mask_application": (
            "The same spatial mask is applied to all RGB channels."
        ),

    },

    "random_controls": {

        "number_of_random_orders": N_RANDOM_ORDERS,

        "seed": SEED,

        "shared_across_models": True,

    },

    "metrics": {

        "deletion_auc": (
            "Lower values indicate faster target-probability reduction."
        ),

        "insertion_auc": (
            "Higher values indicate faster target-probability recovery."
        ),

        "integration": (
            "Manual NumPy-compatible trapezoidal integration."
        ),

        "random_comparison": (
            "Descriptive paired difference relative to mean random ordering."
        ),

    },

    "resume": {

        "per_case_cache": True,

        "cache_directory": str(
            CASE_CACHE_DIR
        ),

        "cache_signature": CACHE_SIGNATURE,

    },

    "prediction_validation": {

        "performed": True,

        "mae_tolerance": PREDICTION_MAE_TOLERANCE,

    },

    "model_training_performed": False,

    "fine_tuning_performed": False,

    "external_label_based_tuning": False,

    "limitations": [

        "Results depend on the selected blurred baseline.",

        "Perturbations operate on feature-grid patches, not individual pixels.",

        "7x7 and 14x14 feature grids have different spatial granularity.",

        "Masking may introduce distribution shifts and edge artefacts.",

        "The 42 cases were deliberately selected illustrative examples.",

        "Summary statistics are descriptive and not population-level "
        "confirmatory inference.",

        "Deletion/insertion AUC is not clinical localization accuracy.",

        "No lesion segmentation masks were used.",

        "The BCN subset is not the official BCN20000 test set.",

        "Patient-level clustering was unavailable.",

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
# 47. FINAL SUMMARY
# ============================================================

total_elapsed = (

    time.time() - start_time

) / 60


print("\n" + "=" * 76)

print("EXPLANATION FAITHFULNESS ANALYSIS COMPLETE")

print("=" * 76)

print(
    "Selected images:",
    len(selected_df)
)

print(
    "Unique lesions:",
    selected_df["lesion_id"].nunique()
)

print(
    "Models:",
    len(MODEL_NAMES)
)

print(
    "CAM methods: GradCAM, LayerCAM"
)

print(
    "Feature levels:",
    list(LAYER_CONFIG.keys())
)

print(
    "Random controls per layer:",
    N_RANDOM_ORDERS
)

print(
    "Newly completed cases:",
    completed_cases
)

print(
    "Previously cached cases:",
    skipped_cases
)

print(
    "Elapsed minutes:",
    round(total_elapsed, 2)
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(
    OUTPUT_DIR.iterdir()
):

    if file.is_file():

        print("-", file.name)

print("\nCase cache:")
print(CASE_CACHE_DIR)

print("\nNo model training or fine-tuning performed.")

print("=" * 76)
