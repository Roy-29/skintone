
# ============================================================
# 42_swin_robustness_cluster_analysis.py
#
# Robustness evaluation of three Swin-Tiny variants
# Dataset: Labeled BCN external evaluation subset
#
# Features:
#   1. Six image corruption types, three severity levels
#   2. Resumable inference with condition-level cache
#   3. Partial checkpoints every 50 batches
#   4. Clean probability cross-check against existing CSV files
#   5. Image-level and lesion-level evaluation
#   6. Paired class-stratified lesion-cluster bootstrap
#   7. Paired degradation vs clean comparison
#   8. Paired model comparisons with Bonferroni CIs
#
# No model training or fine-tuning.
# No BCN-label-based model selection.
# ============================================================


# ============================================================
# 1. IMPORTS
# ============================================================

import os
import io
import json
import time
import hashlib
import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from PIL import Image, ImageEnhance, ImageFilter

from torchvision import transforms
from torchvision.models import swin_t

from sklearn.metrics import roc_auc_score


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
    ROOT / "reports" / "three_swin_variants_robustness"
)

CACHE_DIR = OUTPUT_DIR / "condition_cache"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Checkpoints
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
# Existing clean prediction CSV files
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
# Classes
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

PROB_COLS = [
    f"prob_{c}" for c in CLASSES
]

N_CLASSES = len(CLASSES)


# ------------------------------------------------------------
# Inference configuration
# ------------------------------------------------------------

IMAGE_SIZE = 224
RESIZE_SIZE = 256

BATCH_SIZE = 16
NUM_WORKERS = 0

PIN_MEMORY = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ------------------------------------------------------------
# Bootstrap configuration
# ------------------------------------------------------------

BOOTSTRAP_REPLICATES = 2000

SEED = 20261106

EPS = 1e-12


# ------------------------------------------------------------
# Resume configuration
# ------------------------------------------------------------

# Save partial predictions after every 50 batches.
CHECKPOINT_EVERY_BATCHES = 50

# Clean prediction comparison tolerance.
CLEAN_MAE_TOLERANCE = 0.02

# Change this version whenever preprocessing or cache
# interpretation is deliberately modified.
CACHE_PROTOCOL_VERSION = "robustness_v2_resume"


# ------------------------------------------------------------
# ImageNet normalization
# ------------------------------------------------------------

MEAN = [
    0.485,
    0.456,
    0.406,
]

STD = [
    0.229,
    0.224,
    0.225,
]


print("=" * 72)
print("THREE SWIN VARIANTS - ROBUSTNESS ANALYSIS")
print("=" * 72)

print("Device:", DEVICE)
print("Root:", ROOT)
print("Output:", OUTPUT_DIR)
print("Cache:", CACHE_DIR)


# ============================================================
# 3. CORRUPTION CONDITIONS
# ============================================================

CONDITIONS = [

    ("clean", "clean", None),

    # Brightness
    ("brightness_s1", "brightness", 0.85),
    ("brightness_s2", "brightness", 0.70),
    ("brightness_s3", "brightness", 0.55),

    # Contrast
    ("contrast_s1", "contrast", 0.85),
    ("contrast_s2", "contrast", 0.70),
    ("contrast_s3", "contrast", 0.55),

    # Gaussian blur
    ("blur_s1", "blur", 0.5),
    ("blur_s2", "blur", 1.0),
    ("blur_s3", "blur", 1.5),

    # JPEG compression
    ("jpeg_s1", "jpeg", 75),
    ("jpeg_s2", "jpeg", 50),
    ("jpeg_s3", "jpeg", 30),

    # Gaussian noise
    ("noise_s1", "noise", 0.02),
    ("noise_s2", "noise", 0.05),
    ("noise_s3", "noise", 0.10),

    # Resolution reduction
    ("resolution_s1", "resolution", 112),
    ("resolution_s2", "resolution", 56),
    ("resolution_s3", "resolution", 28),

]


CONDITION_NAMES = [
    item[0] for item in CONDITIONS
]

MODEL_NAMES = list(CHECKPOINTS.keys())

PRIMARY_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
]


# ============================================================
# 4. GENERAL HELPERS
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


def check_probability_matrix(
    probabilities,
    model_name,
    condition_name
):

    if probabilities.shape != (
        N_IMAGES,
        N_CLASSES
    ):

        raise ValueError(
            f"Invalid shape: {model_name}, {condition_name}, "
            f"{probabilities.shape}"
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            f"Non-finite probability: {model_name}, {condition_name}"
        )

    if (probabilities < -1e-6).any():

        raise ValueError(
            f"Negative probabilities: {model_name}, {condition_name}"
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-4
    ):

        raise ValueError(
            f"Probability rows do not sum to 1: "
            f"{model_name}, {condition_name}"
        )


# ============================================================
# 5. LOAD CHECKPOINTS
# ============================================================

print("\n[1] VERIFYING CHECKPOINT FILES")

for model_name, checkpoint_path in CHECKPOINTS.items():

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint missing:\n{checkpoint_path}"
        )

    print(f"{model_name}: {checkpoint_path}")


# ============================================================
# 6. CHECKPOINT STATE DICTIONARY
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
            f"Unable to extract state dictionary: {checkpoint_path}"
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

    # Remove common wrappers.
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
# 7. BUILD SWIN MODEL
# ============================================================

def build_swin_from_checkpoint(checkpoint_path):

    state = extract_state_dict(checkpoint_path)

    keys = list(state.keys())

    is_torchvision = any(
        key.startswith("features.")
        for key in keys
    )

    is_timm = (
        any(
            key.startswith("patch_embed.")
            for key in keys
        )
        or any(
            key.startswith("layers.")
            for key in keys
        )
    )

    if is_torchvision:

        print("Architecture: torchvision Swin-Tiny")

        model = swin_t(weights=None)

        in_features = model.head.in_features

        model.head = nn.Linear(
            in_features,
            N_CLASSES
        )

    elif is_timm:

        print("Architecture: timm Swin-Tiny")

        try:

            import timm

        except ImportError as exc:

            raise ImportError(
                "Install timm first: pip install timm"
            ) from exc

        model = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False,
            num_classes=N_CLASSES
        )

    else:

        raise RuntimeError(
            "Unknown Swin checkpoint architecture.\n"
            "Checkpoint keys:\n"
            + "\n".join(keys[:20])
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
            f"Checkpoint mismatch: {checkpoint_path}\n"
            f"Missing keys: {missing[:20]}\n"
            f"Unexpected keys: {unexpected[:20]}"
        )

    model.to(DEVICE)

    model.eval()

    return model


# ============================================================
# 8. LOAD ALL THREE MODELS
# ============================================================

print("\n[2] LOADING THREE MODELS")

MODELS = {}

for model_name, checkpoint_path in CHECKPOINTS.items():

    print("\nLoading:", model_name)

    model = build_swin_from_checkpoint(
        checkpoint_path
    )

    MODELS[model_name] = model

    print("Successfully loaded:", model_name)


# ============================================================
# 9. LOAD BCN METADATA
# ============================================================

print("\n[3] LOADING BCN METADATA")

if not METADATA_PATH.exists():

    raise FileNotFoundError(METADATA_PATH)

meta = pd.read_csv(METADATA_PATH)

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
        "Duplicate image filename found in metadata."
    )

if meta["lesion_id"].eq("").any():

    raise ValueError(
        "Blank lesion ID detected."
    )

if meta["image_key"].eq("").any():

    raise ValueError(
        "Blank image filename detected."
    )

unknown_classes = (
    set(meta["true_label"]) - set(CLASSES)
)

if unknown_classes:

    raise ValueError(
        f"Unknown diagnostic labels: {unknown_classes}"
    )

N_IMAGES = len(meta)

EXPECTED_IMAGE_KEYS = (
    meta["image_key"].astype(str).to_numpy()
)

Y_IMAGE = np.array(
    [
        CLASSES.index(label)
        for label in meta["true_label"]
    ],
    dtype=np.int64
)

print("Images:", N_IMAGES)


# ============================================================
# 10. INDEX BCN IMAGE FILES
# ============================================================

print("\n[4] INDEXING IMAGE FILES")

if not IMAGE_ROOT.exists():

    raise FileNotFoundError(IMAGE_ROOT)

image_extensions = {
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

    if path.suffix.lower() not in image_extensions:
        continue

    key = path.name.lower()

    if key in image_file_map:

        raise RuntimeError(
            f"Duplicate image basename detected:\n"
            f"{image_file_map[key]}\n{path}"
        )

    image_file_map[key] = path


missing_images = [
    key
    for key in EXPECTED_IMAGE_KEYS
    if key not in image_file_map
]

if missing_images:

    raise FileNotFoundError(
        f"{len(missing_images)} images not found.\n"
        f"Examples: {missing_images[:10]}"
    )

IMAGE_PATHS = [
    image_file_map[key]
    for key in EXPECTED_IMAGE_KEYS
]

print("All metadata images found:", len(IMAGE_PATHS))


# ============================================================
# 11. LESION CLUSTER INDEX
# ============================================================

print("\n[5] BUILDING LESION CLUSTERS")

cluster_label_counts = (
    meta.groupby("lesion_id")["true_label"].nunique()
)

if (cluster_label_counts > 1).any():

    raise ValueError(
        "A lesion has multiple diagnostic labels."
    )

cluster_table = (
    meta[
        ["lesion_id", "true_label"]
    ]
    .drop_duplicates()
    .sort_values("lesion_id")
    .reset_index(drop=True)
)

LESION_IDS = cluster_table["lesion_id"].tolist()

CLUSTER_MAP = {
    lesion_id: index
    for index, lesion_id in enumerate(LESION_IDS)
}

IMAGE_TO_CLUSTER = (
    meta["lesion_id"]
    .map(CLUSTER_MAP)
    .to_numpy(dtype=np.int64)
)

N_CLUSTERS = len(LESION_IDS)

Y_LESION = np.array(
    [
        CLASSES.index(label)
        for label in cluster_table["true_label"]
    ],
    dtype=np.int64
)

CLUSTER_SIZES = np.bincount(
    IMAGE_TO_CLUSTER,
    minlength=N_CLUSTERS
)

if (CLUSTER_SIZES == 0).any():

    raise ValueError(
        "Empty lesion cluster detected."
    )

print("Unique lesions:", N_CLUSTERS)


# ============================================================
# 12. CACHE SIGNATURE
# ============================================================

print("\n[6] PREPARING CACHE SIGNATURE")


def file_signature(path):

    stat = path.stat()

    return {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


metadata_hash = hashlib.sha256(
    (
        meta[
            ["image_key", "lesion_id", "true_label"]
        ]
        .to_csv(index=False)
    ).encode("utf-8")
).hexdigest()


checkpoint_signatures = {

    name: file_signature(path)

    for name, path in CHECKPOINTS.items()

}

prediction_signatures = {

    name: file_signature(path)

    for name, path in PREDICTION_FILES.items()

    if path.exists()

}

signature_payload = {

    "protocol_version": CACHE_PROTOCOL_VERSION,

    "metadata_hash": metadata_hash,

    "metadata_path": str(METADATA_PATH),

    "image_root": str(IMAGE_ROOT),

    "n_images": int(N_IMAGES),

    "n_lesions": int(N_CLUSTERS),

    "classes": CLASSES,

    "checkpoints": checkpoint_signatures,

    "clean_prediction_files": prediction_signatures,

    "conditions": CONDITIONS,

    "preprocessing": {
        "resize": [RESIZE_SIZE, RESIZE_SIZE],
        "center_crop": [IMAGE_SIZE, IMAGE_SIZE],
        "normalization": "ImageNet",
    },

    "batch_size": BATCH_SIZE,

}

CACHE_SIGNATURE = hashlib.sha256(
    json.dumps(
        signature_payload,
        sort_keys=True,
        default=str
    ).encode("utf-8")
).hexdigest()

print("Cache signature:", CACHE_SIGNATURE[:16])


# ============================================================
# 13. ATOMIC NPZ SAVE
# ============================================================

def atomic_save_npz(path, **arrays):

    path = Path(path)

    temp_path = path.with_name(
        path.stem + ".tmp.npz"
    )

    np.savez_compressed(
        temp_path,
        **arrays
    )

    # Atomic replacement.
    os.replace(
        temp_path,
        path
    )


# ============================================================
# 14. CACHE PAYLOAD
# ============================================================

def make_cache_payload(
    condition_name,
    probabilities,
    status,
    processed_count
):

    payload = {

        "image_keys": EXPECTED_IMAGE_KEYS,

        "cache_signature": np.array(
            CACHE_SIGNATURE
        ),

        "condition_name": np.array(
            condition_name
        ),

        "model_names": np.array(
            MODEL_NAMES
        ),

        "status": np.array(
            status
        ),

        "processed_count": np.array(
            int(processed_count),
            dtype=np.int64
        ),

    }

    for model_name in MODEL_NAMES:

        payload[model_name] = probabilities[
            model_name
        ]

    return payload


# ============================================================
# 15. VALIDATE CACHE HEADER
# ============================================================

def validate_cache_header(
    data,
    condition_name
):

    if "cache_signature" not in data:

        raise ValueError(
            "Cache missing cache_signature."
        )

    stored_signature = str(
        data["cache_signature"].item()
    )

    if stored_signature != CACHE_SIGNATURE:

        raise RuntimeError(
            f"Cache signature mismatch: {condition_name}\n"
            "Checkpoint, metadata, or protocol may have changed.\n"
            "Use a new output folder or remove the old condition_cache."
        )

    stored_condition = str(
        data["condition_name"].item()
    )

    if stored_condition != condition_name:

        raise ValueError(
            f"Cache condition mismatch: {condition_name}"
        )

    stored_models = (
        data["model_names"].astype(str).tolist()
    )

    if stored_models != MODEL_NAMES:

        raise ValueError(
            "Cache model order mismatch."
        )

    cached_keys = data["image_keys"].astype(str)

    if not np.array_equal(
        cached_keys,
        EXPECTED_IMAGE_KEYS
    ):

        raise ValueError(
            f"Image order mismatch in cache: {condition_name}"
        )


# ============================================================
# 16. LOAD COMPLETE CACHE
# ============================================================

def load_complete_cache(
    cache_path,
    condition_name
):

    with np.load(
        cache_path,
        allow_pickle=False
    ) as data:

        validate_cache_header(
            data,
            condition_name
        )

        status = str(
            data["status"].item()
        )

        if status != "complete":

            raise ValueError(
                f"Cache is not complete: {condition_name}"
            )

        processed_count = int(
            data["processed_count"].item()
        )

        if processed_count != N_IMAGES:

            raise ValueError(
                f"Incomplete cached image count: {condition_name}"
            )

        probabilities = {}

        for model_name in MODEL_NAMES:

            probabilities[model_name] = (
                data[model_name].astype(np.float32)
            )

            check_probability_matrix(
                probabilities[model_name],
                model_name,
                condition_name
            )

    return probabilities


# ============================================================
# 17. LOAD PARTIAL CACHE
# ============================================================

def load_partial_cache(
    partial_path,
    condition_name
):

    with np.load(
        partial_path,
        allow_pickle=False
    ) as data:

        validate_cache_header(
            data,
            condition_name
        )

        status = str(
            data["status"].item()
        )

        if status != "partial":

            raise ValueError(
                f"Expected partial cache: {condition_name}"
            )

        processed_count = int(
            data["processed_count"].item()
        )

        if not 0 <= processed_count <= N_IMAGES:

            raise ValueError(
                f"Invalid partial progress: {condition_name}"
            )

        probabilities = {}

        for model_name in MODEL_NAMES:

            p = data[model_name].astype(np.float32)

            if p.shape != (
                N_IMAGES,
                N_CLASSES
            ):

                raise ValueError(
                    f"Invalid partial cache shape: {model_name}"
                )

            # Only completed prefix is validated.
            # Incomplete tail will be overwritten after resume.
            if processed_count > 0:

                completed_prefix = p[:processed_count]

                if not np.isfinite(
                    completed_prefix
                ).all():

                    raise ValueError(
                        f"Invalid partial prefix: {model_name}"
                    )

                if not np.allclose(
                    completed_prefix.sum(axis=1),
                    1.0,
                    atol=1e-4
                ):

                    raise ValueError(
                        f"Partial prefix probability error: {model_name}"
                    )

            probabilities[model_name] = p

    return probabilities, processed_count


# ============================================================
# 18. SAVE PARTIAL CONDITION CHECKPOINT
# ============================================================

def save_partial_cache(
    partial_path,
    condition_name,
    probabilities,
    processed_count
):

    payload = make_cache_payload(
        condition_name,
        probabilities,
        status="partial",
        processed_count=processed_count
    )

    atomic_save_npz(
        partial_path,
        **payload
    )


# ============================================================
# 19. IMAGE CORRUPTION FUNCTIONS
# ============================================================

RESAMPLE = Image.Resampling.BILINEAR

if not hasattr(Image, "Resampling"):

    RESAMPLE = Image.BILINEAR


def apply_corruption(
    image,
    corruption,
    severity,
    image_index
):

    if corruption == "clean":

        return image

    # --------------------------------------------------------
    # Brightness
    # --------------------------------------------------------

    if corruption == "brightness":

        return ImageEnhance.Brightness(
            image
        ).enhance(float(severity))

    # --------------------------------------------------------
    # Contrast
    # --------------------------------------------------------

    if corruption == "contrast":

        return ImageEnhance.Contrast(
            image
        ).enhance(float(severity))

    # --------------------------------------------------------
    # Gaussian blur
    # --------------------------------------------------------

    if corruption == "blur":

        return image.filter(
            ImageFilter.GaussianBlur(
                radius=float(severity)
            )
        )

    # --------------------------------------------------------
    # JPEG compression
    # --------------------------------------------------------

    if corruption == "jpeg":

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=int(severity)
        )

        buffer.seek(0)

        with Image.open(buffer) as compressed:

            result = compressed.convert("RGB").copy()

        buffer.close()

        return result

    # --------------------------------------------------------
    # Gaussian noise
    # --------------------------------------------------------

    if corruption == "noise":

        array = (
            np.asarray(
                image,
                dtype=np.float32
            ) / 255.0
        )

        noise_seed = (
            SEED
            + image_index * 1000003
            + int(float(severity) * 10000)
        )

        rng = np.random.default_rng(
            noise_seed
        )

        noise = rng.normal(
            loc=0.0,
            scale=float(severity),
            size=array.shape
        )

        corrupted = np.clip(
            array + noise,
            0.0,
            1.0
        )

        corrupted = (
            np.round(corrupted * 255.0)
            .astype(np.uint8)
        )

        return Image.fromarray(
            corrupted,
            mode="RGB"
        )

    # --------------------------------------------------------
    # Resolution reduction
    # --------------------------------------------------------

    if corruption == "resolution":

        low_size = int(severity)

        small = image.resize(
            (low_size, low_size),
            resample=RESAMPLE
        )

        restored = small.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            resample=RESAMPLE
        )

        return restored

    raise ValueError(
        f"Unknown corruption: {corruption}"
    )


# ============================================================
# 20. DATASET
# ============================================================

class BCNRobustnessDataset(Dataset):

    def __init__(
        self,
        image_paths,
        labels,
        corruption,
        severity
    ):

        self.image_paths = image_paths

        self.labels = labels

        self.corruption = corruption

        self.severity = severity

        # Matches Resize((256,256)) followed by CenterCrop(224).
        self.resize = transforms.Resize(
            (RESIZE_SIZE, RESIZE_SIZE)
        )

        self.center_crop = transforms.CenterCrop(
            IMAGE_SIZE
        )

        self.to_tensor = transforms.ToTensor()

        self.normalize = transforms.Normalize(
            mean=MEAN,
            std=STD
        )

    def __len__(self):

        return len(self.image_paths)

    def __getitem__(self, index):

        path = self.image_paths[index]

        try:

            with Image.open(path) as source:

                image = source.convert("RGB")

            # Original evaluation preprocessing.
            image = self.resize(image)

            image = self.center_crop(image)

            # Apply corruption after center crop.
            image = apply_corruption(
                image,
                self.corruption,
                self.severity,
                index
            )

            tensor = self.to_tensor(image)

            tensor = self.normalize(tensor)

        except Exception as exc:

            raise RuntimeError(
                f"Failed to process image:\n{path}"
            ) from exc

        return (
            tensor,
            int(self.labels[index]),
            int(index)
        )


# ============================================================
# 21. MODEL FORWARD HELPER
# ============================================================

def get_model_logits(
    model,
    images,
    model_name
):

    logits = model(images)

    if isinstance(logits, dict):

        if "logits" in logits:

            logits = logits["logits"]

        elif "output" in logits:

            logits = logits["output"]

        else:

            raise RuntimeError(
                f"Unknown dict model output: {model_name}"
            )

    if isinstance(logits, (tuple, list)):

        logits = logits[0]

    if not torch.is_tensor(logits):

        raise RuntimeError(
            f"Model output is not a tensor: {model_name}"
        )

    if logits.ndim != 2:

        raise RuntimeError(
            f"Expected 2D logits from {model_name}; "
            f"got {tuple(logits.shape)}"
        )

    if logits.shape[1] != N_CLASSES:

        raise RuntimeError(
            f"Incorrect output classes from {model_name}: "
            f"{logits.shape[1]}"
        )

    return logits


# ============================================================
# 22. RUN / RESUME INFERENCE FOR ONE CONDITION
# ============================================================

@torch.inference_mode()
def predict_condition(
    condition_name,
    corruption,
    severity
):

    cache_path = (
        CACHE_DIR / f"{condition_name}.npz"
    )

    partial_path = (
        CACHE_DIR / f"{condition_name}.partial.npz"
    )

    # --------------------------------------------------------
    # A. COMPLETE CACHE EXISTS
    # --------------------------------------------------------

    if cache_path.exists():

        print(
            "\nCompleted cache found:",
            cache_path.name
        )

        probabilities = load_complete_cache(
            cache_path,
            condition_name
        )

        print(
            "Verified complete cache:",
            condition_name
        )

        return probabilities

    # --------------------------------------------------------
    # B. INITIALIZE / RESUME
    # --------------------------------------------------------

    if partial_path.exists():

        print(
            "\nPartial cache found. Resuming:",
            partial_path.name
        )

        probabilities, processed_count = (
            load_partial_cache(
                partial_path,
                condition_name
            )
        )

        print(
            "Previously processed images:",
            processed_count
        )

    else:

        print(
            "\nNo cache found. Starting inference:",
            condition_name
        )

        probabilities = {

            model_name: np.zeros(
                (N_IMAGES, N_CLASSES),
                dtype=np.float32
            )

            for model_name in MODEL_NAMES

        }

        processed_count = 0

    # --------------------------------------------------------
    # C. CREATE DATASET
    # --------------------------------------------------------

    dataset = BCNRobustnessDataset(
        IMAGE_PATHS,
        Y_IMAGE,
        corruption,
        severity
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            PIN_MEMORY and DEVICE.type == "cuda"
        ),
        drop_last=False
    )

    start_time = time.time()

    # --------------------------------------------------------
    # D. INFERENCE LOOP
    # --------------------------------------------------------

    try:

        for batch_number, (
            images,
            _,
            indices
        ) in enumerate(loader):

            index_array = indices.numpy()

            batch_start = int(index_array[0])

            batch_end = int(index_array[-1]) + 1

            # Verify deterministic sequential loading.
            expected_indices = np.arange(
                batch_start,
                batch_end
            )

            if not np.array_equal(
                index_array,
                expected_indices
            ):

                raise RuntimeError(
                    "DataLoader order is not sequential."
                )

            # Skip already completed batches.
            if batch_end <= processed_count:

                continue

            # Partial batch overlap is not allowed.
            if batch_start != processed_count:

                raise RuntimeError(
                    f"Resume index mismatch: "
                    f"expected {processed_count}, "
                    f"got {batch_start}"
                )

            images = images.to(
                DEVICE,
                non_blocking=(
                    PIN_MEMORY and DEVICE.type == "cuda"
                )
            )

            # Run all three models on identical images.
            for model_name, model in MODELS.items():

                logits = get_model_logits(
                    model,
                    images,
                    model_name
                )

                probs = torch.softmax(
                    logits,
                    dim=1
                )

                probs_np = (
                    probs.detach()
                    .float()
                    .cpu()
                    .numpy()
                )

                probabilities[
                    model_name
                ][index_array] = probs_np

            # This batch is complete for all three models.
            processed_count = batch_end

            # ------------------------------------------------
            # SAVE PARTIAL CHECKPOINT
            # ------------------------------------------------

            if (
                (batch_number + 1)
                % CHECKPOINT_EVERY_BATCHES
                == 0
                or processed_count == N_IMAGES
            ):

                save_partial_cache(
                    partial_path,
                    condition_name,
                    probabilities,
                    processed_count
                )

                print(
                    f"{condition_name}: "
                    f"{processed_count}/{N_IMAGES} images "
                    f"| partial checkpoint saved"
                )

    except KeyboardInterrupt:

        # Save completed prefix before exiting.
        save_partial_cache(
            partial_path,
            condition_name,
            probabilities,
            processed_count
        )

        print("\nKeyboardInterrupt detected.")

        print(
            "Partial progress saved:",
            processed_count,
            "/",
            N_IMAGES
        )

        print(
            "Run the script again to resume this condition."
        )

        raise

    # --------------------------------------------------------
    # E. VERIFY COMPLETION
    # --------------------------------------------------------

    if processed_count != N_IMAGES:

        save_partial_cache(
            partial_path,
            condition_name,
            probabilities,
            processed_count
        )

        raise RuntimeError(
            f"Inference incomplete: {condition_name}\n"
            f"Processed: {processed_count}/{N_IMAGES}"
        )

    for model_name, p in probabilities.items():

        check_probability_matrix(
            p,
            model_name,
            condition_name
        )

    # --------------------------------------------------------
    # F. SAVE COMPLETE CACHE
    # --------------------------------------------------------

    complete_payload = make_cache_payload(
        condition_name,
        probabilities,
        status="complete",
        processed_count=N_IMAGES
    )

    atomic_save_npz(
        cache_path,
        **complete_payload
    )

    # Remove partial file only after complete cache is saved.
    if partial_path.exists():

        partial_path.unlink()

    elapsed = (
        time.time() - start_time
    ) / 60

    print(
        f"Condition complete: {condition_name} "
        f"| {elapsed:.2f} minutes"
    )

    print(
        "Complete cache saved:",
        cache_path.name
    )

    return probabilities


# ============================================================
# 23. CLEAN PREDICTION CROSS-CHECK
# ============================================================

def validate_clean_predictions(
    clean_predictions
):

    print("\n[7] VALIDATING CLEAN PREDICTIONS")

    rows = []

    for model_name, prediction_path in PREDICTION_FILES.items():

        if not prediction_path.exists():

            raise FileNotFoundError(
                f"Clean prediction CSV missing:\n{prediction_path}"
            )

        old = pd.read_csv(
            prediction_path
        )

        fname_col = find_col(
            old,
            [
                "bcn_filename",
                "image_identifier",
                "image_id",
                "filename",
                "file_name",
            ]
        )

        old["image_key"] = (
            old[fname_col].map(filename_key)
        )

        if old["image_key"].duplicated().any():

            raise ValueError(
                f"{model_name}: duplicate filename in old CSV."
            )

        if set(old["image_key"]) != set(EXPECTED_IMAGE_KEYS):

            raise ValueError(
                f"{model_name}: filename set does not match metadata."
            )

        missing_prob_cols = [
            col
            for col in PROB_COLS
            if col not in old.columns
        ]

        if missing_prob_cols:

            raise ValueError(
                f"{model_name}: missing probability columns "
                f"{missing_prob_cols}"
            )

        old = (
            old.set_index("image_key")
            .loc[EXPECTED_IMAGE_KEYS]
            .reset_index()
        )

        old_probs = (
            old[PROB_COLS]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=np.float32)
        )

        if not np.isfinite(old_probs).all():

            raise ValueError(
                f"{model_name}: non-finite old predictions."
            )

        if not np.allclose(
            old_probs.sum(axis=1),
            1.0,
            atol=1e-3
        ):

            raise ValueError(
                f"{model_name}: invalid probability sums in old CSV."
            )

        new_probs = clean_predictions[
            model_name
        ]

        mae = float(
            np.mean(
                np.abs(old_probs - new_probs)
            )
        )

        max_abs = float(
            np.max(
                np.abs(old_probs - new_probs)
            )
        )

        rows.append({

            "model": model_name,

            "mean_absolute_probability_difference": mae,

            "maximum_absolute_probability_difference": max_abs,

            "tolerance": CLEAN_MAE_TOLERANCE,

            "passed": mae <= CLEAN_MAE_TOLERANCE,

        })

        print(
            f"{model_name}: "
            f"MAE={mae:.8f} | "
            f"MaxAbs={max_abs:.8f}"
        )

        if mae > CLEAN_MAE_TOLERANCE:

            raise RuntimeError(
                f"\nCLEAN PREDICTION MISMATCH: {model_name}\n"
                f"MAE = {mae:.8f}\n"
                f"Allowed tolerance = {CLEAN_MAE_TOLERANCE}\n\n"
                "Robustness evaluation stopped. "
                "Check the checkpoint, model architecture, "
                "preprocessing, and class order."
            )

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT_DIR / "clean_prediction_crosscheck.csv",
        index=False
    )

    print(
        "\nAll three models passed the clean probability cross-check."
    )

    return result


# ============================================================
# 24. RUN ALL CONDITIONS WITH RESUME
# ============================================================

print("\n[8] RUNNING / RESUMING ALL CONDITIONS")

all_image_probabilities = {}

for (
    condition_name,
    corruption,
    severity
) in CONDITIONS:

    print("\n" + "=" * 72)

    print(
        f"CONDITION: {condition_name} "
        f"| corruption={corruption} "
        f"| severity={severity}"
    )

    condition_predictions = predict_condition(
        condition_name,
        corruption,
        severity
    )

    all_image_probabilities[
        condition_name
    ] = condition_predictions

    # Verify clean predictions before continuing.
    if condition_name == "clean":

        try:

            validate_clean_predictions(
                condition_predictions
            )

        except Exception:

            # Do not leave a bad clean cache available for reuse.
            clean_cache = (
                CACHE_DIR / "clean.npz"
            )

            if clean_cache.exists():

                clean_cache.unlink()

            raise


print("\nAll 19 conditions completed or loaded from cache.")


# ============================================================
# 25. BUILD LESION-LEVEL PROBABILITIES
# ============================================================

print("\n[9] BUILDING LESION-LEVEL PROBABILITIES")

all_lesion_probabilities = {}

for condition_name, model_predictions in all_image_probabilities.items():

    all_lesion_probabilities[
        condition_name
    ] = {}

    for model_name, image_probs in model_predictions.items():

        sums = np.zeros(
            (N_CLUSTERS, N_CLASSES),
            dtype=np.float64
        )

        np.add.at(
            sums,
            IMAGE_TO_CLUSTER,
            image_probs
        )

        lesion_probs = (
            sums / CLUSTER_SIZES[:, None]
        ).astype(np.float32)

        check_lesion_probabilities = (
            lesion_probs.sum(axis=1)
        )

        if not np.allclose(
            check_lesion_probabilities,
            1.0,
            atol=1e-4
        ):

            raise ValueError(
                f"Lesion probability sum error: {model_name}"
            )

        all_lesion_probabilities[
            condition_name
        ][model_name] = lesion_probs

print("Lesion-level aggregation complete.")


# ============================================================
# 26. METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y,
    probabilities
):

    y = np.asarray(
        y,
        dtype=np.int64
    )

    p = np.asarray(
        probabilities,
        dtype=np.float64
    )

    predictions = p.argmax(axis=1)

    encoded = (
        y * N_CLASSES + predictions
    )

    cm = np.bincount(
        encoded,
        minlength=N_CLASSES * N_CLASSES
    ).reshape(
        N_CLASSES,
        N_CLASSES
    )

    true_count = cm.sum(axis=1)

    pred_count = cm.sum(axis=0)

    tp = np.diag(cm)

    recall = np.divide(
        tp,
        true_count,
        out=np.zeros(N_CLASSES, dtype=float),
        where=true_count > 0
    )

    precision = np.divide(
        tp,
        pred_count,
        out=np.zeros(N_CLASSES, dtype=float),
        where=pred_count > 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(N_CLASSES, dtype=float),
        where=(precision + recall) > 0
    )

    accuracy = float(
        np.mean(predictions == y)
    )

    balanced_accuracy = float(
        np.mean(recall)
    )

    macro_f1 = float(
        np.mean(f1)
    )

    one_hot = np.eye(N_CLASSES)[y]

    brier = float(
        np.mean(
            np.sum(
                (p - one_hot) ** 2,
                axis=1
            )
        )
    )

    true_probability = p[
        np.arange(len(y)),
        y
    ]

    nll = float(
        -np.mean(
            np.log(
                np.clip(
                    true_probability,
                    EPS,
                    1.0
                )
            )
        )
    )

    try:

        macro_auroc = float(
            roc_auc_score(
                y,
                p,
                multi_class="ovr",
                average="macro"
            )
        )

    except ValueError:

        macro_auroc = np.nan

    return {

        "accuracy": accuracy,

        "balanced_accuracy": balanced_accuracy,

        "macro_f1": macro_f1,

        "macro_auroc": macro_auroc,

        "brier_score": brier,

        "nll": nll,

        "confusion_matrix": cm,

        "classwise_precision": precision,

        "classwise_recall": recall,

        "classwise_f1": f1,

    }


# ============================================================
# 27. CALCULATE IMAGE AND LESION POINT ESTIMATES
# ============================================================

print("\n[10] CALCULATING POINT ESTIMATES")

point_rows = []

classwise_rows = []

confusion_arrays = {}

evaluation_units = {

    "image": (
        Y_IMAGE,
        all_image_probabilities
    ),

    "lesion": (
        Y_LESION,
        all_lesion_probabilities
    ),

}

for unit, (
    y,
    condition_predictions
) in evaluation_units.items():

    print("\nEvaluation unit:", unit)

    for condition_name, model_predictions in condition_predictions.items():

        for model_name, probabilities in model_predictions.items():

            scores = calculate_metrics(
                y,
                probabilities
            )

            point_rows.append({

                "condition": condition_name,

                "model": model_name,

                "evaluation_unit": unit,

                "n_observations": len(y),

                "accuracy": scores["accuracy"],

                "balanced_accuracy": scores["balanced_accuracy"],

                "macro_f1": scores["macro_f1"],

                "macro_auroc": scores["macro_auroc"],

                "brier_score": scores["brier_score"],

                "nll": scores["nll"],

            })

            confusion_arrays[
                f"{unit}_{condition_name}_{model_name}"
            ] = scores["confusion_matrix"]

            # Class-wise analysis for lesion-level predictions.
            if unit == "lesion":

                for k, class_name in enumerate(CLASSES):

                    classwise_rows.append({

                        "condition": condition_name,

                        "model": model_name,

                        "class": class_name,

                        "precision": float(
                            scores["classwise_precision"][k]
                        ),

                        "recall": float(
                            scores["classwise_recall"][k]
                        ),

                        "f1": float(
                            scores["classwise_f1"][k]
                        ),

                        "number_of_lesions": int(
                            np.sum(Y_LESION == k)
                        ),

                    })

            print(
                f"{condition_name:18s} | "
                f"{model_name:22s} | "
                f"Acc={scores['accuracy']:.4f} | "
                f"BA={scores['balanced_accuracy']:.4f} | "
                f"MacroF1={scores['macro_f1']:.4f}"
            )


point_df = pd.DataFrame(
    point_rows
)

point_df.to_csv(
    OUTPUT_DIR / "robustness_point_estimates.csv",
    index=False
)


pd.DataFrame(
    classwise_rows
).to_csv(
    OUTPUT_DIR / "robustness_lesion_classwise_metrics.csv",
    index=False
)


np.savez_compressed(
    OUTPUT_DIR / "robustness_confusion_matrices.npz",
    **confusion_arrays
)


# ============================================================
# 28. STRATIFIED LESION-CLUSTER BOOTSTRAP SAMPLES
# ============================================================

print("\n[11] GENERATING BOOTSTRAP SAMPLES")

def generate_stratified_cluster_samples():

    rng = np.random.default_rng(
        SEED
    )

    members_by_class = [

        np.flatnonzero(
            Y_LESION == k
        )

        for k in range(N_CLASSES)

    ]

    for k, members in enumerate(members_by_class):

        if len(members) == 0:

            raise ValueError(
                f"No lesions for class {CLASSES[k]}"
            )

    sample_indices = np.empty(
        (
            BOOTSTRAP_REPLICATES,
            N_CLUSTERS
        ),
        dtype=np.int32
    )

    for rep in range(BOOTSTRAP_REPLICATES):

        sampled_parts = []

        for members in members_by_class:

            chosen = rng.choice(
                members,
                size=len(members),
                replace=True
            )

            sampled_parts.append(
                chosen
            )

        selected = np.concatenate(
            sampled_parts
        )

        rng.shuffle(
            selected
        )

        sample_indices[rep] = selected

        if (rep + 1) % 500 == 0:

            print(
                f"Generated bootstrap samples: "
                f"{rep+1}/{BOOTSTRAP_REPLICATES}"
            )

    return sample_indices


sample_indices = (
    generate_stratified_cluster_samples()
)


# ============================================================
# 29. FAST PRIMARY METRICS FOR BOOTSTRAP
# ============================================================

def fast_primary_metrics(
    y,
    probabilities
):

    predictions = probabilities.argmax(
        axis=1
    )

    encoded = (
        y * N_CLASSES + predictions
    )

    cm = np.bincount(
        encoded,
        minlength=N_CLASSES * N_CLASSES
    ).reshape(
        N_CLASSES,
        N_CLASSES
    )

    tp = np.diag(cm)

    actual = cm.sum(axis=1)

    predicted = cm.sum(axis=0)

    recall = np.divide(
        tp,
        actual,
        out=np.zeros(N_CLASSES, dtype=float),
        where=actual > 0
    )

    precision = np.divide(
        tp,
        predicted,
        out=np.zeros(N_CLASSES, dtype=float),
        where=predicted > 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(N_CLASSES, dtype=float),
        where=(precision + recall) > 0
    )

    accuracy = float(
        np.mean(predictions == y)
    )

    balanced_accuracy = float(
        np.mean(recall)
    )

    macro_f1 = float(
        np.mean(f1)
    )

    return np.array(
        [
            accuracy,
            balanced_accuracy,
            macro_f1,
        ],
        dtype=np.float32
    )


# ============================================================
# 30. PAIRED LESION-CLUSTER BOOTSTRAP
# ============================================================

print("\n[12] RUNNING PAIRED LESION-CLUSTER BOOTSTRAP")

n_conditions = len(CONDITION_NAMES)

n_models = len(MODEL_NAMES)

n_metrics = len(PRIMARY_METRICS)


# Dimensions:
# condition, model, bootstrap replicate, metric

bootstrap_values = np.zeros(
    (
        n_conditions,
        n_models,
        BOOTSTRAP_REPLICATES,
        n_metrics
    ),
    dtype=np.float32
)


condition_index = {

    name: i

    for i, name in enumerate(CONDITION_NAMES)

}

model_index = {

    name: i

    for i, name in enumerate(MODEL_NAMES)

}

metric_index = {

    name: i

    for i, name in enumerate(PRIMARY_METRICS)

}


start_time = time.time()

for rep in range(BOOTSTRAP_REPLICATES):

    idx = sample_indices[rep]

    y_boot = Y_LESION[idx]

    # Same sampled lesions for all conditions and models.
    for condition_name in CONDITION_NAMES:

        ci = condition_index[
            condition_name
        ]

        for model_name in MODEL_NAMES:

            mi = model_index[
                model_name
            ]

            probabilities = all_lesion_probabilities[
                condition_name
            ][model_name][idx]

            scores = fast_primary_metrics(
                y_boot,
                probabilities
            )

            bootstrap_values[
                ci,
                mi,
                rep,
                :
            ] = scores

    if (rep + 1) % 250 == 0:

        elapsed = (
            time.time() - start_time
        ) / 60

        print(
            f"Bootstrap: {rep+1}/{BOOTSTRAP_REPLICATES} "
            f"| {elapsed:.2f} minutes"
        )


# ============================================================
# 31. CONFIDENCE INTERVAL HELPER
# ============================================================

def confidence_interval(
    values,
    confidence=0.95
):

    alpha = 1.0 - confidence

    low, high = np.quantile(
        values,
        [
            alpha / 2,
            1 - alpha / 2
        ]
    )

    return (
        float(low),
        float(high)
    )


# ============================================================
# 32. CONDITION AND MODEL CONFIDENCE INTERVALS
# ============================================================

print("\n[13] CALCULATING CLUSTER CONFIDENCE INTERVALS")

ci_rows = []

delta_rows = []

clean_index = condition_index[
    "clean"
]


for condition_name in CONDITION_NAMES:

    ci = condition_index[
        condition_name
    ]

    for model_name in MODEL_NAMES:

        mi = model_index[
            model_name
        ]

        for metric in PRIMARY_METRICS:

            mj = metric_index[
                metric
            ]

            distribution = bootstrap_values[
                ci,
                mi,
                :,
                mj
            ]

            low, high = confidence_interval(
                distribution,
                confidence=0.95
            )

            point_value = float(
                point_df.loc[
                    (point_df["condition"] == condition_name)
                    & (point_df["model"] == model_name)
                    & (point_df["evaluation_unit"] == "lesion"),
                    metric
                ].iloc[0]
            )

            ci_rows.append({

                "condition": condition_name,

                "model": model_name,

                "metric": metric,

                "point_estimate": point_value,

                "ci_95_low": low,

                "ci_95_high": high,

            })

            # ------------------------------------------------
            # Paired difference vs clean
            # ------------------------------------------------

            clean_distribution = bootstrap_values[
                clean_index,
                mi,
                :,
                mj
            ]

            difference = (
                distribution - clean_distribution
            )

            delta_low, delta_high = confidence_interval(
                difference,
                confidence=0.95
            )

            clean_point = float(
                point_df.loc[
                    (point_df["condition"] == "clean")
                    & (point_df["model"] == model_name)
                    & (point_df["evaluation_unit"] == "lesion"),
                    metric
                ].iloc[0]
            )

            delta_rows.append({

                "condition": condition_name,

                "model": model_name,

                "metric": metric,

                "clean_point_estimate": clean_point,

                "condition_point_estimate": point_value,

                "point_difference_vs_clean": (
                    point_value - clean_point
                ),

                "paired_delta_ci_95_low": delta_low,

                "paired_delta_ci_95_high": delta_high,

                "performance_retention": (
                    point_value / clean_point
                    if clean_point > 0
                    else np.nan
                ),

            })


pd.DataFrame(
    ci_rows
).to_csv(
    OUTPUT_DIR / "robustness_lesion_cluster_cis.csv",
    index=False
)


pd.DataFrame(
    delta_rows
).to_csv(
    OUTPUT_DIR / "robustness_paired_degradation_vs_clean.csv",
    index=False
)


# ============================================================
# 33. PAIRED MODEL COMPARISONS
# ============================================================

print("\n[14] PAIRED MODEL COMPARISONS")

MODEL_PAIRS = [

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

# Bonferroni adjustment for three model-pair comparisons
# within each condition and metric.

BONFERRONI_CONFIDENCE = (
    1.0 - 0.05 / len(MODEL_PAIRS)
)

comparison_rows = []

for condition_name in CONDITION_NAMES:

    ci = condition_index[
        condition_name
    ]

    for model_a, model_b in MODEL_PAIRS:

        ia = model_index[
            model_a
        ]

        ib = model_index[
            model_b
        ]

        for metric in PRIMARY_METRICS:

            mj = metric_index[
                metric
            ]

            differences = (

                bootstrap_values[
                    ci, ia, :, mj
                ]

                -

                bootstrap_values[
                    ci, ib, :, mj
                ]

            )

            low95, high95 = confidence_interval(
                differences,
                confidence=0.95
            )

            low_adjusted, high_adjusted = (
                confidence_interval(
                    differences,
                    confidence=BONFERRONI_CONFIDENCE
                )
            )

            point_a = float(
                point_df.loc[
                    (point_df["condition"] == condition_name)
                    & (point_df["model"] == model_a)
                    & (point_df["evaluation_unit"] == "lesion"),
                    metric
                ].iloc[0]
            )

            point_b = float(
                point_df.loc[
                    (point_df["condition"] == condition_name)
                    & (point_df["model"] == model_b)
                    & (point_df["evaluation_unit"] == "lesion"),
                    metric
                ].iloc[0]
            )

            comparison_rows.append({

                "condition": condition_name,

                "comparison": (
                    f"{model_a} minus {model_b}"
                ),

                "metric": metric,

                "point_difference": (
                    point_a - point_b
                ),

                "ci_95_low": low95,

                "ci_95_high": high95,

                "ci_95_excludes_zero": (
                    low95 > 0 or high95 < 0
                ),

                "bonferroni_confidence_level": (
                    BONFERRONI_CONFIDENCE
                ),

                "bonferroni_ci_low": low_adjusted,

                "bonferroni_ci_high": high_adjusted,

                "bonferroni_ci_excludes_zero": (
                    low_adjusted > 0
                    or high_adjusted < 0
                ),

            })


pd.DataFrame(
    comparison_rows
).to_csv(
    OUTPUT_DIR / "robustness_paired_model_comparisons.csv",
    index=False
)


# ============================================================
# 34. SAVE ALL PREDICTION ARRAYS
# ============================================================

print("\n[15] SAVING PREDICTION ARRAYS")

prediction_arrays = {}

for condition_name, model_predictions in all_image_probabilities.items():

    for model_name, probabilities in model_predictions.items():

        key = (
            f"image_{condition_name}_{model_name}"
        )

        prediction_arrays[key] = probabilities


for condition_name, model_predictions in all_lesion_probabilities.items():

    for model_name, probabilities in model_predictions.items():

        key = (
            f"lesion_{condition_name}_{model_name}"
        )

        prediction_arrays[key] = probabilities


np.savez_compressed(
    OUTPUT_DIR / "robustness_predictions.npz",
    **prediction_arrays
)


# ============================================================
# 35. SAVE BOOTSTRAP DISTRIBUTIONS
# ============================================================

print("\n[16] SAVING BOOTSTRAP DISTRIBUTIONS")

np.savez_compressed(

    OUTPUT_DIR / "robustness_bootstrap_distributions.npz",

    bootstrap_values=bootstrap_values,

    bootstrap_indices=sample_indices,

    condition_names=np.array(
        CONDITION_NAMES
    ),

    model_names=np.array(
        MODEL_NAMES
    ),

    metric_names=np.array(
        PRIMARY_METRICS
    ),

)


# ============================================================
# 36. ROBUSTNESS PLOT
# ============================================================

print("\n[17] GENERATING ROBUSTNESS PLOT")

plot_df = point_df[
    point_df["evaluation_unit"] == "lesion"
].copy()


corruption_groups = [

    ("brightness", "Brightness"),

    ("contrast", "Contrast"),

    ("blur", "Gaussian blur"),

    ("jpeg", "JPEG compression"),

    ("noise", "Gaussian noise"),

    ("resolution", "Resolution reduction"),

]


fig, axes = plt.subplots(

    2,
    3,

    figsize=(17, 9),

    sharey=True,

)


for ax, (prefix, title) in zip(
    axes.flatten(),
    corruption_groups
):

    for model_name in MODEL_NAMES:

        rows = plot_df[

            (plot_df["model"] == model_name)

            &

            plot_df["condition"].str.startswith(
                prefix + "_"
            )

        ].copy()

        rows["severity"] = (

            rows["condition"]

            .str.extract(r"_s(\d+)$")[0]

            .astype(int)

        )

        rows = rows.sort_values(
            "severity"
        )

        ax.plot(

            rows["severity"],

            rows["macro_f1"],

            marker="o",

            label=model_name,

        )

    ax.set_title(title)

    ax.set_xlabel("Severity")

    ax.set_xticks([1, 2, 3])

    ax.grid(alpha=0.25)


axes[0, 0].set_ylabel(
    "Lesion-level Macro-F1"
)

axes[1, 0].set_ylabel(
    "Lesion-level Macro-F1"
)


handles, labels = (
    axes[0, 0].get_legend_handles_labels()
)

fig.legend(

    handles,

    labels,

    loc="lower center",

    ncol=3,

)


fig.suptitle(
    "Lesion-level Robustness Across Image Corruptions",
    fontsize=14
)

fig.tight_layout(
    rect=[0, 0.08, 1, 0.95]
)

fig.savefig(

    OUTPUT_DIR / "robustness_macro_f1_by_corruption.png",

    dpi=220

)

plt.close(fig)


# ============================================================
# 37. OPTIONAL ROBUSTNESS RETENTION PLOT
# ============================================================

print("\n[18] GENERATING PERFORMANCE RETENTION PLOT")

delta_df = pd.DataFrame(
    delta_rows
)

retention_df = delta_df[

    (delta_df["metric"] == "macro_f1")

    &

    (delta_df["condition"] != "clean")

].copy()


fig, ax = plt.subplots(
    figsize=(15, 7)
)


for model_name in MODEL_NAMES:

    rows = retention_df[
        retention_df["model"] == model_name
    ].copy()

    x = np.arange(
        len(rows)
    )

    ax.plot(

        x,

        rows["performance_retention"],

        marker="o",

        label=model_name,

    )


ax.axhline(
    1.0,
    linestyle="--",
    linewidth=1
)

ax.set_ylabel(
    "Macro-F1 retention relative to clean"
)

ax.set_xlabel(
    "Corruption condition index"
)

ax.set_title(
    "Lesion-level Macro-F1 Retention"
)

ax.grid(alpha=0.25)

ax.legend()

fig.tight_layout()

fig.savefig(

    OUTPUT_DIR / "robustness_macro_f1_retention.png",

    dpi=220

)

plt.close(fig)


# ============================================================
# 38. PROTOCOL AUDIT
# ============================================================

print("\n[19] WRITING PROTOCOL AUDIT")

audit = {

    "experiment": (
        "Three Swin variants robustness analysis"
    ),

    "dataset": (
        "Labeled BCN external evaluation subset"
    ),

    "image_root": str(IMAGE_ROOT),

    "metadata": str(METADATA_PATH),

    "number_of_images": int(N_IMAGES),

    "number_of_unique_lesions": int(N_CLUSTERS),

    "classes": CLASSES,

    "checkpoints": {

        model_name: str(path)

        for model_name, path in CHECKPOINTS.items()

    },

    "conditions": [

        {

            "condition": condition_name,

            "corruption": corruption,

            "severity": severity,

        }

        for (
            condition_name,
            corruption,
            severity
        ) in CONDITIONS

    ],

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

        "corruption_order": (
            "After resize and center crop, before tensor normalization"
        ),

    },

    "cache": {

        "enabled": True,

        "condition_cache_directory": str(CACHE_DIR),

        "partial_checkpoint_every_batches": (
            CHECKPOINT_EVERY_BATCHES
        ),

        "protocol_version": CACHE_PROTOCOL_VERSION,

        "cache_signature": CACHE_SIGNATURE,

    },

    "bootstrap": {

        "unit": "lesion_id",

        "stratification": "diagnostic class",

        "replicates": BOOTSTRAP_REPLICATES,

        "random_seed": SEED,

        "paired_across_models": True,

        "paired_across_conditions": True,

        "confidence_interval": "percentile",

    },

    "primary_metrics": PRIMARY_METRICS,

    "lesion_aggregation": (

        "Mean probabilities of all images belonging to the same lesion"
    ),

    "clean_prediction_check": {

        "performed": True,

        "mae_tolerance": CLEAN_MAE_TOLERANCE,

    },

    "model_training_performed": False,

    "fine_tuning_performed": False,

    "external_label_based_model_selection": False,

    "limitations": [

        "Synthetic corruptions do not represent all clinical imaging variations.",

        "Lesion-level aggregation uses mean image probabilities.",

        "Bonferroni adjustment is within each condition and metric "
        "for the three model-pair comparisons.",

        "No global multiplicity adjustment across all corruption "
        "conditions and metrics.",

        "Patient-level clustering was unavailable; lesion_id was used.",

        "The BCN subset is not the official BCN20000 test set.",

    ],

}


with open(

    OUTPUT_DIR / "robustness_protocol_audit.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        audit,
        file,
        indent=2
    )


# ============================================================
# 39. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 72)

print("ROBUSTNESS ANALYSIS COMPLETE")

print("=" * 72)

print("Images:", N_IMAGES)

print("Unique lesions:", N_CLUSTERS)

print("Models:", len(MODEL_NAMES))

print("Conditions:", len(CONDITION_NAMES))

print("Bootstrap replicates:", BOOTSTRAP_REPLICATES)


print("\nOutput directory:")

print(OUTPUT_DIR)


print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):

    if file.is_file():

        print("-", file.name)


print("\nCondition cache:")

for file in sorted(CACHE_DIR.glob("*.npz")):

    print("-", file.name)


print("\nOriginal prediction CSV files were not modified.")

print("No model training or fine-tuning was performed.")

print("=" * 72)
