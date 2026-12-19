
from pathlib import Path
from contextlib import nullcontext
import gc
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, efficientnet_b0

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)


# =========================================================
# PATHS
# =========================================================

ROOT = Path(r"D:\SkinLesionResearch")

HAM_DIRS = [
    Path(r"D:\dataverse_files\HAM10000_images_part_1"),
    Path(r"D:\dataverse_files\HAM10000_images_part_2"),
]

TEST_CSV = ROOT / "splits" / "test.csv"
MODEL_DIR = ROOT / "models"

OUTPUT_DIR = ROOT / "reports" / "corrected_internal_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

IMAGE_SIZE = 224
BATCH_SIZE = 4
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = False

MODELS = {
    "ResNet-50": {
        "type": "resnet50",
        "checkpoint": MODEL_DIR / "resnet50_baseline_best.pth",
    },
    "EfficientNet-B0": {
        "type": "efficientnet_b0",
        "checkpoint": MODEL_DIR / "efficientnet_b0_baseline_best.pth",
    },
    "Swin-Tiny": {
        "type": "swin_tiny",
        "checkpoint": MODEL_DIR / "swin_t_baseline_best.pth",
    },
}


# =========================================================
# TRANSFORM
# Same as baseline training validation transform
# =========================================================

eval_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# =========================================================
# VALIDATE PATHS
# =========================================================

def validate_paths():

    if not TEST_CSV.exists():
        raise FileNotFoundError(f"Missing CSV: {TEST_CSV}")

    for folder in HAM_DIRS:
        if not folder.exists():
            raise FileNotFoundError(
                f"Missing image folder: {folder}"
            )

    for name, config in MODELS.items():
        if not config["checkpoint"].exists():
            raise FileNotFoundError(
                f"Missing checkpoint for {name}: "
                f"{config['checkpoint']}"
            )


# =========================================================
# IMAGE INDEX
# =========================================================

def build_image_index():

    print("\nIndexing HAM10000 images...")

    index = {}

    for folder in HAM_DIRS:

        for path in folder.rglob("*"):

            if path.is_file() and path.suffix.lower() in (
                ".jpg", ".jpeg", ".png"
            ):
                index[path.stem] = path

    print("Indexed images:", len(index))

    return index


# =========================================================
# DATASET
# =========================================================

class HAMTestDataset(Dataset):

    def __init__(self, dataframe, image_index):

        self.df = dataframe.reset_index(drop=True)
        self.image_index = image_index

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_id = str(row["image_id"])
        label_name = str(row["dx"]).strip().lower()

        if image_id not in self.image_index:
            raise FileNotFoundError(
                f"Missing image: {image_id}"
            )

        if label_name not in CLASS_TO_INDEX:
            raise ValueError(
                f"Unknown class: {label_name}"
            )

        image_path = self.image_index[image_id]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        image = eval_transform(image)

        label = CLASS_TO_INDEX[label_name]

        return image, label, image_id


# =========================================================
# BUILD EXACT TRAINING ARCHITECTURE
# =========================================================

def build_model(model_type):

    if model_type == "resnet50":

        # Same framework and head as training script
        model = resnet50(weights=None)

        in_features = model.fc.in_features

        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, len(CLASS_NAMES)),
        )

    elif model_type == "efficientnet_b0":

        model = efficientnet_b0(weights=None)

        in_features = model.classifier[1].in_features

        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, len(CLASS_NAMES)),
        )

    elif model_type == "swin_tiny":

        model = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False,
            num_classes=len(CLASS_NAMES),
        )

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


# =========================================================
# LOAD CHECKPOINT
# =========================================================

def load_model(model_name, config):

    checkpoint_path = config["checkpoint"]

    print(f"\nLoading {model_name}")
    print("Checkpoint:", checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(checkpoint, dict):

        state = checkpoint.get(
            "model_state_dict",
            checkpoint.get("state_dict", checkpoint),
        )

    else:
        state = checkpoint

    cleaned_state = {}

    for key, value in state.items():

        new_key = key

        while new_key.startswith("module."):
            new_key = new_key[len("module."):]

        if new_key.startswith("_orig_mod."):
            new_key = new_key[len("_orig_mod."):]

        cleaned_state[new_key] = value

    model = build_model(config["type"])

    # Strict loading: no silently ignored weights
    model.load_state_dict(cleaned_state, strict=True)

    model.to(DEVICE)
    model.eval()

    print("Checkpoint loaded successfully.")

    if isinstance(checkpoint, dict):
        print("Epoch:", checkpoint.get("epoch", "N/A"))
        print(
            "Best validation Macro-F1:",
            checkpoint.get("best_macro_f1", "N/A"),
        )

    return model


# =========================================================
# EVALUATION
# =========================================================

def evaluate_model(model_name, model, loader):

    y_true = []
    y_pred = []
    y_prob = []
    image_ids = []

    print(f"\nEvaluating {model_name}...")

    with torch.inference_mode():

        for batch_index, (images, labels, ids) in enumerate(
            loader, start=1
        ):

            images = images.to(
                DEVICE,
                non_blocking=True,
            )

            if USE_AMP and DEVICE.type == "cuda":
                amp_context = torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                )
            else:
                amp_context = nullcontext()

            with amp_context:

                logits = model(images)

            probabilities = torch.softmax(
                logits.float(),
                dim=1,
            )

            predictions = torch.argmax(
                probabilities,
                dim=1,
            )

            y_true.extend(labels.numpy().tolist())

            y_pred.extend(
                predictions.cpu().numpy().tolist()
            )

            y_prob.extend(
                probabilities.cpu().numpy().tolist()
            )

            image_ids.extend(list(ids))

            if batch_index % 50 == 0:
                print(
                    f"Processed {len(y_true)}/{len(loader.dataset)}"
                )

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    accuracy = accuracy_score(y_true, y_pred)

    balanced_accuracy = balanced_accuracy_score(
        y_true, y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_auroc = roc_auc_score(
        y_true,
        y_prob,
        labels=np.arange(len(CLASS_NAMES)),
        multi_class="ovr",
        average="macro",
    )

    metrics = {
        "model": model_name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_auroc": macro_auroc,
    }

    # Per-image predictions
    predictions_df = pd.DataFrame({
        "image_id": image_ids,
        "true_label": [
            CLASS_NAMES[i] for i in y_true
        ],
        "predicted_label": [
            CLASS_NAMES[i] for i in y_pred
        ],
    })

    for i, class_name in enumerate(CLASS_NAMES):
        predictions_df[f"prob_{class_name}"] = y_prob[:, i]

    safe_name = (
        model_name.lower()
        .replace("-", "")
        .replace(" ", "_")
    )

    predictions_df.to_csv(
        OUTPUT_DIR / f"{safe_name}_predictions.csv",
        index=False,
    )

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / f"{safe_name}_classification_report.csv"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
    )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(
        OUTPUT_DIR / f"{safe_name}_confusion_matrix.csv"
    )

    return metrics


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 75)
    print("CORRECTED HAM10000 INTERNAL TEST EVALUATION")
    print("=" * 75)

    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "VRAM:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / 1024**3,
                2,
            ),
            "GB",
        )

    validate_paths()

    test_df = pd.read_csv(TEST_CSV)

    required_columns = {"image_id", "dx"}

    if not required_columns.issubset(test_df.columns):
        raise ValueError(
            f"Missing columns: {required_columns - set(test_df.columns)}"
        )

    test_df["dx"] = (
        test_df["dx"].astype(str).str.strip().str.lower()
    )

    test_df = test_df[
        test_df["dx"].isin(CLASS_NAMES)
    ].copy()

    image_index = build_image_index()

    dataset = HAMTestDataset(test_df, image_index)

    missing = [
        image_id
        for image_id in test_df["image_id"].astype(str)
        if image_id not in image_index
    ]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} test images missing. "
            f"Examples: {missing[:10]}"
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    print("\nInternal test images:", len(dataset))
    print("Batch size:", BATCH_SIZE)
    print("Preprocessing: Resize 256 -> CenterCrop 224")

    all_results = []

    for model_name, config in MODELS.items():

        model = load_model(model_name, config)

        result = evaluate_model(
            model_name,
            model,
            loader,
        )

        all_results.append(result)

        print("\nRESULT:", model_name)

        for key, value in result.items():
            if key != "model":
                print(f"{key}: {value:.6f}")

        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        OUTPUT_DIR / "corrected_internal_test_summary.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "evaluation_config.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump({
            "test_csv": str(TEST_CSV),
            "image_size": IMAGE_SIZE,
            "resize": [256, 256],
            "center_crop": IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "device": str(DEVICE),
            "amp": USE_AMP,
            "classes": CLASS_NAMES,
            "note": (
                "Corrected internal test evaluation. "
                "No training or external data used."
            ),
        }, file, indent=4)

    print("\n" + "=" * 75)
    print("CORRECTED INTERNAL TEST SUMMARY")
    print("=" * 75)
    print(results_df.to_string(index=False))

    print("\nSaved results to:", OUTPUT_DIR)
    print("\nNo checkpoint was modified.")


if __name__ == "__main__":
    main()
