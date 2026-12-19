from pathlib import Path
import random
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image

from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)


# =========================================================
# FINAL RESNET-50 BASELINE CONFIGURATION
# DO NOT CHANGE DURING THIS EXPERIMENT
# =========================================================

DATASET_ROOT = Path(r"D:\dataverse_files")

HAM_PART_1 = DATASET_ROOT / "HAM10000_images_part_1"
HAM_PART_2 = DATASET_ROOT / "HAM10000_images_part_2"

SPLIT_DIR = Path(r"D:\SkinLesionResearch\splits")
MODEL_DIR = Path(r"D:\SkinLesionResearch\models")
REPORT_DIR = Path(r"D:\SkinLesionResearch\reports")

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "validation.csv"
TEST_CSV = SPLIT_DIR / "test.csv"

IMAGE_SIZE = 224

BATCH_SIZE = 8

GRADIENT_ACCUMULATION = 4

MAX_EPOCHS = 100

WARMUP_EPOCHS = 5

EARLY_STOPPING_PATIENCE = 10

BACKBONE_LR = 1e-5

HEAD_LR = 1e-4

WEIGHT_DECAY = 1e-4

RANDOM_SEED = 42

NUM_WORKERS = 0

PIN_MEMORY = True


# =========================================================
# CREATE DIRECTORIES
# =========================================================

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# REPRODUCIBILITY
# =========================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# =========================================================
# DEVICE
# =========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================================================
# CLASS DEFINITIONS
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

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

INDEX_TO_CLASS = {
    index: name
    for name, index in CLASS_TO_INDEX.items()
}


# =========================================================
# CUSTOM ROTATION
# EXACTLY 0, +90, OR -90 DEGREES
# =========================================================

class RandomPlusMinus90:

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image):

        if random.random() > self.p:
            return image

        angle = random.choice(
            [-90, 90]
        )

        return image.rotate(
            angle
        )


# =========================================================
# TRANSFORMS
# =========================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (256, 256)
    ),

    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.85, 1.0)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomVerticalFlip(
        p=0.5
    ),

    RandomPlusMinus90(
        p=0.5
    ),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.10,
        hue=0.03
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


eval_transform = transforms.Compose([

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
# IMAGE INDEX
# =========================================================

print("=" * 80)
print("RESNET-50 BASELINE")
print("=" * 80)

print("\nDevice:")
print(DEVICE)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0)
            .total_memory / 1024**3,
            2
        ),
        "GB"
    )


print("\n[1] INDEXING HAM10000 IMAGES")

image_paths = {}

for folder in [
    HAM_PART_1,
    HAM_PART_2
]:

    for path in folder.rglob("*.jpg"):

        image_paths[path.stem] = path


print(
    "Indexed images:",
    len(image_paths)
)


# =========================================================
# DATASET CLASS
# =========================================================

class HAM10000Dataset(Dataset):

    def __init__(
        self,
        csv_file,
        transform
    ):

        self.df = (
            pd.read_csv(csv_file)
            .reset_index(drop=True)
        )

        self.transform = transform

        required_columns = {
            "image_id",
            "lesion_id",
            "dx",
            "split",
        }

        missing_columns = (
            required_columns
            - set(self.df.columns)
        )

        if missing_columns:

            raise ValueError(
                f"Missing columns in {csv_file}: "
                f"{missing_columns}"
            )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_id = str(
            row["image_id"]
        )

        label_name = str(
            row["dx"]
        )

        if image_id not in image_paths:

            raise FileNotFoundError(
                f"Image not found: {image_id}"
            )

        image_path = image_paths[
            image_id
        ]

        image = Image.open(
            image_path
        ).convert("RGB")

        image = self.transform(
            image
        )

        label = CLASS_TO_INDEX[
            label_name
        ]

        return (
            image,
            torch.tensor(
                label,
                dtype=torch.long
            )
        )


# =========================================================
# LOAD DATASETS
# =========================================================

print("\n[2] LOADING DATASETS")

train_dataset = HAM10000Dataset(
    TRAIN_CSV,
    train_transform
)

val_dataset = HAM10000Dataset(
    VAL_CSV,
    eval_transform
)

test_dataset = HAM10000Dataset(
    TEST_CSV,
    eval_transform
)

print(
    "Train:",
    len(train_dataset)
)

print(
    "Validation:",
    len(val_dataset)
)

print(
    "Test:",
    len(test_dataset)
)


# =========================================================
# DATALOADERS
# =========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY and torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY and torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY and torch.cuda.is_available()
)


# =========================================================
# SAVE EXPERIMENT CONFIG
# =========================================================

config = {
    "experiment": "ResNet50_Baseline",
    "dataset": "HAM10000",
    "working_images": 10013,
    "train_images": 8009,
    "validation_images": 1002,
    "test_images": 1002,
    "classes": CLASS_NAMES,
    "image_size": IMAGE_SIZE,
    "batch_size": BATCH_SIZE,
    "gradient_accumulation": GRADIENT_ACCUMULATION,
    "effective_batch_size": (
        BATCH_SIZE * GRADIENT_ACCUMULATION
    ),
    "max_epochs": MAX_EPOCHS,
    "warmup_epochs": WARMUP_EPOCHS,
    "early_stopping_patience":
        EARLY_STOPPING_PATIENCE,
    "backbone_lr": BACKBONE_LR,
    "head_lr": HEAD_LR,
    "weight_decay": WEIGHT_DECAY,
    "loss": "CrossEntropyLoss",
    "optimizer": "AdamW",
    "scheduler": "CosineAnnealingLR",
    "pretrained": "ImageNet",
    "random_seed": RANDOM_SEED,
    "device": str(DEVICE),
}

config_file = (
    REPORT_DIR /
    "resnet50_baseline_config.json"
)

with open(
    config_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=4
    )


# =========================================================
# CREATE MODEL
# =========================================================

print("\n[3] CREATING PRETRAINED RESNET-50")

weights = ResNet50_Weights.DEFAULT

model = resnet50(
    weights=weights
)

in_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Dropout(
        p=0.3
    ),
    nn.Linear(
        in_features,
        len(CLASS_NAMES)
    )
)

model = model.to(
    DEVICE
)


# =========================================================
# LOSS
# =========================================================

criterion = nn.CrossEntropyLoss()


# =========================================================
# MIXED PRECISION
# =========================================================

USE_AMP = torch.cuda.is_available()

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)


# =========================================================
# METRIC FUNCTION
# =========================================================

def calculate_metrics(
    targets,
    predictions
):

    accuracy = accuracy_score(
        targets,
        predictions
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            targets,
            predictions
        )
    )

    macro_f1 = f1_score(
        targets,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_precision = (
        precision_score(
            targets,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    macro_recall = (
        recall_score(
            targets,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    per_class_f1 = f1_score(
        targets,
        predictions,
        labels=list(
            range(
                len(CLASS_NAMES)
            )
        ),
        average=None,
        zero_division=0
    )

    cm = confusion_matrix(
        targets,
        predictions,
        labels=list(
            range(
                len(CLASS_NAMES)
            )
        )
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy":
            balanced_accuracy,
        "macro_f1": macro_f1,
        "macro_precision":
            macro_precision,
        "macro_recall":
            macro_recall,
        "per_class_f1":
            per_class_f1,
        "confusion_matrix":
            cm,
    }


# =========================================================
# VALIDATION FUNCTION
# =========================================================

def evaluate(
    model,
    loader
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_targets = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in loader:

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

                loss = criterion(
                    outputs,
                    labels
                )

            batch_size = labels.size(0)

            total_loss += (
                loss.item()
                * batch_size
            )

            total_samples += batch_size

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_targets.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    average_loss = (
        total_loss /
        total_samples
    )

    metrics = calculate_metrics(
        all_targets,
        all_predictions
    )

    return (
        average_loss,
        metrics
    )


# =========================================================
# TRAINING VARIABLES
# =========================================================

best_macro_f1 = -1.0

best_epoch = 0

epochs_without_improvement = 0

history = []


# =========================================================
# PHASE 1 — FROZEN WARM-UP
# =========================================================

print("\n[4] PHASE 1: FROZEN WARM-UP")

for parameter in model.parameters():

    parameter.requires_grad = False


for parameter in model.fc.parameters():

    parameter.requires_grad = True


warmup_optimizer = torch.optim.AdamW(
    model.fc.parameters(),
    lr=HEAD_LR,
    weight_decay=WEIGHT_DECAY
)


# =========================================================
# PHASE 2 OPTIMIZER WILL BE CREATED LATER
# =========================================================

optimizer = warmup_optimizer

scheduler = None


# =========================================================
# TRAINING LOOP
# =========================================================

for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    # -----------------------------------------------------
    # UNFREEZE AFTER WARM-UP
    # -----------------------------------------------------

    if epoch == WARMUP_EPOCHS + 1:

        print(
            "\n"
            + "=" * 80
        )

        print(
            "PHASE 2: FULL FINE-TUNING"
        )

        print(
            "=" * 80
        )

        for parameter in model.parameters():

            parameter.requires_grad = True


        backbone_parameters = []

        head_parameters = []


        for name, parameter in (
            model.named_parameters()
        ):

            if name.startswith("fc."):

                head_parameters.append(
                    parameter
                )

            else:

                backbone_parameters.append(
                    parameter
                )


        optimizer = torch.optim.AdamW(
            [
                {
                    "params":
                        backbone_parameters,
                    "lr":
                        BACKBONE_LR
                },
                {
                    "params":
                        head_parameters,
                    "lr":
                        HEAD_LR
                }
            ],
            weight_decay=WEIGHT_DECAY
        )


        scheduler = (
            torch.optim.lr_scheduler
            .CosineAnnealingLR(
                optimizer,
                T_max=(
                    MAX_EPOCHS
                    - WARMUP_EPOCHS
                )
            )
        )


    # -----------------------------------------------------
    # TRAIN MODE
    # -----------------------------------------------------

    model.train()

    running_loss = 0.0
    sample_count = 0

    optimizer.zero_grad(
        set_to_none=True
    )


    # -----------------------------------------------------
    # TRAIN BATCHES
    # -----------------------------------------------------

    for step, (
        images,
        labels
    ) in enumerate(
        train_loader,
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

            loss = criterion(
                outputs,
                labels
            )


        scaled_loss = (
            loss /
            GRADIENT_ACCUMULATION
        )


        scaler.scale(
            scaled_loss
        ).backward()


        should_step = (
            step % GRADIENT_ACCUMULATION == 0
            or step == len(train_loader)
        )


        if should_step:

            scaler.step(
                optimizer
            )

            scaler.update()

            optimizer.zero_grad(
                set_to_none=True
            )


        batch_size = labels.size(0)

        running_loss += (
            loss.item()
            * batch_size
        )

        sample_count += batch_size


    train_loss = (
        running_loss /
        sample_count
    )


    # -----------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------

    val_loss, val_metrics = evaluate(
        model,
        val_loader
    )


    # -----------------------------------------------------
    # SCHEDULER
    # -----------------------------------------------------

    if scheduler is not None:

        scheduler.step()


    # -----------------------------------------------------
    # EXTRACT METRICS
    # -----------------------------------------------------

    val_accuracy = (
        val_metrics["accuracy"]
    )

    val_balanced_accuracy = (
        val_metrics[
            "balanced_accuracy"
        ]
    )

    val_macro_f1 = (
        val_metrics["macro_f1"]
    )


    # -----------------------------------------------------
    # CURRENT LEARNING RATES
    # -----------------------------------------------------

    if epoch <= WARMUP_EPOCHS:

        current_backbone_lr = 0.0

        current_head_lr = HEAD_LR

        phase = "warmup"

    else:

        current_backbone_lr = (
            optimizer.param_groups[0]["lr"]
        )

        current_head_lr = (
            optimizer.param_groups[1]["lr"]
        )

        phase = "fine_tuning"


    # -----------------------------------------------------
    # HISTORY
    # -----------------------------------------------------

    history_record = {

        "epoch": epoch,

        "phase": phase,

        "train_loss": train_loss,

        "val_loss": val_loss,

        "val_accuracy":
            val_accuracy,

        "val_balanced_accuracy":
            val_balanced_accuracy,

        "val_macro_f1":
            val_macro_f1,

        "backbone_lr":
            current_backbone_lr,

        "head_lr":
            current_head_lr,
    }

    history.append(
        history_record
    )


    # -----------------------------------------------------
    # PRINT
    # -----------------------------------------------------

    print(
        "\n"
        + "-" * 80
    )

    print(
        f"Epoch {epoch:03d}/{MAX_EPOCHS}"
    )

    print(
        f"Phase: {phase}"
    )

    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Val Loss: {val_loss:.4f}"
    )

    print(
        f"Val Accuracy: "
        f"{val_accuracy:.4f}"
    )

    print(
        "Val Balanced Accuracy: "
        f"{val_balanced_accuracy:.4f}"
    )

    print(
        f"Val Macro-F1: "
        f"{val_macro_f1:.4f}"
    )


    # -----------------------------------------------------
    # BEST CHECKPOINT
    # -----------------------------------------------------

    if val_macro_f1 > best_macro_f1:

        best_macro_f1 = val_macro_f1

        best_epoch = epoch

        epochs_without_improvement = 0


        checkpoint = {

            "epoch": epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "best_macro_f1":
                best_macro_f1,

            "class_names":
                CLASS_NAMES,

            "config":
                config,
        }


        checkpoint_file = (
            MODEL_DIR /
            "resnet50_baseline_best.pth"
        )


        torch.save(
            checkpoint,
            checkpoint_file
        )


        print(
            "✓ BEST CHECKPOINT SAVED"
        )


    else:

        epochs_without_improvement += 1


    # -----------------------------------------------------
    # EARLY STOPPING
    # -----------------------------------------------------

    if (
        epochs_without_improvement
        >= EARLY_STOPPING_PATIENCE
    ):

        print(
            "\nEarly stopping triggered."
        )

        print(
            "No Macro-F1 improvement for",
            EARLY_STOPPING_PATIENCE,
            "epochs."
        )

        break


# =========================================================
# SAVE HISTORY
# =========================================================

history_df = pd.DataFrame(
    history
)

history_file = (
    REPORT_DIR /
    "resnet50_baseline_history.csv"
)

history_df.to_csv(
    history_file,
    index=False
)


# =========================================================
# LOAD BEST MODEL
# =========================================================

best_checkpoint_file = (
    MODEL_DIR /
    "resnet50_baseline_best.pth"
)

best_checkpoint = torch.load(
    best_checkpoint_file,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    best_checkpoint[
        "model_state_dict"
    ]
)


# =========================================================
# FINAL VALIDATION
# =========================================================

print(
    "\n[5] FINAL BEST-MODEL VALIDATION"
)

best_val_loss, best_val_metrics = evaluate(
    model,
    val_loader
)

print(
    "Best Epoch:",
    best_checkpoint["epoch"]
)

print(
    "Validation Accuracy:",
    round(
        best_val_metrics["accuracy"],
        4
    )
)

print(
    "Validation Balanced Accuracy:",
    round(
        best_val_metrics[
            "balanced_accuracy"
        ],
        4
    )
)

print(
    "Validation Macro-F1:",
    round(
        best_val_metrics["macro_f1"],
        4
    )
)


# =========================================================
# PER-CLASS VALIDATION F1
# =========================================================

print(
    "\nPer-class Validation F1:"
)

for index, class_name in enumerate(
    CLASS_NAMES
):

    score = (
        best_val_metrics[
            "per_class_f1"
        ][index]
    )

    print(
        f"{class_name:>6}: {score:.4f}"
    )


# =========================================================
# CONFUSION MATRIX
# =========================================================

cm = best_val_metrics[
    "confusion_matrix"
]

cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

cm_file = (
    REPORT_DIR /
    "resnet50_validation_confusion_matrix.csv"
)

cm_df.to_csv(
    cm_file
)


# =========================================================
# FINAL SUMMARY
# =========================================================

print(
    "\n" + "=" * 80
)

print(
    "RESNET-50 BASELINE TRAINING COMPLETE"
)

print(
    "=" * 80
)

print(
    "Best Epoch:",
    best_checkpoint["epoch"]
)

print(
    "Best Validation Macro-F1:",
    round(
        best_checkpoint[
            "best_macro_f1"
        ],
        4
    )
)

print(
    "\nCheckpoint:"
)

print(
    best_checkpoint_file
)

print(
    "\nHistory:"
)

print(
    history_file
)

print(
    "\nValidation confusion matrix:"
)

print(
    cm_file
)

print(
    "\nConfiguration:"
)

print(
    config_file
)

print(
    "\nRAW DATASET WAS NOT MODIFIED."
)

print(
    "=" * 80
)