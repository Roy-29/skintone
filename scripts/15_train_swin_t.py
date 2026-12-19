from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)


# =========================================================
# CONFIG
# =========================================================

DATASET_ROOT = Path(r"D:\dataverse_files")

HAM_PART_1 = DATASET_ROOT / "HAM10000_images_part_1"
HAM_PART_2 = DATASET_ROOT / "HAM10000_images_part_2"

SPLIT_DIR = Path(r"D:\SkinLesionResearch\splits")
MODEL_DIR = Path(r"D:\SkinLesionResearch\models")
REPORT_DIR = Path(r"D:\SkinLesionResearch\reports")

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "validation.csv"

IMAGE_SIZE = 224

# RTX 3050 4 GB
BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 8
EFFECTIVE_BATCH_SIZE = 32

MAX_EPOCHS = 100
WARMUP_EPOCHS = 5
EARLY_STOPPING_PATIENCE = 10

BACKBONE_LR = 1e-5
HEAD_LR = 1e-4
WEIGHT_DECAY = 1e-4

RANDOM_SEED = 42
NUM_WORKERS = 0


# =========================================================
# DIRECTORIES
# =========================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# SEED
# =========================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# =========================================================
# DEVICE
# =========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = torch.cuda.is_available()


# =========================================================
# CLASSES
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
    name: i
    for i, name in enumerate(CLASS_NAMES)
}


# =========================================================
# ROTATION
# =========================================================

class RandomPlusMinus90:

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image):

        if random.random() > self.p:
            return image

        return image.rotate(
            random.choice([-90, 90])
        )


# =========================================================
# TRANSFORMS
# =========================================================

train_transform = transforms.Compose([

    transforms.Resize((256, 256)),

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
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


val_transform = transforms.Compose([

    transforms.Resize((256, 256)),

    transforms.CenterCrop(
        IMAGE_SIZE
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =========================================================
# HEADER
# =========================================================

print("=" * 80)
print("SWIN TRANSFORMER-TINY BASELINE")
print("=" * 80)

print("\nDevice:", DEVICE)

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


# =========================================================
# IMAGE INDEX
# =========================================================

print("\n[1] INDEXING IMAGES")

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
# DATASET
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

        image_path = image_paths.get(
            image_id
        )

        if image_path is None:

            raise FileNotFoundError(
                f"Image not found: {image_id}"
            )

        with Image.open(
            image_path
        ) as img:

            image = img.convert("RGB")

        image = self.transform(image)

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
# DATA
# =========================================================

print("\n[2] LOADING DATASETS")

train_dataset = HAM10000Dataset(
    TRAIN_CSV,
    train_transform
)

val_dataset = HAM10000Dataset(
    VAL_CSV,
    val_transform
)

print(
    "Train:",
    len(train_dataset)
)

print(
    "Validation:",
    len(val_dataset)
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)


# =========================================================
# MODEL
# =========================================================

print(
    "\n[3] CREATING PRETRAINED SWIN-T"
)

model = timm.create_model(
    "swin_tiny_patch4_window7_224",
    pretrained=True,
    num_classes=len(CLASS_NAMES)
)

model = model.to(DEVICE)


# =========================================================
# LOSS
# =========================================================

criterion = nn.CrossEntropyLoss()


# =========================================================
# AMP
# =========================================================

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)


# =========================================================
# METRICS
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


    avg_loss = (
        total_loss /
        total_samples
    )

    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            all_targets,
            all_predictions
        )
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        avg_loss,
        accuracy,
        balanced_accuracy,
        macro_f1
    )


# =========================================================
# PHASE 1 — FROZEN WARM-UP
# =========================================================

print(
    "\n[4] FROZEN WARM-UP"
)

for parameter in model.parameters():

    parameter.requires_grad = False


for parameter in model.head.parameters():

    parameter.requires_grad = True


optimizer = torch.optim.AdamW(
    model.head.parameters(),
    lr=HEAD_LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = None


# =========================================================
# TRAINING
# =========================================================

best_macro_f1 = -1.0
best_epoch = 0
epochs_without_improvement = 0

history = []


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

            if name.startswith("head."):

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
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=(
                    MAX_EPOCHS -
                    WARMUP_EPOCHS
                )
            )
        )


    # -----------------------------------------------------
    # TRAIN
    # -----------------------------------------------------

    model.train()

    running_loss = 0.0
    sample_count = 0

    optimizer.zero_grad(
        set_to_none=True
    )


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


        if (
            step % GRADIENT_ACCUMULATION == 0
            or step == len(train_loader)
        ):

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

    (
        val_loss,
        val_accuracy,
        val_balanced_accuracy,
        val_macro_f1
    ) = evaluate(
        model,
        val_loader
    )


    # -----------------------------------------------------
    # SCHEDULER
    # -----------------------------------------------------

    if scheduler is not None:

        scheduler.step()


    # -----------------------------------------------------
    # PHASE
    # -----------------------------------------------------

    phase = (
        "warmup"
        if epoch <= WARMUP_EPOCHS
        else "fine_tuning"
    )


    # -----------------------------------------------------
    # HISTORY
    # -----------------------------------------------------

    history.append(
        {
            "epoch": epoch,
            "phase": phase,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_balanced_accuracy":
                val_balanced_accuracy,
            "val_macro_f1":
                val_macro_f1
        }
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
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    print(
        "Val Balanced Accuracy: "
        f"{val_balanced_accuracy:.4f}"
    )

    print(
        f"Val Macro-F1: {val_macro_f1:.4f}"
    )


    # -----------------------------------------------------
    # BEST CHECKPOINT
    # -----------------------------------------------------

    if val_macro_f1 > best_macro_f1:

        best_macro_f1 = val_macro_f1
        best_epoch = epoch
        epochs_without_improvement = 0


        checkpoint_file = (
            MODEL_DIR /
            "swin_t_baseline_best.pth"
        )


        torch.save(
            {
                "epoch": epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "best_macro_f1":
                    best_macro_f1,

                "class_names":
                    CLASS_NAMES
            },
            checkpoint_file
        )


        print(
            "✓ BEST CHECKPOINT SAVED"
        )


    else:

        epochs_without_improvement += 1


    # -----------------------------------------------------
    # SAVE HISTORY
    # -----------------------------------------------------

    history_file = (
        REPORT_DIR /
        "swin_t_baseline_history.csv"
    )

    pd.DataFrame(
        history
    ).to_csv(
        history_file,
        index=False
    )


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
            "Best epoch:",
            best_epoch
        )

        print(
            "Best Macro-F1:",
            best_macro_f1
        )

        break


# =========================================================
# FINAL
# =========================================================

print(
    "\n"
    + "=" * 80
)

print(
    "SWIN-T TRAINING COMPLETE"
)

print(
    "=" * 80
)

print(
    "Best epoch:",
    best_epoch
)

print(
    "Best Validation Macro-F1:",
    best_macro_f1
)

print(
    "\nCheckpoint:"
)

print(
    MODEL_DIR /
    "swin_t_baseline_best.pth"
)

print(
    "\nHistory:"
)

print(
    REPORT_DIR /
    "swin_t_baseline_history.csv"
)

print("=" * 80)