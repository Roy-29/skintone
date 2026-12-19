from pathlib import Path
import random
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
)


# =========================================================
# FIXED EXPERIMENT CONFIGURATION
# =========================================================

DATASET_ROOT = Path(r"D:\dataverse_files")

HAM_PART_1 = DATASET_ROOT / "HAM10000_images_part_1"
HAM_PART_2 = DATASET_ROOT / "HAM10000_images_part_2"

SPLIT_DIR = Path(r"D:\SkinLesionResearch\splits")
MODEL_DIR = Path(r"D:\SkinLesionResearch\models")
REPORT_DIR = Path(r"D:\SkinLesionResearch\reports")

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "validation.csv"

CHECKPOINT_FILE = (
    MODEL_DIR / "resnet50_baseline_best.pth"
)

HISTORY_FILE = (
    REPORT_DIR / "resnet50_baseline_history.csv"
)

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


# =========================================================
# DIRECTORIES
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
    name: index
    for index, name in enumerate(CLASS_NAMES)
}


# =========================================================
# AUGMENTATION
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

        return image.rotate(angle)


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


val_transform = transforms.Compose([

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
# INDEX ALL IMAGES
# =========================================================

print("=" * 80)
print("RESNET-50 RESUME FROM EPOCH 6")
print("=" * 80)

print(
    "\nDevice:",
    DEVICE
)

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


    def __getitem__(
        self,
        index
    ):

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
# LOAD DATA
# =========================================================

train_dataset = HAM10000Dataset(
    TRAIN_CSV,
    train_transform
)

val_dataset = HAM10000Dataset(
    VAL_CSV,
    val_transform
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


print(
    "\nTrain samples:",
    len(train_dataset)
)

print(
    "Validation samples:",
    len(val_dataset)
)


# =========================================================
# MODEL
# =========================================================

model = resnet50(
    weights=ResNet50_Weights.DEFAULT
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
# FULL FINE-TUNING
# =========================================================

for parameter in model.parameters():

    parameter.requires_grad = True


backbone_parameters = []
head_parameters = []


for name, parameter in model.named_parameters():

    if name.startswith("fc."):

        head_parameters.append(
            parameter
        )

    else:

        backbone_parameters.append(
            parameter
        )


# =========================================================
# LOSS
# =========================================================

criterion = nn.CrossEntropyLoss()


# =========================================================
# OPTIMIZER
# =========================================================

optimizer = torch.optim.AdamW(
    [
        {
            "params": backbone_parameters,
            "lr": BACKBONE_LR
        },
        {
            "params": head_parameters,
            "lr": HEAD_LR
        }
    ],
    weight_decay=WEIGHT_DECAY
)


# =========================================================
# LOAD EPOCH 6 CHECKPOINT
# =========================================================

print(
    "\nLoading checkpoint..."
)

if not CHECKPOINT_FILE.exists():

    raise FileNotFoundError(
        f"Checkpoint not found:\n{CHECKPOINT_FILE}"
    )


checkpoint = torch.load(
    CHECKPOINT_FILE,
    map_location=DEVICE,
    weights_only=False
)

saved_epoch = int(
    checkpoint["epoch"]
)

if saved_epoch != 6:

    raise RuntimeError(
        f"Expected epoch 6 checkpoint, "
        f"found epoch {saved_epoch}"
    )


model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)

optimizer.load_state_dict(
    checkpoint[
        "optimizer_state_dict"
    ]
)


best_macro_f1 = float(
    checkpoint[
        "best_macro_f1"
    ]
)

best_epoch = 6


print(
    "Checkpoint OK"
)

print(
    "Saved epoch:",
    saved_epoch
)

print(
    "Best Macro-F1:",
    best_macro_f1
)


# =========================================================
# SCHEDULER
# =========================================================

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=(
        MAX_EPOCHS -
        WARMUP_EPOCHS
    )
)

# Epoch 6 = first fine-tuning scheduler step.
scheduler.last_epoch = 1
scheduler._step_count = 2

scheduler._last_lr = [
    group["lr"]
    for group in optimizer.param_groups
]


# =========================================================
# AMP
# =========================================================

USE_AMP = torch.cuda.is_available()

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)


# =========================================================
# EVALUATION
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


    return (
        average_loss,
        accuracy_score(
            all_targets,
            all_predictions
        ),
        balanced_accuracy_score(
            all_targets,
            all_predictions
        ),
        f1_score(
            all_targets,
            all_predictions,
            average="macro",
            zero_division=0
        )
    )


# =========================================================
# HISTORY
# =========================================================

history = []


# Previous completed epochs
previous_results = [

    {
        "epoch": 1,
        "phase": "warmup",
        "train_loss": 1.2081,
        "val_loss": 1.0633,
        "val_accuracy": 0.6687,
        "val_balanced_accuracy": 0.1429,
        "val_macro_f1": 0.1146
    },

    {
        "epoch": 2,
        "phase": "warmup",
        "train_loss": 1.0292,
        "val_loss": 1.0573,
        "val_accuracy": 0.6876,
        "val_balanced_accuracy": 0.1772,
        "val_macro_f1": 0.1727
    },

    {
        "epoch": 3,
        "phase": "warmup",
        "train_loss": 0.9753,
        "val_loss": 0.9792,
        "val_accuracy": 0.6876,
        "val_balanced_accuracy": 0.1793,
        "val_macro_f1": 0.1746
    },

    {
        "epoch": 4,
        "phase": "warmup",
        "train_loss": 0.9398,
        "val_loss": 0.8765,
        "val_accuracy": 0.6966,
        "val_balanced_accuracy": 0.1823,
        "val_macro_f1": 0.1826
    },

    {
        "epoch": 5,
        "phase": "warmup",
        "train_loss": 0.9176,
        "val_loss": 0.8803,
        "val_accuracy": 0.6936,
        "val_balanced_accuracy": 0.1821,
        "val_macro_f1": 0.1820
    },

    {
        "epoch": 6,
        "phase": "fine_tuning",
        "train_loss": 0.8386,
        "val_loss": 0.7587,
        "val_accuracy": 0.7345,
        "val_balanced_accuracy": 0.2863,
        "val_macro_f1": 0.30963417963749057
    }
]


history.extend(
    previous_results
)


# =========================================================
# RESUME FROM EPOCH 7
# =========================================================

print(
    "\nStarting epoch: 7"
)

print(
    "Maximum epoch:",
    MAX_EPOCHS
)

print(
    "Current best Macro-F1:",
    best_macro_f1
)


epochs_without_improvement = 0


# =========================================================
# TRAINING
# =========================================================

for epoch in range(
    7,
    MAX_EPOCHS + 1
):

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
            or
            step == len(train_loader)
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


    (
        val_loss,
        val_accuracy,
        val_balanced_accuracy,
        val_macro_f1
    ) = evaluate(
        model,
        val_loader
    )


    scheduler.step()


    # -----------------------------------------------------
    # HISTORY
    # -----------------------------------------------------

    history.append(
        {
            "epoch": epoch,
            "phase": "fine_tuning",
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_balanced_accuracy": (
                val_balanced_accuracy
            ),
            "val_macro_f1": val_macro_f1,
            "backbone_lr": (
                optimizer.param_groups[0]["lr"]
            ),
            "head_lr": (
                optimizer.param_groups[1]["lr"]
            )
        }
    )


    # -----------------------------------------------------
    # OUTPUT
    # -----------------------------------------------------

    print(
        "\n" + "-" * 80
    )

    print(
        f"Epoch {epoch:03d}/{MAX_EPOCHS}"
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


        torch.save(
            {
                "epoch": epoch,
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "scheduler_state_dict":
                    scheduler.state_dict(),
                "scaler_state_dict":
                    scaler.state_dict(),
                "best_macro_f1":
                    best_macro_f1,
                "class_names":
                    CLASS_NAMES
            },
            CHECKPOINT_FILE
        )


        print(
            "✓ BEST CHECKPOINT SAVED"
        )


    else:

        epochs_without_improvement += 1


    # -----------------------------------------------------
    # SAVE HISTORY EVERY EPOCH
    # -----------------------------------------------------

    pd.DataFrame(
        history
    ).to_csv(
        HISTORY_FILE,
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
    "\n" + "=" * 80
)

print(
    "RESNET-50 RESUME COMPLETE"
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
    "Checkpoint:"
)

print(
    CHECKPOINT_FILE
)

print(
    "History:"
)

print(
    HISTORY_FILE
)

print(
    "=" * 80
)