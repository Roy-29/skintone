
from pathlib import Path
import random
import json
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
    f1_score,
)

# ============================================================
# EXPERIMENT 1: CLASS-BALANCED SWIN-TINY
# ============================================================
# Architecture       : Swin-Tiny
# Initialization    : ImageNet pretrained
# Dataset            : HAM10000
# Loss               : Inverse-square-root class-weighted CE
# Augmentation       : Same as original baseline
# Selection          : Validation Macro-F1
# External BCN       : Never used for training or selection
# Checkpoint         : Separate from baseline
# ============================================================


# ============================================================
# 1. PATHS
# ============================================================

DATASET_ROOT = Path(r"D:\dataverse_files")

HAM_PART_1 = DATASET_ROOT / "HAM10000_images_part_1"
HAM_PART_2 = DATASET_ROOT / "HAM10000_images_part_2"

PROJECT_ROOT = Path(r"D:\SkinLesionResearch")

SPLIT_DIR = PROJECT_ROOT / "splits"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "validation.csv"

CHECKPOINT_PATH = (
    MODEL_DIR / "swin_t_ce_corrected_best.pth"
)

HISTORY_PATH = (
    REPORT_DIR / "swin_t_ce_corrected_history.csv"
)

CONFIG_PATH = (
    REPORT_DIR / "swin_t_ce_corrected_config.json"
)


# ============================================================
# 2. TRAINING CONFIGURATION
# ============================================================

IMAGE_SIZE = 224

BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 8

MAX_EPOCHS = 100
WARMUP_EPOCHS = 5
EARLY_STOPPING_PATIENCE = 10

BACKBONE_LR = 1e-5
HEAD_LR = 1e-4
WEIGHT_DECAY = 1e-4

# Inverse-square-root weighting
CLASS_WEIGHT_POWER = 0.0

RANDOM_SEED = 42
NUM_WORKERS = 0

MODEL_NAME = "swin_tiny_patch4_window7_224"


# ============================================================
# 3. CLASSES
# ============================================================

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


# ============================================================
# 4. DIRECTORIES
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 5. REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# 6. DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = torch.cuda.is_available()


# ============================================================
# 7. ROTATION AUGMENTATION
# ============================================================

class RandomPlusMinus90:

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image):

        if random.random() > self.p:
            return image

        return image.rotate(
            random.choice([-90, 90])
        )


# ============================================================
# 8. TRANSFORMS
# SAME AS ORIGINAL SWIN BASELINE
# ============================================================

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

    transforms.CenterCrop(IMAGE_SIZE),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 9. IMAGE INDEX
# ============================================================

def build_image_index():

    image_paths = {}

    for folder in [
        HAM_PART_1,
        HAM_PART_2
    ]:

        if not folder.exists():
            raise FileNotFoundError(
                f"Image folder not found: {folder}"
            )

        for path in folder.rglob("*.jpg"):

            image_id = path.stem

            if image_id in image_paths:
                raise ValueError(
                    f"Duplicate image ID: {image_id}"
                )

            image_paths[image_id] = path

    return image_paths


# ============================================================
# 10. DATASET
# ============================================================

class HAM10000Dataset(Dataset):

    def __init__(
        self,
        csv_file,
        transform,
        image_paths
    ):

        if not csv_file.exists():
            raise FileNotFoundError(csv_file)

        self.df = (
            pd.read_csv(csv_file)
            .reset_index(drop=True)
        )

        self.transform = transform
        self.image_paths = image_paths

        required = {"image_id", "dx"}

        missing = required - set(self.df.columns)

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        self.df["image_id"] = (
            self.df["image_id"].astype(str)
        )

        self.df["dx"] = (
            self.df["dx"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        unknown = (
            set(self.df["dx"].unique())
            - set(CLASS_NAMES)
        )

        if unknown:
            raise ValueError(
                f"Unknown labels: {unknown}"
            )

        missing_images = [
            image_id
            for image_id in self.df["image_id"]
            if image_id not in image_paths
        ]

        if missing_images:
            raise FileNotFoundError(
                f"Missing {len(missing_images)} images. "
                f"Examples: {missing_images[:5]}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_id = str(row["image_id"])
        label_name = str(row["dx"])

        image_path = self.image_paths[image_id]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        image = self.transform(image)

        label = CLASS_TO_INDEX[label_name]

        return (
            image,
            torch.tensor(label, dtype=torch.long)
        )


# ============================================================
# 11. CLASS WEIGHT CALCULATION
# TRAINING CSV ONLY
# ============================================================

def calculate_class_weights(train_df):

    labels = (
        train_df["dx"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    counts_series = labels.value_counts()

    counts = np.asarray(
        [
            counts_series.get(name, 0)
            for name in CLASS_NAMES
        ],
        dtype=np.float64
    )

    if (counts <= 0).any():

        raise ValueError(
            "One or more training classes have zero samples."
        )

    # w_c = 1 / sqrt(n_c)
    raw_weights = (
        counts ** (-CLASS_WEIGHT_POWER)
    )

    # Normalize so average sample weight = 1
    expected_weight = (
        np.sum(counts * raw_weights)
        / np.sum(counts)
    )

    weights = raw_weights / expected_weight

    weights_tensor = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )

    return (
        counts.astype(int),
        weights,
        weights_tensor
    )


# ============================================================
# 12. WEIGHTED LOSS DENOMINATOR
# ============================================================

def get_weight_denominator(
    labels,
    class_weights
):

    return float(
        class_weights[labels].sum().detach().item()
    )


# ============================================================
# 13. VALIDATION
# ============================================================

def evaluate(
    model,
    loader,
    criterion,
    class_weights
):

    model.eval()

    total_loss = 0.0
    total_weight = 0.0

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

                outputs = model(images)

                loss_sum = criterion(
                    outputs,
                    labels
                )

            total_loss += loss_sum.item()

            total_weight += get_weight_denominator(
                labels,
                class_weights
            )

            predictions = outputs.argmax(dim=1)

            all_targets.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    if total_weight <= 0:
        raise RuntimeError(
            "Validation loss denominator is zero."
        )

    val_loss = total_loss / total_weight

    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        all_targets,
        all_predictions
    )

    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        labels=np.arange(len(CLASS_NAMES)),
        average="macro",
        zero_division=0
    )

    return (
        val_loss,
        accuracy,
        balanced_accuracy,
        macro_f1
    )


# ============================================================
# 14. TRAIN ONE EPOCH
# CORRECT GRADIENT ACCUMULATION
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    class_weights,
    epoch
):

    model.train()

    running_loss = 0.0
    running_weight = 0.0

    accumulated_weight = 0.0

    optimizer.zero_grad(
        set_to_none=True
    )

    total_batches = len(loader)

    for step, (images, labels) in enumerate(
        loader,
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

            outputs = model(images)

            loss_sum = criterion(
                outputs,
                labels
            )

        # Do not divide by a fixed accumulation count here.
        # Normalize gradients using the exact accumulated
        # target-class weight denominator at the update step.

        scaler.scale(
            loss_sum
        ).backward()

        current_weight = get_weight_denominator(
            labels,
            class_weights
        )

        accumulated_weight += current_weight

        running_loss += loss_sum.detach().item()
        running_weight += current_weight

        is_update_step = (
            step % GRADIENT_ACCUMULATION == 0
            or step == total_batches
        )

        if is_update_step:

            if accumulated_weight <= 0:
                raise RuntimeError(
                    "Gradient accumulation denominator is zero."
                )

            # First unscale AMP gradients.
            scaler.unscale_(optimizer)

            # Exact weighted-mean gradient normalization.
            for parameter in model.parameters():

                if parameter.grad is not None:

                    parameter.grad.div_(
                        accumulated_weight
                    )

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(
                set_to_none=True
            )

            accumulated_weight = 0.0

        if step % 250 == 0 or step == total_batches:

            print(
                f"  Epoch {epoch:03d}: "
                f"{step}/{total_batches} batches"
            )

    if running_weight <= 0:
        raise RuntimeError(
            "Training loss denominator is zero."
        )

    return running_loss / running_weight


# ============================================================
# 15. MAIN
# ============================================================

def main():

    print("=" * 80)
    print("SWIN-TINY CORRECTED STANDARD CE CONTROL EXPERIMENT")
    print("=" * 80)

    print("Device:", DEVICE)
    print("AMP:", USE_AMP)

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

    # --------------------------------------------------------
    # LOAD SPLITS
    # --------------------------------------------------------

    print("\n[1] LOADING HAM10000 SPLITS")

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)

    print("Train:", len(train_df))
    print("Validation:", len(val_df))

    # --------------------------------------------------------
    # CHECK LESION OVERLAP
    # --------------------------------------------------------

    if (
        "lesion_id" in train_df.columns
        and "lesion_id" in val_df.columns
    ):

        train_lesions = set(
            train_df["lesion_id"].astype(str)
        )

        val_lesions = set(
            val_df["lesion_id"].astype(str)
        )

        overlap = train_lesions.intersection(
            val_lesions
        )

        if overlap:
            raise RuntimeError(
                f"Train/validation lesion overlap: {len(overlap)}"
            )

        print("Train/validation lesion overlap: 0")

    # --------------------------------------------------------
    # CALCULATE CLASS WEIGHTS
    # --------------------------------------------------------

    print("\n[2] CALCULATING CLASS WEIGHTS")

    (
        class_counts,
        class_weights_np,
        class_weights
    ) = calculate_class_weights(train_df)

    for i, class_name in enumerate(CLASS_NAMES):

        print(
            f"{class_name:6s} "
            f"Count={class_counts[i]:5d} "
            f"Weight={class_weights_np[i]:.5f}"
        )

    # --------------------------------------------------------
    # INDEX IMAGES
    # --------------------------------------------------------

    print("\n[3] INDEXING IMAGES")

    image_paths = build_image_index()

    print("Indexed images:", len(image_paths))

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    print("\n[4] CREATING DATASETS")

    train_dataset = HAM10000Dataset(
        TRAIN_CSV,
        train_transform,
        image_paths
    )

    val_dataset = HAM10000Dataset(
        VAL_CSV,
        val_transform,
        image_paths
    )

    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print("\n[5] CREATING PRETRAINED SWIN-TINY")

    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        num_classes=len(CLASS_NAMES)
    )

    model = model.to(DEVICE)

    # --------------------------------------------------------
    # WEIGHTED CROSS ENTROPY
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        reduction="sum"
    )

    # --------------------------------------------------------
    # AMP
    # --------------------------------------------------------

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    # --------------------------------------------------------
    # SAVE CONFIG
    # --------------------------------------------------------

    config = {

        "experiment": "Swin-Tiny corrected standard CE control",

        "architecture": MODEL_NAME,

        "training_csv": str(TRAIN_CSV),

        "validation_csv": str(VAL_CSV),

        "image_size": IMAGE_SIZE,

        "batch_size": BATCH_SIZE,

        "gradient_accumulation": GRADIENT_ACCUMULATION,

        "nominal_effective_batch_size": (
            BATCH_SIZE * GRADIENT_ACCUMULATION
        ),

        "class_weight_method": (
            "Uniform weights: standard unweighted cross-entropy"
        ),

        "class_weight_power": CLASS_WEIGHT_POWER,

        "class_counts_train_only": {
            CLASS_NAMES[i]: int(class_counts[i])
            for i in range(len(CLASS_NAMES))
        },

        "class_weights": {
            CLASS_NAMES[i]: float(class_weights_np[i])
            for i in range(len(CLASS_NAMES))
        },

        "backbone_lr": BACKBONE_LR,

        "head_lr": HEAD_LR,

        "weight_decay": WEIGHT_DECAY,

        "warmup_epochs": WARMUP_EPOCHS,

        "max_epochs": MAX_EPOCHS,

        "early_stopping_patience": EARLY_STOPPING_PATIENCE,

        "random_seed": RANDOM_SEED,

        "amp": USE_AMP,

        "device": str(DEVICE),

        "checkpoint": str(CHECKPOINT_PATH),

        "external_bcn_used_for_training_or_selection": False,

        "gradient_accumulation_fix": (
            "Divide accumulated gradients by the exact sum of "
            "target-class weights in the current accumulation group."
        )
    }

    CONFIG_PATH.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # FROZEN WARM-UP
    # --------------------------------------------------------

    print("\n[6] FROZEN HEAD WARM-UP")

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

    # --------------------------------------------------------
    # TRAINING STATE
    # --------------------------------------------------------

    best_macro_f1 = -1.0

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    print("\n[7] STARTING TRAINING")

    print("Maximum epochs:", MAX_EPOCHS)
    print("Warm-up epochs:", WARMUP_EPOCHS)
    print("Checkpoint:", CHECKPOINT_PATH)

    print(
        "\nOriginal baseline checkpoint will NOT be overwritten."
    )

    # ========================================================
    # EPOCH LOOP
    # ========================================================

    for epoch in range(1, MAX_EPOCHS + 1):

        # ----------------------------------------------------
        # UNFREEZE BACKBONE
        # ----------------------------------------------------

        if epoch == WARMUP_EPOCHS + 1:

            print("\n" + "=" * 80)
            print("PHASE 2: FULL FINE-TUNING")
            print("=" * 80)

            for parameter in model.parameters():

                parameter.requires_grad = True

            backbone_parameters = []
            head_parameters = []

            for name, parameter in model.named_parameters():

                if name.startswith("head."):

                    head_parameters.append(parameter)

                else:

                    backbone_parameters.append(parameter)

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

            scheduler = (
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=MAX_EPOCHS - WARMUP_EPOCHS
                )
            )

        print("\n" + "-" * 80)

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS}"
        )

        phase = (
            "warmup"
            if epoch <= WARMUP_EPOCHS
            else "fine_tuning"
        )

        print("Phase:", phase)

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            class_weights,
            epoch
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        (
            val_loss,
            val_accuracy,
            val_balanced_accuracy,
            val_macro_f1
        ) = evaluate(
            model,
            val_loader,
            criterion,
            class_weights
        )

        # ----------------------------------------------------
        # SCHEDULER
        # ----------------------------------------------------

        if scheduler is not None:

            scheduler.step()

        # ----------------------------------------------------
        # HISTORY
        # ----------------------------------------------------

        history.append({

            "epoch": epoch,

            "phase": phase,

            "train_weighted_loss": train_loss,

            "val_weighted_loss": val_loss,

            "val_accuracy": val_accuracy,

            "val_balanced_accuracy": val_balanced_accuracy,

            "val_macro_f1": val_macro_f1
        })

        # ----------------------------------------------------
        # PRINT
        # ----------------------------------------------------

        print(
            f"Train weighted loss: {train_loss:.5f}"
        )

        print(
            f"Validation weighted loss: {val_loss:.5f}"
        )

        print(
            f"Validation accuracy: {val_accuracy:.5f}"
        )

        print(
            f"Validation balanced accuracy: "
            f"{val_balanced_accuracy:.5f}"
        )

        print(
            f"Validation Macro-F1: {val_macro_f1:.5f}"
        )

        # ----------------------------------------------------
        # SAVE BEST CHECKPOINT
        # ----------------------------------------------------

        if val_macro_f1 > best_macro_f1:

            best_macro_f1 = val_macro_f1

            best_epoch = epoch

            epochs_without_improvement = 0

            checkpoint = {

                "epoch": epoch,

                "model_state_dict": model.state_dict(),

                "optimizer_state_dict": optimizer.state_dict(),

                "best_macro_f1": best_macro_f1,

                "best_val_accuracy": val_accuracy,

                "best_val_balanced_accuracy": (
                    val_balanced_accuracy
                ),

                "class_names": CLASS_NAMES,

                "class_counts_train_only": {
                    CLASS_NAMES[i]: int(class_counts[i])
                    for i in range(len(CLASS_NAMES))
                },

                "class_weights": {
                    CLASS_NAMES[i]: float(class_weights_np[i])
                    for i in range(len(CLASS_NAMES))
                },

                "class_weight_power": CLASS_WEIGHT_POWER,

                "experiment": "swin_tiny_corrected_ce_control"
            }

            torch.save(
                checkpoint,
                CHECKPOINT_PATH
            )

            print(
                "BEST CORRECTED-CE CONTROL CHECKPOINT SAVED"
            )

        else:

            epochs_without_improvement += 1

        # ----------------------------------------------------
        # SAVE HISTORY
        # ----------------------------------------------------

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print("\nEarly stopping triggered.")

            print("Best epoch:", best_epoch)

            print("Best validation Macro-F1:", best_macro_f1)

            break

    # ========================================================
    # FINAL
    # ========================================================

    print("\n" + "=" * 80)

    print("SWIN-TINY CORRECTED-CE CONTROL TRAINING COMPLETE")

    print("=" * 80)

    print("Best epoch:", best_epoch)

    print("Best validation Macro-F1:", best_macro_f1)

    print("\nCheckpoint:")
    print(CHECKPOINT_PATH)

    print("\nHistory:")
    print(HISTORY_PATH)

    print("\nConfig:")
    print(CONFIG_PATH)

    print("\nOriginal baseline checkpoint was not modified.")

    print("=" * 80)


if __name__ == "__main__":
    main()
