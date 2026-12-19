
from pathlib import Path
import os
import json
import time
import random
import shutil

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
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

DATASET_ROOT = Path(r"D:\dataverse_files")

HAM_PART_1 = DATASET_ROOT / "HAM10000_images_part_1"
HAM_PART_2 = DATASET_ROOT / "HAM10000_images_part_2"

SPLIT_DIR = ROOT / "splits"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "validation.csv"

# Original interrupted checkpoint: READ ONLY
SOURCE_CHECKPOINT = (
    MODEL_DIR / "swin_t_ce_corrected_best.pth"
)

SOURCE_HISTORY = (
    REPORT_DIR / "swin_t_ce_corrected_history.csv"
)

# Separate recovery output files
BACKUP_CHECKPOINT = (
    MODEL_DIR / "swin_t_ce_corrected_epoch16_backup.pth"
)

BEST_CHECKPOINT = (
    MODEL_DIR / "swin_t_ce_corrected_resume_best.pth"
)

LATEST_CHECKPOINT = (
    MODEL_DIR / "swin_t_ce_corrected_resume_latest.pth"
)

HISTORY_FILE = (
    REPORT_DIR / "swin_t_ce_corrected_resume_history.csv"
)

CONFIG_FILE = (
    REPORT_DIR / "swin_t_ce_corrected_resume_config.json"
)

MAX_EPOCHS = 100
WARMUP_EPOCHS = 5
START_SOURCE_EPOCH = 16

EARLY_STOPPING_PATIENCE = 10

IMAGE_SIZE = 224
BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 8

BACKBONE_LR = 1e-5
HEAD_LR = 1e-4
WEIGHT_DECAY = 1e-4

RANDOM_SEED = 43
NUM_WORKERS = 0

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

NUM_CLASSES = len(CLASS_NAMES)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = torch.cuda.is_available()
PIN_MEMORY = torch.cuda.is_available()

# Automatically continue from latest completed recovery epoch.
AUTO_RESUME_LATEST = True


# ============================================================
# 2. SEED AND DIRECTORIES
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(RANDOM_SEED)


# ============================================================
# 3. TRANSFORMS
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


train_transform = transforms.Compose([

    transforms.Resize((256, 256)),

    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.85, 1.0)
    ),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomVerticalFlip(p=0.5),

    RandomPlusMinus90(p=0.5),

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
# 4. HELPER FUNCTIONS
# ============================================================

def require_path(path, description):

    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )


def atomic_torch_save(payload, destination):

    temporary = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    torch.save(payload, temporary)

    os.replace(
        temporary,
        destination
    )


def atomic_csv_save(dataframe, destination):

    temporary = destination.with_suffix(".tmp")

    dataframe.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig"
    )

    os.replace(
        temporary,
        destination
    )


def safe_torch_load(path):

    try:
        return torch.load(
            path,
            map_location=DEVICE,
            weights_only=False
        )

    except TypeError:
        return torch.load(
            path,
            map_location=DEVICE
        )


def save_json(data, path):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )


# ============================================================
# 5. IMAGE INDEX
# ============================================================

def build_image_index():

    image_paths = {}

    for folder in [
        HAM_PART_1,
        HAM_PART_2
    ]:

        require_path(
            folder,
            "HAM image folder"
        )

        for path in folder.rglob("*"):

            if (
                path.is_file()
                and path.suffix.lower() in {
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".bmp",
                    ".webp"
                }
            ):

                image_paths[path.stem] = path

    if not image_paths:
        raise RuntimeError(
            "No HAM images found."
        )

    return image_paths


# ============================================================
# 6. DATASET
# ============================================================

class HAM10000Dataset(Dataset):

    def __init__(
        self,
        dataframe,
        image_index,
        transform
    ):

        self.df = dataframe.reset_index(drop=True)

        self.image_index = image_index

        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_id = str(
            row["image_id"]
        ).strip()

        label_name = str(
            row["dx"]
        ).strip().lower()

        if label_name not in CLASS_TO_INDEX:

            raise ValueError(
                f"Unknown class: {label_name}"
            )

        image_path = self.image_index.get(
            image_id
        )

        if image_path is None:

            raise FileNotFoundError(
                f"Missing image: {image_id}"
            )

        try:

            with Image.open(image_path) as image_file:

                image = image_file.convert("RGB")

        except Exception as error:

            raise RuntimeError(
                f"Failed to load image: {image_path}"
            ) from error

        image = self.transform(image)

        label = CLASS_TO_INDEX[label_name]

        return (
            image,
            torch.tensor(label, dtype=torch.long)
        )


# ============================================================
# 7. METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_prob
):

    labels = list(range(NUM_CLASSES))

    metrics = {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred
        ),

        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_precision": precision_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        )
    }

    try:

        metrics["macro_auroc"] = roc_auc_score(
            y_true,
            y_prob,
            labels=labels,
            multi_class="ovr",
            average="macro"
        )

    except ValueError:

        metrics["macro_auroc"] = float("nan")

    return {
        key: float(value)
        for key, value in metrics.items()
    }


# ============================================================
# 8. VALIDATION
# ============================================================

def validate_one_epoch(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_targets = []
    all_predictions = []
    all_probabilities = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            # FP32 validation
            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            probabilities = torch.softmax(
                outputs.float(),
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            batch_size = labels.size(0)

            total_loss += loss.item()

            total_samples += batch_size

            all_targets.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    y_true = np.asarray(
        all_targets,
        dtype=np.int64
    )

    y_pred = np.asarray(
        all_predictions,
        dtype=np.int64
    )

    y_prob = np.concatenate(
        all_probabilities,
        axis=0
    )

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_prob
    )

    average_loss = (
        total_loss / max(total_samples, 1)
    )

    return average_loss, metrics


# ============================================================
# 9. TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    criterion,
    epoch
):

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    total_loss = 0.0
    total_samples = 0

    group_samples = 0
    group_batches = 0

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

        batch_size = labels.size(0)

        with torch.autocast(
            device_type=DEVICE.type,
            enabled=USE_AMP
        ):

            outputs = model(images)

            # Sum reduction instead of batch mean.
            loss_sum = criterion(
                outputs,
                labels
            )

        scaler.scale(
            loss_sum
        ).backward()

        total_loss += loss_sum.detach().item()

        total_samples += batch_size

        group_samples += batch_size

        group_batches += 1

        accumulation_boundary = (
            group_batches == GRADIENT_ACCUMULATION
        )

        final_batch = (
            step == total_batches
        )

        if accumulation_boundary or final_batch:

            # First unscale AMP gradients.
            scaler.unscale_(optimizer)

            # Divide by actual number of samples in this
            # accumulation group. This correctly handles
            # the incomplete final accumulation group.
            for parameter in model.parameters():

                if parameter.grad is not None:

                    parameter.grad.div_(
                        float(group_samples)
                    )

            scaler.step(optimizer)

            scaler.update()

            optimizer.zero_grad(
                set_to_none=True
            )

            group_samples = 0
            group_batches = 0

        if (
            step % 250 == 0
            or step == total_batches
        ):

            print(
                f"  Epoch {epoch:03d}: "
                f"{step}/{total_batches} batches",
                flush=True
            )

    return (
        total_loss / max(total_samples, 1)
    )


# ============================================================
# 10. RNG SAVE / RESTORE
# ============================================================

def capture_rng_state(train_generator):

    state = {

        "python": random.getstate(),

        "numpy": np.random.get_state(),

        "torch": torch.get_rng_state(),

        "loader_generator": train_generator.get_state()

    }

    if torch.cuda.is_available():

        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(
    state,
    train_generator
):

    if not state:
        return

    if "python" in state:
        random.setstate(state["python"])

    if "numpy" in state:
        np.random.set_state(state["numpy"])

    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())

    if (
        "cuda" in state
        and torch.cuda.is_available()
    ):

        torch.cuda.set_rng_state_all(
            state["cuda"]
        )

    if "loader_generator" in state:

        train_generator.set_state(
            state["loader_generator"].cpu()
        )


# ============================================================
# 11. CHECKPOINT FUNCTIONS
# ============================================================

def make_checkpoint(
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    best_macro_f1,
    best_epoch,
    no_improvement,
    train_generator,
    checkpoint_type
):

    return {

        "epoch": int(epoch),

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "best_macro_f1": float(best_macro_f1),

        "best_epoch": int(best_epoch),

        "epochs_without_improvement": int(
            no_improvement
        ),

        "class_names": CLASS_NAMES,

        "checkpoint_type": checkpoint_type,

        "rng_state": capture_rng_state(
            train_generator
        )

    }


# ============================================================
# 12. MODEL AND OPTIMIZER
# ============================================================

def create_model_and_optimizer():

    print(
        "\n[MODEL] Creating Swin-Tiny..."
    )

    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=NUM_CLASSES
    )

    # Source checkpoint is from full fine-tuning phase.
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

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    return (
        model.to(DEVICE),
        optimizer,
        scaler
    )


# ============================================================
# 13. RESTORE TRAINING STATE
# ============================================================

def restore_training_state(
    model,
    optimizer,
    scaler
):

    using_latest = (
        AUTO_RESUME_LATEST
        and LATEST_CHECKPOINT.exists()
    )

    if using_latest:

        checkpoint_path = LATEST_CHECKPOINT

        print(
            "\n[RESUME] Latest recovery checkpoint found."
        )

    else:

        checkpoint_path = SOURCE_CHECKPOINT

        require_path(
            SOURCE_CHECKPOINT,
            "Original epoch-16 checkpoint"
        )

        print(
            "\n[RESUME] Loading original epoch-16 checkpoint."
        )

    checkpoint = safe_torch_load(
        checkpoint_path
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "model_state_dict missing from checkpoint."
        )

    if "optimizer_state_dict" not in checkpoint:
        raise KeyError(
            "optimizer_state_dict missing. Cannot restore optimizer."
        )

    checkpoint_classes = checkpoint.get("class_names")

    if checkpoint_classes is not None:

        if list(checkpoint_classes) != CLASS_NAMES:

            raise ValueError(
                "Checkpoint class order does not match current class order."
            )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    if "scaler_state_dict" in checkpoint:

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    if using_latest:

        if "scheduler_state_dict" not in checkpoint:

            raise KeyError(
                "Latest recovery checkpoint has no scheduler state."
            )

        if "rng_state" not in checkpoint:

            raise KeyError(
                "Latest recovery checkpoint has no RNG state."
            )

    else:

        source_epoch = int(
            checkpoint.get("epoch", -1)
        )

        if source_epoch != START_SOURCE_EPOCH:

            raise ValueError(
                f"Expected source epoch 16, got {source_epoch}."
            )

        # Preserve the original source file.
        if not BACKUP_CHECKPOINT.exists():

            shutil.copy2(
                SOURCE_CHECKPOINT,
                BACKUP_CHECKPOINT
            )

            print(
                "Original checkpoint backup created:",
                BACKUP_CHECKPOINT
            )

        # Initialize recovery best checkpoint from source.
        if not BEST_CHECKPOINT.exists():

            shutil.copy2(
                SOURCE_CHECKPOINT,
                BEST_CHECKPOINT
            )

    print(
        "Loaded checkpoint:",
        checkpoint_path
    )

    print(
        "Checkpoint epoch:",
        checkpoint["epoch"]
    )

    print(
        "Optimizer learning rates:",
        [
            group["lr"]
            for group in optimizer.param_groups
        ]
    )

    return checkpoint, using_latest


# ============================================================
# 14. HISTORY INITIALIZATION
# ============================================================

def initialize_history(using_latest):

    if using_latest:

        require_path(
            HISTORY_FILE,
            "Recovery history"
        )

        return pd.read_csv(
            HISTORY_FILE
        ).to_dict(orient="records")

    if SOURCE_HISTORY.exists():

        original = pd.read_csv(
            SOURCE_HISTORY
        )

        if "epoch" in original.columns:

            original = original[
                pd.to_numeric(
                    original["epoch"],
                    errors="coerce"
                ) <= START_SOURCE_EPOCH
            ].copy()

        original["run_segment"] = (
            "original_interrupted_run"
        )

        return original.to_dict(
            orient="records"
        )

    return []


# ============================================================
# 15. MAIN
# ============================================================

def main():

    print("=" * 80)

    print(
        "SWIN-TINY CORRECTED STANDARD CE RECOVERY"
    )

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
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3),
                2
            ),
            "GB"
        )

    print("\nOriginal checkpoint:")
    print(SOURCE_CHECKPOINT)

    print("\nRecovery output:")
    print(BEST_CHECKPOINT)

    # --------------------------------------------------------
    # LOAD SPLITS
    # --------------------------------------------------------

    print(
        "\n[1] LOADING HAM10000 SPLITS"
    )

    require_path(TRAIN_CSV, "Train CSV")
    require_path(VAL_CSV, "Validation CSV")

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)

    required_columns = {
        "image_id",
        "dx",
        "lesion_id"
    }

    for name, dataframe in [
        ("Train", train_df),
        ("Validation", val_df)
    ]:

        missing = required_columns - set(dataframe.columns)

        if missing:

            raise ValueError(
                f"{name} CSV missing columns: {missing}"
            )

    train_df["dx"] = (
        train_df["dx"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    val_df["dx"] = (
        val_df["dx"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if (
        set(train_df["dx"].unique())
        | set(val_df["dx"].unique())
    ) - set(CLASS_NAMES):

        raise ValueError(
            "Unexpected class found in HAM split."
        )

    overlap = (
        set(train_df["lesion_id"].astype(str))
        & set(val_df["lesion_id"].astype(str))
    )

    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Lesion overlap:", len(overlap))

    if overlap:

        raise RuntimeError(
            "Train/validation lesion overlap detected."
        )

    # --------------------------------------------------------
    # CLASS DISTRIBUTION
    # --------------------------------------------------------

    print(
        "\n[2] STANDARD CROSS-ENTROPY CONFIGURATION"
    )

    class_counts = (
        train_df["dx"]
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
    )

    for name in CLASS_NAMES:

        print(
            f"{name:<6} "
            f"Count={int(class_counts[name]):5d} "
            f"Weight=1.00000"
        )

    # --------------------------------------------------------
    # IMAGE INDEX
    # --------------------------------------------------------

    print(
        "\n[3] INDEXING HAM IMAGES"
    )

    image_index = build_image_index()

    print(
        "Indexed images:",
        len(image_index)
    )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    print(
        "\n[4] CREATING DATASETS"
    )

    train_dataset = HAM10000Dataset(
        train_df,
        image_index,
        train_transform
    )

    val_dataset = HAM10000Dataset(
        val_df,
        image_index,
        val_transform
    )

    train_generator = torch.Generator()

    train_generator.manual_seed(
        RANDOM_SEED
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        generator=train_generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    print(
        "\n[5] BUILDING MODEL"
    )

    model, optimizer, scaler = (
        create_model_and_optimizer()
    )

    checkpoint, using_latest = (
        restore_training_state(
            model,
            optimizer,
            scaler
        )
    )

    start_epoch = int(
        checkpoint["epoch"]
    ) + 1

    best_macro_f1 = float(
        checkpoint["best_macro_f1"]
    )

    best_epoch = int(
        checkpoint.get(
            "best_epoch",
            checkpoint["epoch"]
        )
    )

    no_improvement = int(
        checkpoint.get(
            "epochs_without_improvement",
            0
        )
    )

    # --------------------------------------------------------
    # SCHEDULER
    # --------------------------------------------------------

    # Original scheduler state was not stored in epoch-16 source.
    # Therefore restart a cosine schedule from the saved optimizer LRs.
    # The recovery schedule has 84 epoch slots: 17 through 100.

    for group in optimizer.param_groups:

        group.pop(
            "initial_lr",
            None
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=MAX_EPOCHS - (START_SOURCE_EPOCH + 1) + 1,
        eta_min=0.0
    )

    if using_latest:

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        restore_rng_state(
            checkpoint["rng_state"],
            train_generator
        )

    else:

        # Start a new deterministic recovery segment.
        seed_everything(RANDOM_SEED)

        train_generator.manual_seed(
            RANDOM_SEED
        )

    if start_epoch > MAX_EPOCHS:

        print(
            "Training already reached the maximum epoch."
        )

        return

    criterion = nn.CrossEntropyLoss(
        reduction="sum"
    )

    history = initialize_history(
        using_latest
    )

    # --------------------------------------------------------
    # SAVE CONFIG
    # --------------------------------------------------------

    config = {

        "experiment": "Corrected Standard CE Recovery Continuation",

        "architecture": "swin_tiny_patch4_window7_224",

        "source_checkpoint": str(SOURCE_CHECKPOINT),

        "source_checkpoint_epoch": START_SOURCE_EPOCH,

        "start_epoch": start_epoch,

        "max_epochs": MAX_EPOCHS,

        "batch_size": BATCH_SIZE,

        "gradient_accumulation": GRADIENT_ACCUMULATION,

        "effective_batch_size_nominal": (
            BATCH_SIZE * GRADIENT_ACCUMULATION
        ),

        "loss": "Unweighted CrossEntropyLoss",

        "accumulation": (
            "Sum reduction; accumulated gradients divided by "
            "actual number of samples in each accumulation group."
        ),

        "backbone_lr_loaded": optimizer.param_groups[0]["lr"],

        "head_lr_loaded": optimizer.param_groups[1]["lr"],

        "weight_decay": WEIGHT_DECAY,

        "amp": USE_AMP,

        "seed": RANDOM_SEED,

        "scheduler_note": (
            "Original scheduler state unavailable. Cosine annealing "
            "restarted from saved optimizer learning rates."
        ),

        "external_data_used_for_selection": False

    }

    save_json(
        config,
        CONFIG_FILE
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    print(
        "\n[6] STARTING RECOVERY TRAINING"
    )

    print("Start epoch:", start_epoch)
    print("Maximum epoch:", MAX_EPOCHS)
    print("Best Macro-F1:", best_macro_f1)
    print("Best epoch:", best_epoch)

    for epoch in range(
        start_epoch,
        MAX_EPOCHS + 1
    ):

        epoch_start = time.time()

        print("\n" + "-" * 80)

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS}"
        )

        print(
            "Current LRs:",
            [
                f"{group['lr']:.8g}"
                for group in optimizer.param_groups
            ]
        )

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            criterion,
            epoch
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_loss, metrics = validate_one_epoch(
            model,
            val_loader,
            criterion
        )

        # Scheduler advances after completed epoch.
        scheduler.step()

        improved = (
            metrics["macro_f1"] > best_macro_f1
        )

        if improved:

            best_macro_f1 = metrics["macro_f1"]

            best_epoch = epoch

            no_improvement = 0

        else:

            no_improvement += 1

        elapsed = time.time() - epoch_start

        # ----------------------------------------------------
        # HISTORY
        # ----------------------------------------------------

        history_row = {

            "epoch": epoch,

            "phase": "fine_tuning",

            "train_loss": train_loss,

            "val_loss": val_loss,

            "val_accuracy": metrics["accuracy"],

            "val_balanced_accuracy": (
                metrics["balanced_accuracy"]
            ),

            "val_macro_f1": metrics["macro_f1"],

            "val_macro_precision": (
                metrics["macro_precision"]
            ),

            "val_macro_recall": (
                metrics["macro_recall"]
            ),

            "val_macro_auroc": (
                metrics["macro_auroc"]
            ),

            "backbone_lr_next_epoch": (
                optimizer.param_groups[0]["lr"]
            ),

            "head_lr_next_epoch": (
                optimizer.param_groups[1]["lr"]
            ),

            "epoch_seconds": elapsed,

            "run_segment": "recovery_continuation"

        }

        history.append(
            history_row
        )

        # ----------------------------------------------------
        # PRINT RESULTS
        # ----------------------------------------------------

        print(
            f"\nTrain Loss:               {train_loss:.5f}"
        )

        print(
            f"Validation Loss:          {val_loss:.5f}"
        )

        print(
            f"Validation Accuracy:      {metrics['accuracy']:.5f}"
        )

        print(
            "Validation Balanced Acc: "
            f"{metrics['balanced_accuracy']:.5f}"
        )

        print(
            f"Validation Macro-F1:      {metrics['macro_f1']:.5f}"
        )

        print(
            f"Validation Macro-AUROC:   {metrics['macro_auroc']:.5f}"
        )

        print(
            f"Best Macro-F1:            {best_macro_f1:.5f}"
        )

        print(
            f"Best Epoch:               {best_epoch}"
        )

        print(
            "No improvement:",
            no_improvement,
            "/",
            EARLY_STOPPING_PATIENCE
        )

        print(
            f"Epoch time:               {elapsed / 60:.2f} minutes"
        )

        # ----------------------------------------------------
        # SAVE HISTORY
        # ----------------------------------------------------

        atomic_csv_save(
            pd.DataFrame(history),
            HISTORY_FILE
        )

        # ----------------------------------------------------
        # SAVE LATEST CHECKPOINT
        # ----------------------------------------------------

        latest_payload = make_checkpoint(
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_macro_f1,
            best_epoch,
            no_improvement,
            train_generator,
            "latest_completed_epoch"
        )

        atomic_torch_save(
            latest_payload,
            LATEST_CHECKPOINT
        )

        print(
            "Latest checkpoint saved."
        )

        # ----------------------------------------------------
        # SAVE BEST CHECKPOINT
        # ----------------------------------------------------

        if improved:

            best_payload = make_checkpoint(
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_macro_f1,
                best_epoch,
                0,
                train_generator,
                "best_validation_macro_f1"
            )

            atomic_torch_save(
                best_payload,
                BEST_CHECKPOINT
            )

            print(
                "BEST RECOVERY CHECKPOINT SAVED"
            )

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if (
            no_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print(
                "\nEarly stopping triggered."
            )

            break

    # ========================================================
    # 16. FINAL BEST VALIDATION
    # ========================================================

    print(
        "\n[7] LOADING BEST RECOVERY CHECKPOINT"
    )

    best_checkpoint = safe_torch_load(
        BEST_CHECKPOINT
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"],
        strict=True
    )

    final_val_loss, final_metrics = validate_one_epoch(
        model,
        val_loader,
        criterion
    )

    final_summary = {

        "best_epoch": best_checkpoint.get(
            "best_epoch",
            best_checkpoint["epoch"]
        ),

        "checkpoint_epoch": best_checkpoint["epoch"],

        "best_validation_macro_f1": (
            best_checkpoint["best_macro_f1"]
        ),

        "recomputed_validation_loss": final_val_loss,

        **final_metrics,

        "checkpoint": str(BEST_CHECKPOINT),

        "source_checkpoint": str(SOURCE_CHECKPOINT),

        "note": (
            "Recovery continuation from epoch 16. Original scheduler "
            "and RNG states were unavailable; this is not an exact "
            "bitwise resume. Selection used HAM validation only."
        )

    }

    save_json(
        final_summary,
        REPORT_DIR / "swin_t_ce_corrected_resume_summary.json"
    )

    # ========================================================
    # 17. FINAL OUTPUT
    # ========================================================

    print("\n" + "=" * 80)

    print(
        "CORRECTED STANDARD CE RECOVERY COMPLETE"
    )

    print("=" * 80)

    print(
        "Best epoch:",
        final_summary["best_epoch"]
    )

    print(
        "Best Validation Macro-F1:",
        f"{final_summary['best_validation_macro_f1']:.6f}"
    )

    print(
        "Recomputed Validation Macro-F1:",
        f"{final_metrics['macro_f1']:.6f}"
    )

    print(
        "\nBest checkpoint:",
        BEST_CHECKPOINT
    )

    print(
        "Latest checkpoint:",
        LATEST_CHECKPOINT
    )

    print(
        "History:",
        HISTORY_FILE
    )

    print(
        "Configuration:",
        CONFIG_FILE
    )

    print(
        "\nOriginal epoch-16 checkpoint was NOT overwritten."
    )

    print(
        "BCN external data was NOT used for training or selection."
    )

    print("=" * 80)


if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print(
            "\nTraining interrupted."
        )

        print(
            "The latest completed epoch is preserved."
        )

        print(
            "Run the same script again to continue."
        )

        raise
