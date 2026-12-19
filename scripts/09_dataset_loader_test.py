from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# =========================================================
# CONFIGURATION
# =========================================================

DATASET_ROOT = Path(r"D:\dataverse_files")

HAM_PART_1 = DATASET_ROOT / "HAM10000_images_part_1"
HAM_PART_2 = DATASET_ROOT / "HAM10000_images_part_2"

SPLIT_DIR = Path(r"D:\SkinLesionResearch\splits")

TRAIN_CSV = SPLIT_DIR / "train.csv"
VAL_CSV = SPLIT_DIR / "validation.csv"
TEST_CSV = SPLIT_DIR / "test.csv"

IMAGE_SIZE = 224
BATCH_SIZE = 8

NUM_WORKERS = 0

RANDOM_SEED = 42


# =========================================================
# REPRODUCIBILITY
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

print("=" * 75)
print("PYTORCH DATASET LOADER TEST")
print("=" * 75)

print("\nDevice:", DEVICE)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "VRAM GB:",
        round(
            torch.cuda.get_device_properties(0)
            .total_memory / 1024**3,
            2
        )
    )


# =========================================================
# CLASS MAPPING
# =========================================================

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

INDEX_TO_CLASS = {
    index: name
    for name, index in CLASS_TO_INDEX.items()
}


print("\nClass mapping:")

for class_name, index in CLASS_TO_INDEX.items():

    print(
        f"  {index} -> {class_name}"
    )


# =========================================================
# BUILD IMAGE PATH INDEX
# =========================================================

print("\n[1] INDEXING IMAGE FILES")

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
# TRANSFORMS
# =========================================================

# Training augmentation:
#
# 1. Random resized crop
# 2. Horizontal flip
# 3. Vertical flip
# 4. Random 90-degree rotation
# 5. Mild color variation
# 6. ImageNet normalization
#
# Validation/Test:
# deterministic preprocessing only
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

    transforms.RandomRotation(
        degrees=90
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
# DATASET CLASS
# =========================================================

class HAM10000Dataset(Dataset):

    def __init__(
        self,
        csv_file,
        transform=None
    ):

        self.df = pd.read_csv(
            csv_file
        ).reset_index(drop=True)

        self.transform = transform

        # Validate required columns
        required_columns = {
            "image_id",
            "dx",
            "lesion_id",
            "split"
        }

        missing_columns = (
            required_columns
            - set(self.df.columns)
        )

        if missing_columns:

            raise ValueError(
                "Missing columns: "
                f"{missing_columns}"
            )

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

        # Resolve actual image file
        if image_id not in image_paths:

            raise FileNotFoundError(
                f"Image not found: {image_id}"
            )

        image_path = image_paths[
            image_id
        ]

        # Open and force RGB
        image = Image.open(
            image_path
        ).convert("RGB")

        # Apply transforms
        if self.transform is not None:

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
# CREATE DATASETS
# =========================================================

print("\n[2] LOADING SPLIT FILES")

train_dataset = HAM10000Dataset(
    TRAIN_CSV,
    transform=train_transform
)

val_dataset = HAM10000Dataset(
    VAL_CSV,
    transform=eval_transform
)

test_dataset = HAM10000Dataset(
    TEST_CSV,
    transform=eval_transform
)


print(
    "Train samples:",
    len(train_dataset)
)

print(
    "Validation samples:",
    len(val_dataset)
)

print(
    "Test samples:",
    len(test_dataset)
)


# =========================================================
# CREATE DATALOADERS
# =========================================================

print("\n[3] CREATING DATALOADERS")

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

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)


print(
    "Train batches:",
    len(train_loader)
)

print(
    "Validation batches:",
    len(val_loader)
)

print(
    "Test batches:",
    len(test_loader)
)


# =========================================================
# TEST ONE TRAINING BATCH
# =========================================================

print("\n[4] TESTING TRAINING BATCH")

images, labels = next(
    iter(train_loader)
)

print(
    "Image batch shape:",
    tuple(images.shape)
)

print(
    "Label batch shape:",
    tuple(labels.shape)
)

print(
    "Image dtype:",
    images.dtype
)

print(
    "Label dtype:",
    labels.dtype
)

print(
    "Pixel range after normalization:",
    (
        round(
            images.min().item(),
            4
        ),
        round(
            images.max().item(),
            4
        )
    )
)

print(
    "Labels:",
    labels.tolist()
)

print(
    "Class names:",
    [
        INDEX_TO_CLASS[
            int(label)
        ]
        for label in labels
    ]
)


# =========================================================
# SEND BATCH TO GPU
# =========================================================

print("\n[5] TESTING GPU TRANSFER")

images_gpu = images.to(
    DEVICE,
    non_blocking=True
)

labels_gpu = labels.to(
    DEVICE,
    non_blocking=True
)

print(
    "Images device:",
    images_gpu.device
)

print(
    "Labels device:",
    labels_gpu.device
)


# =========================================================
# SIMPLE GPU OPERATION
# =========================================================

print("\n[6] TESTING GPU COMPUTATION")

with torch.no_grad():

    dummy_result = (
        images_gpu.mean(
            dim=(1, 2, 3)
        )
    )

if torch.cuda.is_available():

    torch.cuda.synchronize()

print(
    "GPU batch computation: OK"
)

print(
    "Output shape:",
    tuple(
        dummy_result.shape
    )
)


# =========================================================
# MEMORY REPORT
# =========================================================

if torch.cuda.is_available():

    allocated_mb = (
        torch.cuda.memory_allocated()
        / 1024**2
    )

    reserved_mb = (
        torch.cuda.memory_reserved()
        / 1024**2
    )

    print(
        "\nGPU memory allocated:",
        round(
            allocated_mb,
            2
        ),
        "MB"
    )

    print(
        "GPU memory reserved:",
        round(
            reserved_mb,
            2
        ),
        "MB"
    )


# =========================================================
# FINAL
# =========================================================

print("\n" + "=" * 75)
print("DATASET LOADER TEST COMPLETE")
print("=" * 75)

print(
    "Dataset loading: OK"
)

print(
    "Transform pipeline: OK"
)

print(
    "DataLoader: OK"
)

print(
    "GPU transfer: OK"
)

print(
    "GPU computation: OK"
)

print("=" * 75)