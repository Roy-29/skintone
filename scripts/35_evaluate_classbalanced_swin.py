
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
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
    classification_report,
    confusion_matrix,
)

# ============================================================
# CLASS-BALANCED SWIN-TINY EVALUATION
#
# Internal dataset : HAM10000 test split
# External dataset : BCN20000 mapped 7-class subset
#
# Checkpoint:
#   swin_t_classbalanced_best.pth
#
# No training, tuning, or checkpoint modification.
# ============================================================


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

DATASET_ROOT = Path(r"D:\dataverse_files")

HAM_PART_1 = DATASET_ROOT / "HAM10000_images_part_1"
HAM_PART_2 = DATASET_ROOT / "HAM10000_images_part_2"

TEST_CSV = ROOT / "splits" / "test.csv"

BCN_CSV = ROOT / "splits" / "bcn_external_eval_7class.csv"

BCN_IMAGE_DIR = (
    ROOT / "data_external" / "BCN20000" / "bcn_20k_train"
)

CHECKPOINT_PATH = (
    ROOT / "models" / "swin_t_classbalanced_best.pth"
)

OUTPUT_ROOT = (
    ROOT / "reports" / "classbalanced_swin_evaluation"
)

HAM_OUTPUT = OUTPUT_ROOT / "internal_test"
BCN_OUTPUT = OUTPUT_ROOT / "external_bcn"

for folder in [HAM_OUTPUT, BCN_OUTPUT]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONFIG
# ============================================================

MODEL_NAME = "swin_tiny_patch4_window7_224"

IMAGE_SIZE = 224
BATCH_SIZE = 4
NUM_WORKERS = 0

# Keep AMP disabled to match corrected baseline evaluation.
USE_AMP = False

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASSES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

CLASS_TO_INDEX = {
    name: i
    for i, name in enumerate(CLASSES)
}


# ============================================================
# 3. TRANSFORM
# SAME AS CORRECTED BASELINE EVALUATION
# ============================================================

eval_transform = transforms.Compose([

    transforms.Resize((256, 256)),

    transforms.CenterCrop(IMAGE_SIZE),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# 4. HAM IMAGE INDEX
# ============================================================

def build_ham_image_index():

    print("\nIndexing HAM10000 images...")

    image_index = {}

    for folder in [HAM_PART_1, HAM_PART_2]:

        if not folder.exists():
            raise FileNotFoundError(folder)

        for path in folder.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in [
                ".jpg", ".jpeg", ".png"
            ]:
                continue

            if path.stem in image_index:
                raise ValueError(
                    f"Duplicate HAM image ID: {path.stem}"
                )

            image_index[path.stem] = path

    print("Indexed HAM images:", len(image_index))

    return image_index


# ============================================================
# 5. HAM TEST DATASET
# ============================================================

class HAMTestDataset(Dataset):

    def __init__(self, csv_file, image_index):

        self.df = pd.read_csv(csv_file).reset_index(drop=True)

        self.image_index = image_index

        self.transform = eval_transform

        required = {"image_id", "dx"}

        missing = required - set(self.df.columns)

        if missing:
            raise ValueError(
                f"HAM CSV missing columns: {missing}"
            )

        self.df["image_id"] = (
            self.df["image_id"].astype(str)
        )

        self.df["dx"] = (
            self.df["dx"].astype(str).str.strip().str.lower()
        )

        unknown = set(self.df["dx"].unique()) - set(CLASSES)

        if unknown:
            raise ValueError(
                f"Unknown HAM labels: {unknown}"
            )

        missing_images = [
            image_id for image_id in self.df["image_id"]
            if image_id not in image_index
        ]

        if missing_images:
            raise FileNotFoundError(
                f"Missing {len(missing_images)} HAM images."
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_id = row["image_id"]
        label_name = row["dx"]

        image_path = self.image_index[image_id]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        image = self.transform(image)

        return (
            image,
            CLASS_TO_INDEX[label_name],
            image_id,
        )


# ============================================================
# 6. BCN EXTERNAL DATASET
# ============================================================

class BCNExternalDataset(Dataset):

    def __init__(self, csv_file, image_dir):

        self.df = pd.read_csv(csv_file).reset_index(drop=True)

        self.image_dir = image_dir

        self.transform = eval_transform

        required = {
            "bcn_filename",
            "mapped_label",
        }

        missing = required - set(self.df.columns)

        if missing:
            raise ValueError(
                f"BCN CSV missing columns: {missing}"
            )

        self.df["mapped_label"] = (
            self.df["mapped_label"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        unknown = (
            set(self.df["mapped_label"].unique())
            - set(CLASSES)
        )

        if unknown:
            raise ValueError(
                f"Unknown BCN labels: {unknown}"
            )

        if self.df["bcn_filename"].duplicated().any():
            raise ValueError(
                "Duplicate BCN filenames."
            )

        missing_images = [
            str(name)
            for name in self.df["bcn_filename"]
            if not (image_dir / str(name)).exists()
        ]

        if missing_images:
            raise FileNotFoundError(
                f"Missing {len(missing_images)} BCN images. "
                f"Examples: {missing_images[:5]}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        filename = str(row["bcn_filename"])

        label_name = row["mapped_label"]

        image_path = self.image_dir / filename

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        image = self.transform(image)

        return (
            image,
            CLASS_TO_INDEX[label_name],
            filename,
        )


# ============================================================
# 7. LOAD CLASS-BALANCED MODEL
# ============================================================

def load_model():

    print("\nLoading class-balanced Swin-Tiny...")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "model_state_dict missing in checkpoint."
        )

    checkpoint_classes = checkpoint.get("class_names")

    if checkpoint_classes is not None:
        if list(checkpoint_classes) != CLASSES:
            raise ValueError(
                "Checkpoint class order does not match evaluation classes."
            )

    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=len(CLASSES),
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(DEVICE)

    model.eval()

    print("Checkpoint loaded successfully.")
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Validation Macro-F1:", checkpoint.get("best_macro_f1"))

    return model, checkpoint


# ============================================================
# 8. GENERIC INFERENCE
# ============================================================

def run_inference(model, dataset, dataset_name):

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )

    all_targets = []
    all_predictions = []
    all_probabilities = []
    all_filenames = []

    print(f"\nRunning {dataset_name} inference...")
    print("Images:", len(dataset))

    model.eval()

    with torch.no_grad():

        for batch_index, (
            images,
            labels,
            filenames,
        ) in enumerate(loader, start=1):

            images = images.to(
                DEVICE,
                non_blocking=True,
            )

            with torch.amp.autocast(
                device_type="cuda",
                enabled=USE_AMP,
            ):

                outputs = model(images)

            probabilities = torch.softmax(
                outputs.float(),
                dim=1,
            )

            predictions = probabilities.argmax(dim=1)

            all_targets.extend(
                labels.numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

            all_filenames.extend(list(filenames))

            processed = min(
                batch_index * BATCH_SIZE,
                len(dataset),
            )

            if (
                batch_index % 100 == 0
                or processed == len(dataset)
            ):

                print(
                    f"Processed {processed}/{len(dataset)}"
                )

    return (
        np.asarray(all_targets, dtype=int),
        np.asarray(all_predictions, dtype=int),
        np.asarray(all_probabilities, dtype=float),
        all_filenames,
    )


# ============================================================
# 9. METRICS AND REPORTS
# ============================================================

def save_evaluation(
    dataset_name,
    output_dir,
    targets,
    predictions,
    probabilities,
    filenames,
    filename_column,
):

    print("\n" + "=" * 76)
    print(f"{dataset_name} RESULTS")
    print("=" * 76)

    accuracy = accuracy_score(
        targets,
        predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        targets,
        predictions,
    )

    macro_f1 = f1_score(
        targets,
        predictions,
        labels=np.arange(len(CLASSES)),
        average="macro",
        zero_division=0,
    )

    macro_precision = precision_score(
        targets,
        predictions,
        labels=np.arange(len(CLASSES)),
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        targets,
        predictions,
        labels=np.arange(len(CLASSES)),
        average="macro",
        zero_division=0,
    )

    macro_auroc = roc_auc_score(
        targets,
        probabilities,
        labels=np.arange(len(CLASSES)),
        multi_class="ovr",
        average="macro",
    )

    metrics = {
        "model": "Swin-Tiny-ClassBalanced",
        "dataset": dataset_name,
        "n_images": len(targets),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_auroc": macro_auroc,
    }

    for name, value in metrics.items():
        print(f"{name}: {value}")

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        targets,
        predictions,
        labels=np.arange(len(CLASSES)),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        output_dir / "classification_report.csv"
    )

    print("\nPER-CLASS REPORT")

    print(report_df.to_string())

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        targets,
        predictions,
        labels=np.arange(len(CLASSES)),
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASSES,
        columns=CLASSES,
    )

    cm_df.to_csv(
        output_dir / "confusion_matrix.csv"
    )

    print("\nCONFUSION MATRIX")
    print(cm_df.to_string())

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    prediction_data = {
        filename_column: filenames,

        "true_label": [
            CLASSES[i] for i in targets
        ],

        "predicted_label": [
            CLASSES[i] for i in predictions
        ],

        "correct": (
            targets == predictions
        ),
    }

    for index, class_name in enumerate(CLASSES):

        prediction_data[
            f"prob_{class_name}"
        ] = probabilities[:, index]

    prediction_df = pd.DataFrame(
        prediction_data
    )

    prediction_df.to_csv(
        output_dir / "predictions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    pd.DataFrame([metrics]).to_csv(
        output_dir / "metrics.csv",
        index=False,
    )

    return metrics


# ============================================================
# 10. MAIN
# ============================================================

def main():

    print("=" * 80)
    print("CLASS-BALANCED SWIN-TINY EVALUATION")
    print("=" * 80)

    print("Device:", DEVICE)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

        print(
            "VRAM:",
            round(
                torch.cuda.get_device_properties(0)
                .total_memory / 1024**3,
                2,
            ),
            "GB",
        )

    print("\nPreprocessing:")
    print("Resize 256 -> CenterCrop 224")
    print("AMP:", USE_AMP)

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model, checkpoint = load_model()

    # --------------------------------------------------------
    # HAM INTERNAL TEST
    # --------------------------------------------------------

    print("\n[1] HAM10000 INTERNAL TEST")

    image_index = build_ham_image_index()

    ham_dataset = HAMTestDataset(
        TEST_CSV,
        image_index,
    )

    ham_targets, ham_predictions, ham_probabilities, ham_filenames = (
        run_inference(
            model,
            ham_dataset,
            "HAM10000 Internal Test",
        )
    )

    ham_metrics = save_evaluation(
        dataset_name="HAM10000 Internal Test",
        output_dir=HAM_OUTPUT,
        targets=ham_targets,
        predictions=ham_predictions,
        probabilities=ham_probabilities,
        filenames=ham_filenames,
        filename_column="image_id",
    )

    # --------------------------------------------------------
    # BCN EXTERNAL
    # --------------------------------------------------------

    print("\n[2] BCN20000 EXTERNAL EVALUATION")

    bcn_dataset = BCNExternalDataset(
        BCN_CSV,
        BCN_IMAGE_DIR,
    )

    (
        bcn_targets,
        bcn_predictions,
        bcn_probabilities,
        bcn_filenames,
    ) = run_inference(
        model,
        bcn_dataset,
        "BCN20000 External Subset",
    )

    bcn_metrics = save_evaluation(
        dataset_name="BCN20000 External Subset",
        output_dir=BCN_OUTPUT,
        targets=bcn_targets,
        predictions=bcn_predictions,
        probabilities=bcn_probabilities,
        filenames=bcn_filenames,
        filename_column="bcn_filename",
    )

    # --------------------------------------------------------
    # GENERALIZATION SUMMARY
    # --------------------------------------------------------

    summary = pd.DataFrame([
        ham_metrics,
        bcn_metrics,
    ])

    summary.to_csv(
        OUTPUT_ROOT / "classbalanced_swin_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # CONFIG
    # --------------------------------------------------------

    config = {
        "experiment": "Swin-Tiny Class-Balanced Evaluation",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_best_validation_macro_f1": (
            checkpoint.get("best_macro_f1")
        ),
        "preprocessing": (
            "Resize(256,256) -> CenterCrop(224) -> "
            "ToTensor -> ImageNet normalization"
        ),
        "batch_size": BATCH_SIZE,
        "amp": USE_AMP,
        "device": str(DEVICE),
        "classes": CLASSES,
        "ham_test_csv": str(TEST_CSV),
        "bcn_external_csv": str(BCN_CSV),
        "external_partition": (
            "bcn_20k_train mapped subset; not official BCN test"
        ),
        "training_or_tuning_performed": False,
        "checkpoint_modified": False,
    }

    (OUTPUT_ROOT / "evaluation_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("CLASS-BALANCED EVALUATION COMPLETED")
    print("=" * 80)

    print("\nHAM Macro-F1:", ham_metrics["macro_f1"])
    print("BCN Macro-F1:", bcn_metrics["macro_f1"])

    print("\nSaved output directory:")
    print(OUTPUT_ROOT)

    print("\nOriginal baseline checkpoint was not modified.")


if __name__ == "__main__":
    main()
