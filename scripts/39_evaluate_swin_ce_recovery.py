
from pathlib import Path
import json
import time
import warnings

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
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

HAM_PART_1 = Path(r"D:\dataverse_files\HAM10000_images_part_1")
HAM_PART_2 = Path(r"D:\dataverse_files\HAM10000_images_part_2")

SPLIT_DIR = ROOT / "splits"

HAM_TEST_CSV = SPLIT_DIR / "test.csv"

BCN_IMAGE_DIR = (
    ROOT / "data_external" / "BCN20000" / "bcn_20k_train"
)

BCN_EVAL_CSV = (
    SPLIT_DIR / "bcn_external_eval_7class.csv"
)

# Corrected standard Cross-Entropy checkpoint
CHECKPOINT_PATH = (
    ROOT / "models" / "swin_t_ce_corrected_resume_best.pth"
)

# Separate output directory.
# Baseline and class-balanced reports will not be overwritten.
OUTPUT_ROOT = (
    ROOT / "reports" / "corrected_ce_swin_recovery_evaluation"
)

HAM_OUTPUT = OUTPUT_ROOT / "internal_ham_test"
BCN_OUTPUT = OUTPUT_ROOT / "external_bcn_subset"

IMAGE_SIZE = 224
BATCH_SIZE = 4
NUM_WORKERS = 0

PIN_MEMORY = torch.cuda.is_available()

# Keep AMP disabled during evaluation.
USE_AMP = False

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

NUM_CLASSES = len(CLASS_NAMES)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 2. EVALUATION TRANSFORM
# ============================================================

EVAL_TRANSFORM = transforms.Compose([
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


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def require_path(path, description):

    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )


def safe_text(value):

    if pd.isna(value):
        return ""

    return str(value).strip()


def load_checkpoint(path):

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

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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
# 4. BUILD HAM IMAGE INDEX
# ============================================================

def build_ham_image_index():

    image_index = {}

    folders = [
        HAM_PART_1,
        HAM_PART_2
    ]

    for folder in folders:

        require_path(
            folder,
            "HAM10000 image folder"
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

                image_index[path.stem] = path

    if not image_index:
        raise RuntimeError(
            "No HAM10000 images found."
        )

    return image_index


# ============================================================
# 5. GENERIC EVALUATION DATASET
# ============================================================

class EvaluationDataset(Dataset):

    def __init__(
        self,
        records,
        transform
    ):

        self.records = records
        self.transform = transform

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        image_path = Path(
            record["image_path"]
        )

        try:

            with Image.open(image_path) as image_file:

                image = image_file.convert("RGB")

        except Exception as error:

            raise RuntimeError(
                f"Could not read image:\n{image_path}\n"
                f"Error: {error}"
            ) from error

        image = self.transform(image)

        label = torch.tensor(
            record["label_index"],
            dtype=torch.long
        )

        return (
            image,
            label,
            record["image_identifier"],
            record["lesion_id"]
        )


# ============================================================
# 6. PREPARE HAM10000 INTERNAL TEST DATA
# ============================================================

def build_ham_test_records(image_index):

    require_path(
        HAM_TEST_CSV,
        "HAM10000 test CSV"
    )

    df = pd.read_csv(
        HAM_TEST_CSV
    )

    required_columns = {
        "image_id",
        "dx"
    }

    missing = required_columns - set(df.columns)

    if missing:

        raise ValueError(
            f"HAM CSV missing columns: {missing}"
        )

    records = []

    missing_images = []
    invalid_labels = []

    for _, row in df.iterrows():

        image_id = Path(
            safe_text(row["image_id"])
        ).stem

        label_name = safe_text(
            row["dx"]
        ).lower()

        lesion_id = ""

        if "lesion_id" in df.columns:

            lesion_id = safe_text(
                row["lesion_id"]
            )

        if label_name not in CLASS_TO_INDEX:

            invalid_labels.append(label_name)
            continue

        image_path = image_index.get(
            image_id
        )

        if image_path is None:

            missing_images.append(
                image_id
            )

            continue

        records.append({

            "image_path": str(image_path),

            "label_index": CLASS_TO_INDEX[
                label_name
            ],

            "image_identifier": image_id,

            "lesion_id": lesion_id

        })

    if invalid_labels:

        raise ValueError(
            f"Unexpected HAM labels: "
            f"{sorted(set(invalid_labels))}"
        )

    if missing_images:

        raise FileNotFoundError(
            f"Missing HAM images: {len(missing_images)}\n"
            f"First missing IDs: {missing_images[:10]}"
        )

    if not records:

        raise RuntimeError(
            "HAM test dataset is empty."
        )

    return records


# ============================================================
# 7. PREPARE BCN EXTERNAL EVALUATION DATA
# ============================================================

def build_bcn_records():

    require_path(
        BCN_IMAGE_DIR,
        "BCN image directory"
    )

    require_path(
        BCN_EVAL_CSV,
        "BCN evaluation CSV"
    )

    df = pd.read_csv(
        BCN_EVAL_CSV
    )

    required_columns = {
        "bcn_filename",
        "mapped_label",
        "lesion_id"
    }

    missing = required_columns - set(df.columns)

    if missing:

        raise ValueError(
            f"BCN CSV missing columns: {missing}"
        )

    # Build a case-insensitive filename index.
    bcn_image_index = {
        path.name.lower(): path
        for path in BCN_IMAGE_DIR.iterdir()
        if path.is_file()
    }

    records = []

    missing_images = []
    invalid_labels = []

    for _, row in df.iterrows():

        filename = Path(
            safe_text(row["bcn_filename"])
        ).name

        label_name = safe_text(
            row["mapped_label"]
        ).lower()

        lesion_id = safe_text(
            row["lesion_id"]
        )

        if label_name not in CLASS_TO_INDEX:

            invalid_labels.append(label_name)
            continue

        image_path = bcn_image_index.get(
            filename.lower()
        )

        if image_path is None:

            missing_images.append(filename)
            continue

        records.append({

            "image_path": str(image_path),

            "label_index": CLASS_TO_INDEX[
                label_name
            ],

            "image_identifier": filename,

            "lesion_id": lesion_id

        })

    if invalid_labels:

        raise ValueError(
            f"Unexpected BCN labels: "
            f"{sorted(set(invalid_labels))}"
        )

    if missing_images:

        raise FileNotFoundError(
            f"Missing BCN images: {len(missing_images)}\n"
            f"First missing files: {missing_images[:10]}"
        )

    if not records:

        raise RuntimeError(
            "BCN external dataset is empty."
        )

    return records


# ============================================================
# 8. CREATE SWIN-TINY AND LOAD CHECKPOINT
# ============================================================

def create_and_load_model():

    require_path(
        CHECKPOINT_PATH,
        "Corrected CE checkpoint"
    )

    print(
        "\n[MODEL] Creating Swin-Tiny..."
    )

    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=NUM_CLASSES
    )

    checkpoint = load_checkpoint(
        CHECKPOINT_PATH
    )

    if not isinstance(checkpoint, dict):

        raise TypeError(
            "Invalid checkpoint format."
        )

    if "class_names" in checkpoint:

        checkpoint_classes = list(
            checkpoint["class_names"]
        )

        if checkpoint_classes != CLASS_NAMES:

            raise ValueError(
                "Checkpoint class order mismatch.\n"
                f"Checkpoint: {checkpoint_classes}\n"
                f"Expected: {CLASS_NAMES}"
            )

    if "model_state_dict" not in checkpoint:

        raise KeyError(
            "Checkpoint does not contain model_state_dict.\n"
            f"Available keys: {list(checkpoint.keys())}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    checkpoint_info = {

        "checkpoint_path": str(
            CHECKPOINT_PATH
        ),

        "checkpoint_epoch": checkpoint.get(
            "epoch"
        ),

        "best_validation_macro_f1": checkpoint.get(
            "best_macro_f1"
        ),

        "class_names": CLASS_NAMES,

        "architecture": "swin_tiny_patch4_window7_224",

        "model_name": "Swin-Tiny-CorrectedCE-Recovery"

    }

    print(
        "[MODEL] Checkpoint loaded successfully."
    )

    print(
        "Checkpoint epoch:",
        checkpoint_info["checkpoint_epoch"]
    )

    print(
        "Best validation Macro-F1:",
        checkpoint_info["best_validation_macro_f1"]
    )

    return model, checkpoint_info


# ============================================================
# 9. RUN INFERENCE
# ============================================================

def run_inference(
    model,
    loader,
    dataset_name
):

    model.eval()

    all_targets = []
    all_probabilities = []

    all_image_ids = []
    all_lesion_ids = []

    start_time = time.time()

    total_batches = len(loader)

    print(
        f"\n[INFERENCE] {dataset_name}"
    )

    print(
        "Total images:",
        len(loader.dataset)
    )

    print(
        "Batch size:",
        loader.batch_size
    )

    print(
        "Device:",
        DEVICE
    )

    with torch.inference_mode():

        for batch_index, batch in enumerate(
            loader,
            start=1
        ):

            images, labels, image_ids, lesion_ids = batch

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            if DEVICE.type == "cuda" and USE_AMP:

                with torch.amp.autocast(
                    device_type="cuda",
                    enabled=True
                ):

                    logits = model(images)

            else:

                logits = model(images)

            probabilities = torch.softmax(
                logits.float(),
                dim=1
            )

            all_targets.extend(
                labels.cpu().numpy().astype(int).tolist()
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

            all_image_ids.extend(
                list(image_ids)
            )

            all_lesion_ids.extend(
                list(lesion_ids)
            )

            if (
                batch_index % 100 == 0
                or batch_index == total_batches
            ):

                print(
                    f"Processed batches: "
                    f"{batch_index}/{total_batches}"
                )

    y_true = np.asarray(
        all_targets,
        dtype=np.int64
    )

    y_prob = np.concatenate(
        all_probabilities,
        axis=0
    )

    y_pred = np.argmax(
        y_prob,
        axis=1
    ).astype(np.int64)

    elapsed = time.time() - start_time

    if not (
        len(y_true)
        == len(y_pred)
        == len(all_image_ids)
    ):

        raise RuntimeError(
            "Prediction count does not match dataset size."
        )

    return {

        "y_true": y_true,

        "y_pred": y_pred,

        "y_prob": y_prob,

        "image_ids": all_image_ids,

        "lesion_ids": all_lesion_ids,

        "elapsed_seconds": elapsed

    }


# ============================================================
# 10. CALCULATE OVERALL METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_prob
):

    labels = list(
        range(NUM_CLASSES)
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    try:

        macro_auroc = roc_auc_score(
            y_true,
            y_prob,
            labels=labels,
            multi_class="ovr",
            average="macro"
        )

    except ValueError as error:

        macro_auroc = float("nan")

        print(
            "WARNING: Macro-AUROC unavailable:",
            error
        )

    return {

        "accuracy": float(accuracy),

        "balanced_accuracy": float(
            balanced_accuracy
        ),

        "macro_f1": float(macro_f1),

        "macro_precision": float(
            macro_precision
        ),

        "macro_recall": float(
            macro_recall
        ),

        "macro_auroc": float(
            macro_auroc
        ),

        "n_images": int(len(y_true))

    }


# ============================================================
# 11. SAVE EVALUATION OUTPUTS
# ============================================================

def save_dataset_outputs(
    results,
    dataset_name,
    output_dir
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    y_true = results["y_true"]
    y_pred = results["y_pred"]
    y_prob = results["y_prob"]

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_prob
    )

    # --------------------------------------------------------
    # 11.1 IMAGE-LEVEL PREDICTIONS
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({

        "image_identifier": results["image_ids"],

        "lesion_id": results["lesion_ids"],

        "true_label_index": y_true,

        "true_label": [
            INDEX_TO_CLASS[int(x)]
            for x in y_true
        ],

        "predicted_label_index": y_pred,

        "predicted_label": [
            INDEX_TO_CLASS[int(x)]
            for x in y_pred
        ],

        "correct": y_true == y_pred

    })

    for index, class_name in enumerate(
        CLASS_NAMES
    ):

        prediction_df[
            f"prob_{class_name}"
        ] = y_prob[:, index]

    prediction_df.to_csv(
        output_dir / "predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 11.2 CLASSIFICATION REPORT
    # --------------------------------------------------------

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(
        report_dict
    ).transpose()

    report_df.to_csv(
        output_dir / "classification_report.csv",
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 11.3 PER-CLASS METRICS
    # --------------------------------------------------------

    per_class_rows = []

    for class_name in CLASS_NAMES:

        row = report_dict[class_name]

        per_class_rows.append({

            "class": class_name,

            "precision": row["precision"],

            "recall": row["recall"],

            "f1_score": row["f1-score"],

            "support": int(row["support"])

        })

    per_class_df = pd.DataFrame(
        per_class_rows
    )

    per_class_df.to_csv(
        output_dir / "per_class_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 11.4 CONFUSION MATRIX
    # --------------------------------------------------------

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=[
            f"true_{name}"
            for name in CLASS_NAMES
        ],
        columns=[
            f"pred_{name}"
            for name in CLASS_NAMES
        ]
    )

    confusion_df.to_csv(
        output_dir / "confusion_matrix.csv",
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 11.5 SUMMARY METRICS
    # --------------------------------------------------------

    metrics["elapsed_seconds"] = float(
        results["elapsed_seconds"]
    )

    metrics["seconds_per_image"] = float(
        results["elapsed_seconds"]
        / max(len(y_true), 1)
    )

    pd.DataFrame(
        [metrics]
    ).to_csv(
        output_dir / "metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 11.6 PRINT RESULTS
    # --------------------------------------------------------

    print("\n" + "-" * 75)

    print(
        f"{dataset_name} RESULTS"
    )

    print("-" * 75)

    print(
        f"Accuracy:              {metrics['accuracy']:.6f}"
    )

    print(
        f"Balanced Accuracy:     {metrics['balanced_accuracy']:.6f}"
    )

    print(
        f"Macro-F1:              {metrics['macro_f1']:.6f}"
    )

    print(
        f"Macro Precision:       {metrics['macro_precision']:.6f}"
    )

    print(
        f"Macro Recall:          {metrics['macro_recall']:.6f}"
    )

    print(
        f"Macro AUROC (OvR):     {metrics['macro_auroc']:.6f}"
    )

    print(
        f"Number of images:      {metrics['n_images']}"
    )

    print(
        f"Inference time:        {metrics['elapsed_seconds']:.2f} sec"
    )

    print("\nPER-CLASS RESULTS")

    for _, row in per_class_df.iterrows():

        print(
            f"{row['class']:<6} "
            f"Precision={row['precision']:.4f} "
            f"Recall={row['recall']:.4f} "
            f"F1={row['f1_score']:.4f} "
            f"Support={int(row['support'])}"
        )

    print(
        "\nSaved outputs:",
        output_dir
    )

    return metrics


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("=" * 80)

    print(
        "SWIN-TINY CORRECTED STANDARD CE EVALUATION"
    )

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
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3),
                2
            ),
            "GB"
        )

    print(
        "\nCheckpoint:",
        CHECKPOINT_PATH
    )

    print(
        "Output folder:",
        OUTPUT_ROOT
    )

    # Create separate directories.
    HAM_OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    BCN_OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model, checkpoint_info = create_and_load_model()

    # --------------------------------------------------------
    # HAM10000 INTERNAL TEST
    # --------------------------------------------------------

    print(
        "\n[1] INDEXING HAM10000 IMAGES"
    )

    ham_image_index = build_ham_image_index()

    print(
        "Indexed HAM images:",
        len(ham_image_index)
    )

    print(
        "\n[2] PREPARING HAM10000 TEST SET"
    )

    ham_records = build_ham_test_records(
        ham_image_index
    )

    ham_dataset = EvaluationDataset(
        ham_records,
        EVAL_TRANSFORM
    )

    ham_loader = DataLoader(
        ham_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    print(
        "HAM test samples:",
        len(ham_dataset)
    )

    ham_results = run_inference(
        model,
        ham_loader,
        "HAM10000 INTERNAL TEST"
    )

    ham_metrics = save_dataset_outputs(
        ham_results,
        "HAM10000 INTERNAL TEST",
        HAM_OUTPUT
    )

    # --------------------------------------------------------
    # BCN EXTERNAL EVALUATION SUBSET
    # --------------------------------------------------------

    print(
        "\n[3] PREPARING BCN EXTERNAL SUBSET"
    )

    bcn_records = build_bcn_records()

    bcn_dataset = EvaluationDataset(
        bcn_records,
        EVAL_TRANSFORM
    )

    bcn_loader = DataLoader(
        bcn_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    print(
        "BCN external samples:",
        len(bcn_dataset)
    )

    bcn_results = run_inference(
        model,
        bcn_loader,
        "BCN LABELED EXTERNAL SUBSET"
    )

    bcn_metrics = save_dataset_outputs(
        bcn_results,
        "BCN LABELED EXTERNAL SUBSET",
        BCN_OUTPUT
    )

    # --------------------------------------------------------
    # COMBINED SUMMARY
    # --------------------------------------------------------

    summary_df = pd.DataFrame([

        {
            "dataset": "HAM10000_internal_test",
            **ham_metrics
        },

        {
            "dataset": "BCN_labeled_external_evaluation_subset",
            **bcn_metrics
        }

    ])

    summary_df.to_csv(
        OUTPUT_ROOT / "evaluation_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # SAVE CONFIGURATION
    # --------------------------------------------------------

    evaluation_config = {

        **checkpoint_info,

        "device": str(DEVICE),

        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),

        "batch_size": BATCH_SIZE,

        "num_workers": NUM_WORKERS,

        "amp_enabled": USE_AMP,

        "image_size": IMAGE_SIZE,

        "evaluation_transform": [
            "Resize((256, 256))",
            "CenterCrop(224)",
            "ToTensor()",
            "ImageNet Normalize"
        ],

        "class_order": CLASS_NAMES,

        "ham_test_csv": str(HAM_TEST_CSV),

        "bcn_eval_csv": str(BCN_EVAL_CSV),

        "bcn_image_folder": str(BCN_IMAGE_DIR),

        "bcn_dataset_note": (
            "Labeled external evaluation subset prepared from "
            "bcn_20k_train; not the official bcn_20k_test split."
        )

    }

    save_json(
        evaluation_config,
        OUTPUT_ROOT / "evaluation_config.json"
    )

    # --------------------------------------------------------
    # FINAL
    # --------------------------------------------------------

    print("\n" + "=" * 80)

    print(
        "CORRECTED STANDARD-CE EVALUATION COMPLETE"
    )

    print("=" * 80)

    print("\nFINAL SUMMARY")

    print(
        summary_df.to_string(index=False)
    )

    print(
        "\nOutput folder:",
        OUTPUT_ROOT
    )

    print(
        "\nCheckpoint was evaluated read-only."
    )

    print(
        "No training was performed."
    )

    print(
        "Baseline and class-balanced reports were not modified."
    )

    print("=" * 80)


if __name__ == "__main__":

    main()
