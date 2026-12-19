from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torchvision import transforms
import timm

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
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch")

TEST_CSV = ROOT / "splits" / "test.csv"

HAM1 = Path(r"D:\dataverse_files\HAM10000_images_part_1")
HAM2 = Path(r"D:\dataverse_files\HAM10000_images_part_2")

MODEL_PATH = (
    ROOT
    / "models"
    / "resnet50_baseline_best.pth"
)

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

IMAGE_SIZE = 224

CLASSES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
]

CLASS_TO_IDX = {
    cls: i
    for i, cls in enumerate(CLASSES)
}

IDX_TO_CLASS = {
    i: cls
    for i, cls in enumerate(CLASSES)
}


# ============================================================
# TRANSFORM
# ============================================================

transform = transforms.Compose(
    [
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406,
            ],
            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ]
)


# ============================================================
# IMAGE INDEX
# ============================================================

def build_image_index():

    print("\n[1] INDEXING IMAGES")

    image_index = {}

    for folder in [
        HAM1,
        HAM2,
    ]:

        if not folder.exists():
            raise FileNotFoundError(
                f"Image folder not found:\n{folder}"
            )

        for path in folder.iterdir():

            if not path.is_file():
                continue

            if path.suffix.lower() not in [
                ".jpg",
                ".jpeg",
                ".png",
            ]:
                continue

            image_index[
                path.stem
            ] = path

    print(
        f"Indexed images: "
        f"{len(image_index)}"
    )

    return image_index


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

    df = pd.read_csv(
        TEST_CSV
    )

    required = [
        "image_id",
        "dx",
    ]

    for col in required:

        if col not in df.columns:
            raise ValueError(
                f"Missing column '{col}' "
                f"in {TEST_CSV}"
            )

    df = df[
        df["dx"].isin(CLASSES)
    ].copy()

    df["label_idx"] = (
        df["dx"]
        .map(CLASS_TO_IDX)
        .astype(int)
    )

    print(
        f"Test samples: {len(df)}"
    )

    return df.reset_index(
        drop=True
    )


# ============================================================
# DATASET
# ============================================================

class HAMTestDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        dataframe,
        image_index,
    ):

        self.df = dataframe.reset_index(
            drop=True
        )

        self.image_index = image_index

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_id = str(
            row["image_id"]
        )

        label = int(
            row["label_idx"]
        )

        if image_id not in self.image_index:

            raise FileNotFoundError(
                f"Image not found: "
                f"{image_id}"
            )

        image_path = (
            self.image_index[
                image_id
            ]
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        tensor = transform(
            image
        )

        return (
            tensor,
            label,
            image_id,
        )


# ============================================================
# MODEL
# ============================================================

def build_model():

    print(
        "\n[2] LOADING BEST RESNET-50"
    )

    model = timm.create_model(
        "resnet50",
        pretrained=False,
        num_classes=7,
    )

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(
            model.fc.in_features,
            7,
        ),
    )

    print(
        "Loading checkpoint on CPU..."
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(
        checkpoint,
        dict,
    ):

        if (
            "model_state_dict"
            in checkpoint
        ):

            state_dict = (
                checkpoint[
                    "model_state_dict"
                ]
            )

        elif (
            "state_dict"
            in checkpoint
        ):

            state_dict = (
                checkpoint[
                    "state_dict"
                ]
            )

        else:

            state_dict = checkpoint

    else:

        state_dict = checkpoint

    # remove possible "module." prefix
    cleaned_state = {}

    for key, value in state_dict.items():

        new_key = key

        if new_key.startswith(
            "module."
        ):
            new_key = new_key[
                len("module.") :
            ]

        cleaned_state[
            new_key
        ] = value

    model.load_state_dict(
        cleaned_state,
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    print(
        f"Model loaded: {MODEL_PATH}"
    )

    return model


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    model,
    dataset,
):

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    all_true = []
    all_pred = []
    all_prob = []
    all_ids = []

    print(
        "\n[3] RUNNING TEST EVALUATION"
    )

    with torch.inference_mode():

        for (
            images,
            labels,
            image_ids,
        ) in tqdm(
            loader,
            desc="Testing",
        ):

            images = images.to(
                DEVICE,
                non_blocking=True,
            )

            outputs = model(
                images
            )

            probabilities = (
                torch.softmax(
                    outputs,
                    dim=1,
                )
            )

            predictions = (
                torch.argmax(
                    probabilities,
                    dim=1,
                )
            )

            all_true.extend(
                labels.numpy().tolist()
            )

            all_pred.extend(
                predictions
                .cpu()
                .numpy()
                .tolist()
            )

            all_prob.append(
                probabilities
                .cpu()
                .numpy()
            )

            all_ids.extend(
                list(image_ids)
            )

    y_true = np.asarray(
        all_true,
        dtype=int,
    )

    y_pred = np.asarray(
        all_pred,
        dtype=int,
    )

    y_prob = np.concatenate(
        all_prob,
        axis=0,
    )

    return (
        y_true,
        y_pred,
        y_prob,
        all_ids,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 80
    )

    print(
        "RESNET-50 FINAL TEST EVALUATION"
    )

    print(
        "=" * 80
    )

    print(
        f"\nDevice: {DEVICE}"
    )

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    image_index = (
        build_image_index()
    )

    test_df = (
        load_test_data()
    )

    dataset = HAMTestDataset(
        test_df,
        image_index,
    )

    model = build_model()

    (
        y_true,
        y_pred,
        y_prob,
        image_ids,
    ) = evaluate(
        model,
        dataset,
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            y_pred,
        )
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    macro_precision = (
        precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    macro_recall = (
        recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    try:

        macro_auroc = (
            roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="macro",
                labels=list(
                    range(len(CLASSES))
                ),
            )
        )

    except ValueError:

        macro_auroc = np.nan

    print(
        "\n" + "=" * 80
    )

    print(
        "FINAL METRICS"
    )

    print(
        "=" * 80
    )

    print(
        f"Accuracy: "
        f"{accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy: "
        f"{balanced_accuracy:.4f}"
    )

    print(
        f"Macro-F1: "
        f"{macro_f1:.4f}"
    )

    print(
        f"Macro Precision: "
        f"{macro_precision:.4f}"
    )

    print(
        f"Macro Recall: "
        f"{macro_recall:.4f}"
    )

    print(
        f"Macro AUROC: "
        f"{macro_auroc:.4f}"
    )

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=list(
            range(len(CLASSES))
        ),
        target_names=CLASSES,
        zero_division=0,
    )

    print(
        "\nCLASSIFICATION REPORT"
    )

    print(report)

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(
            range(len(CLASSES))
        ),
    )

    cm_df = pd.DataFrame(
        cm,
        index=CLASSES,
        columns=CLASSES,
    )

    print(
        "\nCONFUSION MATRIX"
    )

    print(
        cm_df.to_string()
    )

    # --------------------------------------------------------
    # PREDICTION CSV
    # --------------------------------------------------------

    prediction_data = {
        "image_id": image_ids,
        "true_class": [
            IDX_TO_CLASS[x]
            for x in y_true
        ],
        "predicted_class": [
            IDX_TO_CLASS[x]
            for x in y_pred
        ],
        "correct": (
            y_true == y_pred
        ),
    }

    for i, cls in enumerate(
        CLASSES
    ):

        prediction_data[
            f"prob_{cls}"
        ] = y_prob[:, i]

    predictions_df = pd.DataFrame(
        prediction_data
    )

    prediction_path = (
        REPORT_DIR
        / "resnet50_test_predictions.csv"
    )

    predictions_df.to_csv(
        prediction_path,
        index=False,
    )

    # --------------------------------------------------------
    # METRICS CSV
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(
        [
            {
                "model": "ResNet-50",
                "accuracy": accuracy,
                "balanced_accuracy":
                    balanced_accuracy,
                "macro_f1": macro_f1,
                "macro_precision":
                    macro_precision,
                "macro_recall":
                    macro_recall,
                "macro_auroc":
                    macro_auroc,
            }
        ]
    )

    metrics_path = (
        REPORT_DIR
        / "resnet50_test_metrics.csv"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
    )

    # --------------------------------------------------------
    # CONFUSION CSV
    # --------------------------------------------------------

    cm_path = (
        REPORT_DIR
        / "resnet50_test_confusion_matrix.csv"
    )

    cm_df.to_csv(
        cm_path
    )

    print(
        "\nSaved:"
    )

    print(
        prediction_path
    )

    print(
        metrics_path
    )

    print(
        cm_path
    )

    print(
        "\nRESNET-50 EVALUATION COMPLETE"
    )


if __name__ == "__main__":
    main()