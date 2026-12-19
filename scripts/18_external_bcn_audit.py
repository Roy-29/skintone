from pathlib import Path
import hashlib
import pandas as pd
from PIL import Image


# =========================================================
# PATHS
# =========================================================

ROOT = Path(
    r"D:\SkinLesionResearch\data_external\BCN20000"
)

TRAIN_DIR = ROOT / "bcn_20k_train"
TEST_DIR = ROOT / "bcn_20k_test"

TRAIN_CSV = ROOT / "bcn_20k_train.csv"
TEST_CSV = ROOT / "bcn_20k_test.csv"

REPORT_DIR = Path(
    r"D:\SkinLesionResearch\reports"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# HEADER
# =========================================================

print("=" * 80)
print("BCN20000 EXTERNAL DATASET AUDIT")
print("=" * 80)


# =========================================================
# BASIC FILE CHECK
# =========================================================

print("\n[1] DIRECTORY CHECK")

print("Train directory:")
print(TRAIN_DIR)

print("\nTest directory:")
print(TEST_DIR)

print("\nTrain CSV:")
print(TRAIN_CSV)

print("\nTest CSV:")
print(TEST_CSV)


if not TRAIN_DIR.exists():
    raise FileNotFoundError(
        f"Missing directory: {TRAIN_DIR}"
    )

if not TEST_DIR.exists():
    raise FileNotFoundError(
        f"Missing directory: {TEST_DIR}"
    )

if not TRAIN_CSV.exists():
    raise FileNotFoundError(
        f"Missing CSV: {TRAIN_CSV}"
    )

if not TEST_CSV.exists():
    raise FileNotFoundError(
        f"Missing CSV: {TEST_CSV}"
    )


# =========================================================
# LOAD CSV
# =========================================================

print("\n[2] LOADING METADATA")

train_df = pd.read_csv(
    TRAIN_CSV
)

test_df = pd.read_csv(
    TEST_CSV
)


print(
    "\nTrain rows:",
    len(train_df)
)

print(
    "Test rows:",
    len(test_df)
)


# =========================================================
# COLUMNS
# =========================================================

print(
    "\n[3] TRAIN CSV COLUMNS"
)

for column in train_df.columns:

    print(
        " -",
        column
    )


print(
    "\n[4] TEST CSV COLUMNS"
)

for column in test_df.columns:

    print(
        " -",
        column
    )


# =========================================================
# SAVE COLUMN INFO
# =========================================================

with open(
    REPORT_DIR /
    "bcn_train_columns.txt",
    "w",
    encoding="utf-8"
) as f:

    for column in train_df.columns:
        f.write(
            f"{column}\n"
        )


with open(
    REPORT_DIR /
    "bcn_test_columns.txt",
    "w",
    encoding="utf-8"
) as f:

    for column in test_df.columns:
        f.write(
            f"{column}\n"
        )


# =========================================================
# DETECT IMPORTANT COLUMNS
# =========================================================

def detect_column(
    df,
    candidates
):

    for candidate in candidates:

        if candidate in df.columns:
            return candidate

    return None


IMAGE_COL_TRAIN = detect_column(
    train_df,
    [
        "image_id",
        "image",
        "filename",
        "file_name",
        "img_id",
        "name"
    ]
)

IMAGE_COL_TEST = detect_column(
    test_df,
    [
        "image_id",
        "image",
        "filename",
        "file_name",
        "img_id",
        "name"
    ]
)


LABEL_COL_TRAIN = detect_column(
    train_df,
    [
        "diagnosis",
        "diagnostic",
        "dx",
        "label",
        "target",
        "class",
        "category"
    ]
)


LABEL_COL_TEST = detect_column(
    test_df,
    [
        "diagnosis",
        "diagnostic",
        "dx",
        "label",
        "target",
        "class",
        "category"
    ]
)


print(
    "\n[5] DETECTED COLUMNS"
)

print(
    "Train image column:",
    IMAGE_COL_TRAIN
)

print(
    "Train label column:",
    LABEL_COL_TRAIN
)

print(
    "Test image column:",
    IMAGE_COL_TEST
)

print(
    "Test label column:",
    LABEL_COL_TEST
)


# =========================================================
# METADATA SUMMARY
# =========================================================

print(
    "\n[6] TRAIN LABEL DISTRIBUTION"
)

if LABEL_COL_TRAIN:

    train_label_counts = (
        train_df[
            LABEL_COL_TRAIN
        ]
        .astype(str)
        .value_counts(dropna=False)
    )

    print(
        train_label_counts.to_string()
    )

    train_label_counts.to_csv(
        REPORT_DIR /
        "bcn_train_label_distribution.csv"
    )

else:

    print(
        "No label column detected."
    )


print(
    "\n[7] TEST LABEL DISTRIBUTION"
)

if LABEL_COL_TEST:

    test_label_counts = (
        test_df[
            LABEL_COL_TEST
        ]
        .astype(str)
        .value_counts(dropna=False)
    )

    print(
        test_label_counts.to_string()
    )

    test_label_counts.to_csv(
        REPORT_DIR /
        "bcn_test_label_distribution.csv"
    )

else:

    print(
        "No label column detected."
    )


# =========================================================
# MISSING VALUES
# =========================================================

print(
    "\n[8] MISSING VALUES"
)

train_missing = (
    train_df.isna().sum()
)

test_missing = (
    test_df.isna().sum()
)

print(
    "\nTrain:"
)

print(
    train_missing[
        train_missing > 0
    ].to_string()
)

print(
    "\nTest:"
)

print(
    test_missing[
        test_missing > 0
    ].to_string()
)


train_missing.to_csv(
    REPORT_DIR /
    "bcn_train_missing_values.csv"
)

test_missing.to_csv(
    REPORT_DIR /
    "bcn_test_missing_values.csv"
)


# =========================================================
# DUPLICATE METADATA ROWS
# =========================================================

print(
    "\n[9] DUPLICATE METADATA ROWS"
)

print(
    "Train duplicate rows:",
    train_df.duplicated().sum()
)

print(
    "Test duplicate rows:",
    test_df.duplicated().sum()
)


# =========================================================
# IMAGE FILE INVENTORY
# =========================================================

print(
    "\n[10] IMAGE INVENTORY"
)


train_images = sorted(
    TRAIN_DIR.glob("*.jpg")
)

test_images = sorted(
    TEST_DIR.glob("*.jpg")
)


print(
    "Train JPG images:",
    len(train_images)
)

print(
    "Test JPG images:",
    len(test_images)
)


# =========================================================
# IMAGE ID CONSISTENCY
# =========================================================

def normalize_image_name(value):

    value = str(value)

    value = Path(
        value
    ).stem

    return value


if IMAGE_COL_TRAIN:

    train_csv_ids = set(
        train_df[
            IMAGE_COL_TRAIN
        ]
        .map(normalize_image_name)
    )

    train_file_ids = set(
        p.stem
        for p in train_images
    )

    missing_train_files = (
        train_csv_ids -
        train_file_ids
    )

    extra_train_files = (
        train_file_ids -
        train_csv_ids
    )

    print(
        "\nTrain CSV IDs:",
        len(train_csv_ids)
    )

    print(
        "Train file IDs:",
        len(train_file_ids)
    )

    print(
        "Missing train image files:",
        len(missing_train_files)
    )

    print(
        "Extra train image files:",
        len(extra_train_files)
    )

else:

    missing_train_files = set()
    extra_train_files = set()


if IMAGE_COL_TEST:

    test_csv_ids = set(
        test_df[
            IMAGE_COL_TEST
        ]
        .map(normalize_image_name)
    )

    test_file_ids = set(
        p.stem
        for p in test_images
    )

    missing_test_files = (
        test_csv_ids -
        test_file_ids
    )

    extra_test_files = (
        test_file_ids -
        test_csv_ids
    )

    print(
        "\nTest CSV IDs:",
        len(test_csv_ids)
    )

    print(
        "Test file IDs:",
        len(test_file_ids)
    )

    print(
        "Missing test image files:",
        len(missing_test_files)
    )

    print(
        "Extra test image files:",
        len(extra_test_files)
    )

else:

    missing_test_files = set()
    extra_test_files = set()


# =========================================================
# CROSS-SPLIT IMAGE ID OVERLAP
# =========================================================

print(
    "\n[11] TRAIN / TEST OVERLAP"
)

train_ids = {
    p.stem
    for p in train_images
}

test_ids = {
    p.stem
    for p in test_images
}

overlap_ids = (
    train_ids &
    test_ids
)

print(
    "Train/Test overlapping image IDs:",
    len(overlap_ids)
)


# =========================================================
# IMAGE QUALITY AUDIT
# =========================================================

print(
    "\n[12] IMAGE QUALITY AUDIT"
)


def audit_images(
    image_list,
    split_name
):

    unreadable = []
    non_rgb = []
    small_images = []
    dimensions = []
    formats = []

    for i, path in enumerate(
        image_list,
        start=1
    ):

        try:

            with Image.open(
                path
            ) as img:

                img.verify()

            with Image.open(
                path
            ) as img:

                width, height = (
                    img.size
                )

                mode = img.mode
                fmt = img.format

                dimensions.append(
                    (
                        width,
                        height
                    )
                )

                formats.append(
                    fmt
                )

                if mode != "RGB":
                    non_rgb.append(
                        path.name
                    )

                if (
                    width < 100
                    or
                    height < 100
                ):

                    small_images.append(
                        path.name
                    )

        except Exception as e:

            unreadable.append(
                (
                    path.name,
                    str(e)
                )
            )

        if i % 1000 == 0:

            print(
                f"  {split_name}: "
                f"{i}/{len(image_list)}"
            )


    print(
        f"\n{split_name} unreadable:",
        len(unreadable)
    )

    print(
        f"{split_name} non-RGB:",
        len(non_rgb)
    )

    print(
        f"{split_name} small images:",
        len(small_images)
    )


    if dimensions:

        dimension_series = pd.Series(
            dimensions,
            name="dimensions"
        )

        dimension_counts = (
            dimension_series
            .value_counts()
        )

        print(
            f"{split_name} dimensions:"
        )

        print(
            dimension_counts.head(
                20
            ).to_string()
        )


    return {
        "unreadable":
            unreadable,

        "non_rgb":
            non_rgb,

        "small":
            small_images,

        "dimensions":
            dimensions,

        "formats":
            formats
    }


train_quality = audit_images(
    train_images,
    "Train"
)

test_quality = audit_images(
    test_images,
    "Test"
)


# =========================================================
# EXACT DUPLICATE HASH AUDIT
# =========================================================

print(
    "\n[13] EXACT DUPLICATE HASH AUDIT"
)


def sha256_file(path):

    sha = hashlib.sha256()

    with open(
        path,
        "rb"
    ) as f:

        while True:

            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            sha.update(
                chunk
            )

    return sha.hexdigest()


def hash_images(
    image_list,
    split_name
):

    hashes = {}

    for i, path in enumerate(
        image_list,
        start=1
    ):

        file_hash = sha256_file(
            path
        )

        hashes.setdefault(
            file_hash,
            []
        ).append(
            path.name
        )

        if i % 1000 == 0:

            print(
                f"  {split_name}: "
                f"{i}/{len(image_list)}"
            )

    duplicate_groups = {
        h: files
        for h, files in hashes.items()
        if len(files) > 1
    }

    duplicate_count = sum(
        len(files) - 1
        for files in
        duplicate_groups.values()
    )

    return (
        hashes,
        duplicate_groups,
        duplicate_count
    )


(
    train_hashes,
    train_duplicate_groups,
    train_duplicate_count
) = hash_images(
    train_images,
    "Train"
)


(
    test_hashes,
    test_duplicate_groups,
    test_duplicate_count
) = hash_images(
    test_images,
    "Test"
)


print(
    "\nExact duplicate groups - Train:",
    len(train_duplicate_groups)
)

print(
    "Duplicate images beyond first - Train:",
    train_duplicate_count
)

print(
    "Exact duplicate groups - Test:",
    len(test_duplicate_groups)
)

print(
    "Duplicate images beyond first - Test:",
    test_duplicate_count
)


# Cross split hash overlap

cross_split_hashes = (
    set(train_hashes.keys()) &
    set(test_hashes.keys())
)


print(
    "Exact hash overlap Train/Test:",
    len(cross_split_hashes)
)


# =========================================================
# WRITE SUMMARY
# =========================================================

summary_file = (
    REPORT_DIR /
    "bcn_external_audit_summary.txt"
)


with open(
    summary_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "BCN20000 EXTERNAL DATASET AUDIT\n"
    )

    f.write(
        "=" * 60 + "\n\n"
    )

    f.write(
        f"Train metadata rows: "
        f"{len(train_df)}\n"
    )

    f.write(
        f"Test metadata rows: "
        f"{len(test_df)}\n"
    )

    f.write(
        f"Train images: "
        f"{len(train_images)}\n"
    )

    f.write(
        f"Test images: "
        f"{len(test_images)}\n"
    )

    f.write(
        f"Train/Test image ID overlap: "
        f"{len(overlap_ids)}\n"
    )

    f.write(
        f"Train exact duplicate groups: "
        f"{len(train_duplicate_groups)}\n"
    )

    f.write(
        f"Test exact duplicate groups: "
        f"{len(test_duplicate_groups)}\n"
    )

    f.write(
        f"Cross-split exact hash overlap: "
        f"{len(cross_split_hashes)}\n"
    )

    f.write(
        f"Unreadable train images: "
        f"{len(train_quality['unreadable'])}\n"
    )

    f.write(
        f"Unreadable test images: "
        f"{len(test_quality['unreadable'])}\n"
    )

    f.write(
        f"Non-RGB train images: "
        f"{len(train_quality['non_rgb'])}\n"
    )

    f.write(
        f"Non-RGB test images: "
        f"{len(test_quality['non_rgb'])}\n"
    )

    f.write(
        f"Small train images: "
        f"{len(train_quality['small'])}\n"
    )

    f.write(
        f"Small test images: "
        f"{len(test_quality['small'])}\n"
    )


# =========================================================
# SAVE DUPLICATE REPORTS
# =========================================================

def save_duplicate_groups(
    duplicate_groups,
    output_file
):

    rows = []

    for file_hash, files in (
        duplicate_groups.items()
    ):

        for file_name in files:

            rows.append({

                "sha256":
                    file_hash,

                "file_name":
                    file_name
            })


    pd.DataFrame(
        rows
    ).to_csv(
        output_file,
        index=False
    )


save_duplicate_groups(
    train_duplicate_groups,
    REPORT_DIR /
    "bcn_train_exact_duplicates.csv"
)

save_duplicate_groups(
    test_duplicate_groups,
    REPORT_DIR /
    "bcn_test_exact_duplicates.csv"
)


# =========================================================
# SAVE IMAGE QUALITY REPORT
# =========================================================

pd.DataFrame({
    "split": [
        "train",
        "test"
    ],
    "image_count": [
        len(train_images),
        len(test_images)
    ],
    "unreadable": [
        len(
            train_quality[
                "unreadable"
            ]
        ),
        len(
            test_quality[
                "unreadable"
            ]
        )
    ],
    "non_rgb": [
        len(
            train_quality[
                "non_rgb"
            ]
        ),
        len(
            test_quality[
                "non_rgb"
            ]
        )
    ],
    "small_images": [
        len(
            train_quality[
                "small"
            ]
        ),
        len(
            test_quality[
                "small"
            ]
        )
    ]
}).to_csv(
    REPORT_DIR /
    "bcn_image_quality_summary.csv",
    index=False
)


# =========================================================
# FINAL PRINT
# =========================================================

print(
    "\n"
    + "=" * 80
)

print(
    "BCN20000 AUDIT COMPLETE"
)

print(
    "=" * 80
)

print(
    "\nReports saved in:"
)

print(
    REPORT_DIR
)

print(
    "\nMain summary:"
)

print(
    summary_file
)

print(
    "\nIMPORTANT:"
)

print(
    "No raw BCN20000 files were modified."
)

print(
    "=" * 80
)