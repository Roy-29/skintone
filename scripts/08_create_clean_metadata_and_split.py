from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# =========================================================
# HAM10000 CLEAN METADATA + LESION-LEVEL STRATIFIED SPLIT
# =========================================================
#
# Purpose:
# 1. Load original HAM10000 metadata
# 2. Exclude only the 2 confirmed exact-duplicate records
# 3. Keep the raw dataset untouched
# 4. Create a clean working metadata table
# 5. Create lesion-level Train / Validation / Test splits
# 6. Prevent the same lesion from appearing in multiple splits
# 7. Save all split files and summary reports
#
# Target split:
#   Train      ≈ 80%
#   Validation ≈ 10%
#   Test       ≈ 10%
#
# Important:
#   Splitting is done by lesion_id, not image_id.
# =========================================================


# =========================================================
# 1. PATHS
# =========================================================

DATASET_ROOT = Path(r"D:\dataverse_files")

METADATA_FILE = DATASET_ROOT / "HAM10000_metadata"

DUPLICATE_FILE = Path(
    r"D:\SkinLesionResearch\reports\exact_duplicate_images.csv"
)

REPORT_DIR = Path(
    r"D:\SkinLesionResearch\reports"
)

SPLIT_DIR = Path(
    r"D:\SkinLesionResearch\splits"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SPLIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# 2. SETTINGS
# =========================================================

RANDOM_STATE = 42

# ---------------------------------------------------------
# First split
#
# 10 folds:
# One fold ≈ 10% Test
# Remaining ≈ 90% Development
# ---------------------------------------------------------

TEST_N_SPLITS = 10


# ---------------------------------------------------------
# Second split
#
# Development data ≈ 90% of total
#
# 9 folds:
# One fold ≈ 1/9 of development
#
# 1/9 × 90% ≈ 10% of total
#
# Therefore:
# Train ≈ 80%
# Validation ≈ 10%
# Test ≈ 10%
# ---------------------------------------------------------

VAL_N_SPLITS = 9


# =========================================================
# 3. HEADER
# =========================================================

print("=" * 80)
print("HAM10000 CLEAN METADATA + LESION-LEVEL STRATIFIED SPLIT")
print("=" * 80)


# =========================================================
# 4. LOAD ORIGINAL METADATA
# =========================================================

print("\n[1] LOADING ORIGINAL METADATA")

df = pd.read_csv(METADATA_FILE)

print(
    "Original records:",
    len(df)
)

print(
    "Original unique lesions:",
    df["lesion_id"].nunique()
)

print(
    "Columns:",
    df.columns.tolist()
)


# =========================================================
# 5. BASIC VALIDATION OF ORIGINAL METADATA
# =========================================================

print("\n[2] VALIDATING ORIGINAL METADATA")

duplicate_image_ids = (
    df["image_id"]
    .duplicated()
    .sum()
)

duplicate_pairs = (
    df.duplicated(
        subset=["lesion_id", "image_id"]
    )
    .sum()
)

lesion_dx_counts = (
    df.groupby("lesion_id")["dx"]
    .nunique()
)

lesion_dx_conflicts = (
    lesion_dx_counts > 1
).sum()

print(
    "Duplicate image IDs:",
    duplicate_image_ids
)

print(
    "Duplicate lesion-image pairs:",
    duplicate_pairs
)

print(
    "Lesions with diagnosis conflicts:",
    lesion_dx_conflicts
)


# =========================================================
# 6. LOAD EXACT DUPLICATE REPORT
# =========================================================

print("\n[3] PROCESSING CONFIRMED EXACT DUPLICATES")

duplicates = pd.read_csv(
    DUPLICATE_FILE
)

print(
    "Exact-duplicate records in report:",
    len(duplicates)
)


# =========================================================
# 7. DETERMINE WHICH EXACT DUPLICATES TO EXCLUDE
# =========================================================
#
# Deterministic rule:
#
# For each SHA-256 duplicate group:
#   - Sort image IDs alphabetically
#   - Keep the first image
#   - Exclude the remaining image(s)
#
# This does NOT modify or delete the raw images.
# It only creates a clean working metadata table.
# =========================================================

duplicate_to_exclude = []

for sha256, group in duplicates.groupby(
    "sha256"
):

    ids = sorted(
        group["image_id"]
        .astype(str)
        .unique()
        .tolist()
    )

    if len(ids) <= 1:
        continue

    keep_id = ids[0]

    for image_id in ids[1:]:

        duplicate_to_exclude.append(
            {
                "image_id": image_id,
                "sha256": sha256,
                "kept_image_id": keep_id,
                "reason": (
                    "exact_duplicate_same_file_content"
                ),
            }
        )


excluded_df = pd.DataFrame(
    duplicate_to_exclude
)


# =========================================================
# 8. SAVE EXACT-DUPLICATE EXCLUSION REPORT
# =========================================================

excluded_file = (
    REPORT_DIR /
    "excluded_exact_duplicates.csv"
)

excluded_df.to_csv(
    excluded_file,
    index=False
)

print(
    "Records excluded:",
    len(excluded_df)
)

if not excluded_df.empty:

    print("\nExact-duplicate exclusions:")

    print(
        excluded_df.to_string(
            index=False
        )
    )


# =========================================================
# 9. CREATE CLEAN WORKING METADATA
# =========================================================

print("\n[4] CREATING CLEAN WORKING METADATA")

df["image_id"] = (
    df["image_id"]
    .astype(str)
)

excluded_ids = set(
    excluded_df["image_id"]
    .astype(str)
)

clean_df = df[
    ~df["image_id"].isin(
        excluded_ids
    )
].copy()

# Reset row index
clean_df = clean_df.reset_index(
    drop=True
)

print(
    "Clean working records:",
    len(clean_df)
)

print(
    "Clean unique lesions:",
    clean_df["lesion_id"].nunique()
)


# =========================================================
# 10. CLEAN METADATA INTEGRITY CHECK
# =========================================================

print("\n[5] CLEAN METADATA INTEGRITY CHECK")

clean_duplicate_image_ids = (
    clean_df["image_id"]
    .duplicated()
    .sum()
)

clean_duplicate_pairs = (
    clean_df
    .duplicated(
        subset=[
            "lesion_id",
            "image_id"
        ]
    )
    .sum()
)

clean_lesion_dx_counts = (
    clean_df
    .groupby("lesion_id")["dx"]
    .nunique()
)

clean_lesion_dx_conflicts = (
    clean_lesion_dx_counts > 1
).sum()

print(
    "Duplicate image IDs:",
    clean_duplicate_image_ids
)

print(
    "Duplicate lesion-image pairs:",
    clean_duplicate_pairs
)

print(
    "Lesions with diagnosis conflicts:",
    clean_lesion_dx_conflicts
)


# =========================================================
# 11. SAVE CLEAN METADATA
# =========================================================

clean_metadata_file = (
    SPLIT_DIR /
    "clean_metadata.csv"
)

clean_df.to_csv(
    clean_metadata_file,
    index=False
)

print(
    "\nClean metadata saved to:"
)

print(
    clean_metadata_file
)


# =========================================================
# 12. FIRST SPLIT
#     DEVELOPMENT vs TEST
# =========================================================

print("\n[6] CREATING LESION-LEVEL TEST SPLIT")

X = clean_df["image_id"]
y = clean_df["dx"]
groups = clean_df["lesion_id"]


sgkf_test = StratifiedGroupKFold(
    n_splits=TEST_N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# One fold becomes test
development_idx, test_idx = next(
    sgkf_test.split(
        X,
        y,
        groups
    )
)


development_df = (
    clean_df
    .iloc[development_idx]
    .copy()
    .reset_index(drop=True)
)

test_df = (
    clean_df
    .iloc[test_idx]
    .copy()
    .reset_index(drop=True)
)


print(
    "Development images:",
    len(development_df)
)

print(
    "Test images:",
    len(test_df)
)


# =========================================================
# 13. SECOND SPLIT
#     TRAIN vs VALIDATION
# =========================================================

print(
    "\n[7] CREATING LESION-LEVEL VALIDATION SPLIT"
)


X_dev = development_df["image_id"]
y_dev = development_df["dx"]
groups_dev = development_df["lesion_id"]


sgkf_val = StratifiedGroupKFold(
    n_splits=VAL_N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


train_idx, val_idx = next(
    sgkf_val.split(
        X_dev,
        y_dev,
        groups_dev
    )
)


train_df = (
    development_df
    .iloc[train_idx]
    .copy()
    .reset_index(drop=True)
)

val_df = (
    development_df
    .iloc[val_idx]
    .copy()
    .reset_index(drop=True)
)


print(
    "Train images:",
    len(train_df)
)

print(
    "Validation images:",
    len(val_df)
)


# =========================================================
# 14. ASSIGN SPLIT LABELS
# =========================================================

train_df["split"] = "train"

val_df["split"] = "validation"

test_df["split"] = "test"


# =========================================================
# 15. COMBINE FINAL DATA
# =========================================================

final_df = pd.concat(
    [
        train_df,
        val_df,
        test_df
    ],
    ignore_index=True
)


# =========================================================
# 16. VERIFY TOTAL COUNT
# =========================================================

print("\n[8] VERIFYING TOTAL COUNTS")

expected_total = len(clean_df)
actual_total = len(final_df)

print(
    "Expected working images:",
    expected_total
)

print(
    "Images assigned to splits:",
    actual_total
)

if expected_total != actual_total:

    raise RuntimeError(
        "ERROR: Some images were lost or duplicated during splitting."
    )

print(
    "Count verification: PASSED"
)


# =========================================================
# 17. VERIFY IMAGE-LEVEL LEAKAGE
# =========================================================

print(
    "\n[9] VERIFYING IMAGE-LEVEL LEAKAGE"
)

image_split_counts = (
    final_df
    .groupby("image_id")["split"]
    .nunique()
)

images_in_multiple_splits = (
    image_split_counts > 1
).sum()

duplicate_split_images = (
    final_df["image_id"]
    .duplicated()
    .sum()
)

print(
    "Images appearing in multiple splits:",
    images_in_multiple_splits
)

print(
    "Duplicate image IDs across final table:",
    duplicate_split_images
)


# =========================================================
# 18. VERIFY LESION-LEVEL LEAKAGE
# =========================================================

print(
    "\n[10] VERIFYING LESION-LEVEL LEAKAGE"
)

lesion_split_counts = (
    final_df
    .groupby("lesion_id")["split"]
    .nunique()
)

lesions_in_multiple_splits = (
    lesion_split_counts > 1
).sum()

print(
    "Lesions appearing in multiple splits:",
    lesions_in_multiple_splits
)


# =========================================================
# 19. HARD FAIL IF LEAKAGE EXISTS
# =========================================================

if images_in_multiple_splits > 0:

    raise RuntimeError(
        "ERROR: Image-level leakage detected."
    )


if lesions_in_multiple_splits > 0:

    raise RuntimeError(
        "ERROR: Lesion-level leakage detected."
    )


# =========================================================
# 20. CLASS DISTRIBUTION
# =========================================================

print(
    "\n[11] CLASS DISTRIBUTION BY SPLIT"
)

class_table = pd.crosstab(
    final_df["split"],
    final_df["dx"]
)

print(
    class_table.to_string()
)


# Add row percentages
class_percentage_table = (
    pd.crosstab(
        final_df["split"],
        final_df["dx"],
        normalize="index"
    )
    * 100
)

class_percentage_table = (
    class_percentage_table
    .round(2)
)

print(
    "\nClass distribution percentages:"
)

print(
    class_percentage_table.to_string()
)


# =========================================================
# 21. SPLIT SIZE
# =========================================================

print(
    "\n[12] SPLIT SIZE"
)

split_counts = (
    final_df["split"]
    .value_counts()
    .reindex(
        [
            "train",
            "validation",
            "test"
        ]
    )
    .fillna(0)
    .astype(int)
    .rename_axis("split")
    .reset_index(
        name="images"
    )
)

split_counts["percentage"] = (
    split_counts["images"]
    / len(final_df)
    * 100
).round(2)


print(
    split_counts.to_string(
        index=False
    )
)


# =========================================================
# 22. UNIQUE LESIONS PER SPLIT
# =========================================================

print(
    "\n[13] UNIQUE LESIONS PER SPLIT"
)

lesion_counts = (
    final_df
    .groupby("split")["lesion_id"]
    .nunique()
    .reindex(
        [
            "train",
            "validation",
            "test"
        ]
    )
    .reset_index()
)

lesion_counts.columns = [
    "split",
    "unique_lesions"
]

print(
    lesion_counts.to_string(
        index=False
    )
)


# =========================================================
# 23. CHECK ALL 7 CLASSES
# =========================================================

print(
    "\n[14] CHECKING CLASS PRESENCE"
)

expected_classes = sorted(
    clean_df["dx"]
    .unique()
)

print(
    "Expected classes:",
    expected_classes
)

for split_name in [
    "train",
    "validation",
    "test"
]:

    present_classes = sorted(
        final_df[
            final_df["split"] == split_name
        ]["dx"]
        .unique()
    )

    missing_classes = sorted(
        set(expected_classes)
        - set(present_classes)
    )

    print(
        f"{split_name}:"
    )

    print(
        "  Present:",
        present_classes
    )

    print(
        "  Missing:",
        missing_classes
    )

    if missing_classes:

        raise RuntimeError(
            f"ERROR: Missing classes in {split_name}: "
            f"{missing_classes}"
        )


# =========================================================
# 24. CHECK SAME LESION HAS ONE LABEL
# =========================================================

print(
    "\n[15] FINAL LESION LABEL CONSISTENCY CHECK"
)

final_lesion_labels = (
    final_df
    .groupby("lesion_id")["dx"]
    .nunique()
)

final_label_conflicts = (
    final_lesion_labels > 1
).sum()

print(
    "Lesions with multiple labels:",
    final_label_conflicts
)

if final_label_conflicts > 0:

    raise RuntimeError(
        "ERROR: Lesion diagnosis conflict detected."
    )


# =========================================================
# 25. SAVE FINAL SPLIT FILES
# =========================================================

print(
    "\n[16] SAVING FINAL SPLIT FILES"
)

train_file = (
    SPLIT_DIR /
    "train.csv"
)

validation_file = (
    SPLIT_DIR /
    "validation.csv"
)

test_file = (
    SPLIT_DIR /
    "test.csv"
)

all_split_file = (
    SPLIT_DIR /
    "all_splits.csv"
)

summary_file = (
    SPLIT_DIR /
    "split_summary.csv"
)

class_distribution_file = (
    SPLIT_DIR /
    "class_distribution.csv"
)

class_percentage_file = (
    SPLIT_DIR /
    "class_distribution_percentages.csv"
)

lesion_summary_file = (
    SPLIT_DIR /
    "lesion_counts_by_split.csv"
)


train_df.to_csv(
    train_file,
    index=False
)

val_df.to_csv(
    validation_file,
    index=False
)

test_df.to_csv(
    test_file,
    index=False
)

final_df.to_csv(
    all_split_file,
    index=False
)

split_counts.to_csv(
    summary_file,
    index=False
)

class_table.to_csv(
    class_distribution_file
)

class_percentage_table.to_csv(
    class_percentage_file
)

lesion_counts.to_csv(
    lesion_summary_file,
    index=False
)


# =========================================================
# 26. SAVE SPLIT INFORMATION
# =========================================================

split_info_file = (
    REPORT_DIR /
    "split_methodology.txt"
)

with open(
    split_info_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "HAM10000 Split Methodology\n"
    )

    f.write(
        "===========================\n\n"
    )

    f.write(
        "Dataset: HAM10000\n"
    )

    f.write(
        "Random state: 42\n"
    )

    f.write(
        "Grouping variable: lesion_id\n"
    )

    f.write(
        "Stratification target: dx\n"
    )

    f.write(
        "Test split: StratifiedGroupKFold, "
        "n_splits=10\n"
    )

    f.write(
        "Validation split: StratifiedGroupKFold, "
        "n_splits=9 on development set\n"
    )

    f.write(
        "Target proportions: approximately "
        "80% train / 10% validation / 10% test\n"
    )

    f.write(
        "Exact duplicate exclusion rule: "
        "within each SHA-256 duplicate group, "
        "retain lexicographically smallest image_id\n"
    )

    f.write(
        "\nRaw dataset was not modified.\n"
    )


# =========================================================
# 27. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 80)
print("FINAL SPLIT SUMMARY")
print("=" * 80)

print(
    "Original images:",
    len(df)
)

print(
    "Exact duplicates excluded:",
    len(excluded_df)
)

print(
    "Final working images:",
    len(clean_df)
)

print(
    "Train images:",
    len(train_df)
)

print(
    "Validation images:",
    len(val_df)
)

print(
    "Test images:",
    len(test_df)
)

print(
    "Unique lesions:",
    clean_df["lesion_id"].nunique()
)

print(
    "Image leakage:",
    images_in_multiple_splits
)

print(
    "Lesion leakage:",
    lesions_in_multiple_splits
)

print(
    "Lesion label conflicts:",
    final_label_conflicts
)

print(
    "\nTarget split:"
)

print(
    "Train      ≈ 80%"
)

print(
    "Validation ≈ 10%"
)

print(
    "Test       ≈ 10%"
)

print(
    "\nRaw dataset remains untouched."
)

print(
    "\nSplit files saved to:"
)

print(
    SPLIT_DIR
)

print("\nReports saved to:")

print(
    REPORT_DIR
)

print("\n" + "=" * 80)
print("SPLIT COMPLETE")
print("=" * 80)