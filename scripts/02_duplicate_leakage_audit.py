from pathlib import Path
import hashlib
import pandas as pd
from tqdm import tqdm

# =========================================================
# PATHS
# =========================================================

DATASET_ROOT = Path(r"D:\dataverse_files")

HAM_PART_1 = DATASET_ROOT / "HAM10000_images_part_1"
HAM_PART_2 = DATASET_ROOT / "HAM10000_images_part_2"

SEGMENTATION_DIR = (
    DATASET_ROOT / "HAM10000_segmentations_lesion_tschandl"
)

METADATA_FILE = DATASET_ROOT / "HAM10000_metadata"

REPORT_DIR = Path(r"D:\SkinLesionResearch\reports")
REPORT_DIR.mkdir(exist_ok=True)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
}


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_image_files(folder):
    """Find image files inside a folder."""
    if not folder.exists():
        return []

    return [
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]


def sha256_file(path):
    """Calculate SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def normalize_mask_name(path):
    """
    Convert segmentation filename into image ID form.

    Example:
    ISIC_0027419_segmentation.png
    -> ISIC_0027419
    """

    name = path.stem

    suffix = "_segmentation"

    if name.lower().endswith(suffix):
        name = name[:-len(suffix)]

    return name


# =========================================================
# HEADER
# =========================================================

print("=" * 75)
print("HAM10000 DUPLICATE + LEAKAGE AUDIT")
print("=" * 75)


# =========================================================
# 1. LOAD METADATA
# =========================================================

print("\n[1] LOADING METADATA")

df = pd.read_csv(METADATA_FILE)

print("Metadata rows:", len(df))
print("Columns:", df.columns.tolist())


# =========================================================
# 2. FIND ALL HAM10000 IMAGES
# =========================================================

print("\n[2] INDEXING HAM10000 IMAGES")

ham_images = (
    get_image_files(HAM_PART_1)
    + get_image_files(HAM_PART_2)
)

print("HAM10000 image files found:", len(ham_images))


# =========================================================
# 3. IMAGE ID ↔ FILE MATCHING
# =========================================================

print("\n[3] CHECKING IMAGE ID ↔ FILE MATCHING")

image_file_map = {
    p.stem: p
    for p in ham_images
}

metadata_image_ids = set(df["image_id"].astype(str))

file_image_ids = set(image_file_map.keys())

missing_image_files = sorted(
    metadata_image_ids - file_image_ids
)

extra_image_files = sorted(
    file_image_ids - metadata_image_ids
)

print(
    "Metadata images missing from folders:",
    len(missing_image_files)
)

print(
    "Image files without metadata:",
    len(extra_image_files)
)

if missing_image_files:

    pd.DataFrame(
        {"image_id": missing_image_files}
    ).to_csv(
        REPORT_DIR / "missing_image_files.csv",
        index=False
    )

if extra_image_files:

    pd.DataFrame(
        {"image_id": extra_image_files}
    ).to_csv(
        REPORT_DIR / "extra_image_files.csv",
        index=False
    )


# =========================================================
# 4. EXACT DUPLICATE CHECK
# =========================================================

print("\n[4] EXACT DUPLICATE IMAGE CHECK")

hash_records = []

for image_path in tqdm(
    ham_images,
    desc="Hashing images"
):

    try:

        file_hash = sha256_file(image_path)

        hash_records.append(
            {
                "image_id": image_path.stem,
                "file": str(image_path),
                "sha256": file_hash,
            }
        )

    except Exception as e:

        print(
            f"\nCould not hash {image_path}: {e}"
        )


hash_df = pd.DataFrame(hash_records)

duplicate_hash_groups = (
    hash_df[
        hash_df.duplicated(
            "sha256",
            keep=False
        )
    ]
    .sort_values("sha256")
)

print(
    "Exact duplicate image groups:",
    duplicate_hash_groups["sha256"].nunique()
)

print(
    "Images involved in exact duplicates:",
    len(duplicate_hash_groups)
)

if not duplicate_hash_groups.empty:

    duplicate_hash_groups.to_csv(
        REPORT_DIR / "exact_duplicate_images.csv",
        index=False
    )


# =========================================================
# 5. LESION-LEVEL ANALYSIS
# =========================================================

print("\n[5] LESION-LEVEL ANALYSIS")

lesion_counts = (
    df["lesion_id"]
    .value_counts()
)

multi_image_lesions = (
    lesion_counts[
        lesion_counts > 1
    ]
)

print(
    "Unique lesions:",
    df["lesion_id"].nunique()
)

print(
    "Lesions with multiple images:",
    len(multi_image_lesions)
)

print(
    "Maximum images for one lesion:",
    lesion_counts.max()
)


# =========================================================
# 6. CHECK LABEL CONSISTENCY WITHIN LESION
# =========================================================

print("\n[6] LESION LABEL CONSISTENCY")

label_counts = (
    df.groupby("lesion_id")["dx"]
    .nunique()
)

inconsistent_lesions = label_counts[
    label_counts > 1
]

print(
    "Lesions with multiple diagnosis labels:",
    len(inconsistent_lesions)
)

if len(inconsistent_lesions) > 0:

    inconsistent_df = (
        df[
            df["lesion_id"].isin(
                inconsistent_lesions.index
            )
        ]
        .sort_values("lesion_id")
    )

    inconsistent_df.to_csv(
        REPORT_DIR / "lesion_label_conflicts.csv",
        index=False
    )


# =========================================================
# 7. CHECK IMAGE ID DUPLICATES
# =========================================================

print("\n[7] IMAGE ID DUPLICATE CHECK")

duplicate_image_ids = (
    df[
        df["image_id"].duplicated(
            keep=False
        )
    ]
)

print(
    "Duplicate image IDs:",
    len(duplicate_image_ids)
)

if not duplicate_image_ids.empty:

    duplicate_image_ids.to_csv(
        REPORT_DIR / "duplicate_image_ids.csv",
        index=False
    )


# =========================================================
# 8. SEGMENTATION MASK AUDIT
# =========================================================

print("\n[8] SEGMENTATION MASK AUDIT")

segmentation_files = get_image_files(
    SEGMENTATION_DIR
)

print(
    "Segmentation files:",
    len(segmentation_files)
)

mask_ids = {
    normalize_mask_name(p)
    for p in segmentation_files
}

metadata_ids = set(
    df["image_id"].astype(str)
)

masks_without_metadata = sorted(
    mask_ids - metadata_ids
)

images_without_masks = sorted(
    metadata_ids - mask_ids
)

print(
    "Masks without matching metadata image ID:",
    len(masks_without_metadata)
)

print(
    "Metadata images without segmentation mask:",
    len(images_without_masks)
)

if masks_without_metadata:

    pd.DataFrame(
        {
            "image_id": masks_without_metadata
        }
    ).to_csv(
        REPORT_DIR / "orphan_segmentation_masks.csv",
        index=False
    )

if images_without_masks:

    pd.DataFrame(
        {
            "image_id": images_without_masks
        }
    ).to_csv(
        REPORT_DIR / "images_without_segmentation_masks.csv",
        index=False
    )


# =========================================================
# 9. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("AUDIT SUMMARY")
print("=" * 75)

print(
    "HAM10000 images:",
    len(ham_images)
)

print(
    "Metadata records:",
    len(df)
)

print(
    "Missing image files:",
    len(missing_image_files)
)

print(
    "Extra image files:",
    len(extra_image_files)
)

print(
    "Exact duplicate groups:",
    duplicate_hash_groups["sha256"].nunique()
)

print(
    "Multi-image lesions:",
    len(multi_image_lesions)
)

print(
    "Lesion label conflicts:",
    len(inconsistent_lesions)
)

print(
    "Segmentation masks:",
    len(segmentation_files)
)

print(
    "Masks without metadata:",
    len(masks_without_metadata)
)

print(
    "Images without masks:",
    len(images_without_masks)
)

print("\nReports saved to:")

print(REPORT_DIR)

print("\nAudit complete.")

print("=" * 75)