from pathlib import Path
import pandas as pd
from PIL import Image

# =========================================================
# PATHS
# =========================================================

DATASET_ROOT = Path(r"D:\dataverse_files")

HAM_PART_1 = DATASET_ROOT / "HAM10000_images_part_1"
HAM_PART_2 = DATASET_ROOT / "HAM10000_images_part_2"

SEGMENTATION_DIR = DATASET_ROOT / "HAM10000_segmentations_lesion_tschandl"

ISIC_TEST_DIR = DATASET_ROOT / "ISIC2018_Task3_Test_Images"

METADATA_FILE = DATASET_ROOT / "HAM10000_metadata"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# =========================================================
# HELPER FUNCTION
# =========================================================

def find_images(folder):
    """Return image files inside a folder."""
    if not folder.exists():
        return []

    return [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]


# =========================================================
# HEADER
# =========================================================

print("=" * 75)
print("HAM10000 DATASET INVENTORY - REFINED")
print("=" * 75)


# =========================================================
# 1. CHECK REQUIRED FOLDERS
# =========================================================

print("\n[1] CHECKING DATASET FOLDERS")

folders = {
    "HAM10000 part 1": HAM_PART_1,
    "HAM10000 part 2": HAM_PART_2,
    "Segmentation masks": SEGMENTATION_DIR,
    "ISIC2018 test images": ISIC_TEST_DIR,
}

for name, path in folders.items():

    status = "FOUND" if path.exists() else "NOT FOUND"

    print(f"{name:<25} : {status}")
    print(f"  Path: {path}")


# =========================================================
# 2. COUNT HAM10000 IMAGES
# =========================================================

print("\n[2] HAM10000 IMAGE COUNT")

ham_part_1_images = find_images(HAM_PART_1)
ham_part_2_images = find_images(HAM_PART_2)

print("Part 1 images:", len(ham_part_1_images))
print("Part 2 images:", len(ham_part_2_images))

ham_images = ham_part_1_images + ham_part_2_images

print("TOTAL HAM10000 IMAGES:", len(ham_images))


# =========================================================
# 3. COUNT SEGMENTATION MASKS
# =========================================================

print("\n[3] SEGMENTATION MASK COUNT")

segmentation_images = find_images(SEGMENTATION_DIR)

print("TOTAL SEGMENTATION FILES:", len(segmentation_images))


# =========================================================
# 4. COUNT ISIC2018 TEST IMAGES
# =========================================================

print("\n[4] ISIC2018 TEST IMAGE COUNT")

isic_test_images = find_images(ISIC_TEST_DIR)

print("TOTAL ISIC2018 TEST IMAGES:", len(isic_test_images))


# =========================================================
# 5. METADATA FILE
# =========================================================

print("\n[5] HAM10000 METADATA")

if METADATA_FILE.exists():

    print("Metadata file found:")
    print(METADATA_FILE)

    try:

        df = pd.read_csv(METADATA_FILE)

        print("\nMetadata shape:")
        print(df.shape)

        print("\nMetadata columns:")
        print(df.columns.tolist())

        # -------------------------------------------------
        # Missing values
        # -------------------------------------------------

        print("\nMissing values:")
        print(df.isna().sum())

        # -------------------------------------------------
        # Diagnosis distribution
        # -------------------------------------------------

        if "dx" in df.columns:

            print("\nDiagnosis distribution:")
            print(df["dx"].value_counts())

        # -------------------------------------------------
        # Image IDs
        # -------------------------------------------------

        if "image_id" in df.columns:

            print("\nImage ID information:")

            print(
                "Unique image IDs:",
                df["image_id"].nunique()
            )

            print(
                "Duplicate image IDs:",
                df["image_id"].duplicated().sum()
            )

        # -------------------------------------------------
        # Lesion IDs
        # -------------------------------------------------

        if "lesion_id" in df.columns:

            print("\nLesion ID information:")

            print(
                "Unique lesion IDs:",
                df["lesion_id"].nunique()
            )

            print("\nImages per lesion:")
            print(
                df["lesion_id"]
                .value_counts()
                .describe()
            )

    except Exception as e:

        print("\nERROR READING METADATA:")
        print(e)

else:

    print("Metadata file NOT FOUND:")
    print(METADATA_FILE)


# =========================================================
# 6. SAMPLE IMAGE QUALITY CHECK
# =========================================================

print("\n[6] SAMPLE IMAGE QUALITY CHECK")

sample_files = ham_images[:100]

sizes = []
bad_images = []

for image_path in sample_files:

    try:

        with Image.open(image_path) as img:

            sizes.append(img.size)

    except Exception as e:

        bad_images.append(
            (str(image_path), str(e))
        )


print("Images checked:", len(sample_files))
print("Unreadable images:", len(bad_images))


# =========================================================
# 7. SAMPLE IMAGE DIMENSIONS
# =========================================================

if sizes:

    print("\nFirst 20 image dimensions:")

    for size in sizes[:20]:

        print(size)


# =========================================================
# 8. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("FINAL INVENTORY SUMMARY")
print("=" * 75)

print("HAM10000 images       :", len(ham_images))
print("Segmentation masks    :", len(segmentation_images))
print("ISIC2018 test images  :", len(isic_test_images))

print("\nInventory complete.")
print("=" * 75)