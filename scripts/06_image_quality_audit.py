from pathlib import Path
from collections import Counter

import pandas as pd
from PIL import Image
from tqdm import tqdm


# =========================================================
# PATHS
# =========================================================

DATASET_ROOT = Path(r"D:\dataverse_files")

HAM_PART_1 = DATASET_ROOT / "HAM10000_images_part_1"
HAM_PART_2 = DATASET_ROOT / "HAM10000_images_part_2"

REPORT_DIR = Path(r"D:\SkinLesionResearch\reports")
REPORT_DIR.mkdir(exist_ok=True)


# =========================================================
# SETTINGS
# =========================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
}

# Flag unusually small files for inspection.
MIN_FILE_SIZE_KB = 10

# Flag unusual dimensions.
MIN_DIMENSION = 100


# =========================================================
# HELPER
# =========================================================

def get_image_files(folder):
    return sorted(
        [
            p
            for p in folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )


# =========================================================
# HEADER
# =========================================================

print("=" * 75)
print("HAM10000 FULL IMAGE QUALITY AUDIT")
print("=" * 75)


# =========================================================
# 1. FIND ALL IMAGES
# =========================================================

print("\n[1] INDEXING HAM10000 IMAGES")

image_files = (
    get_image_files(HAM_PART_1)
    + get_image_files(HAM_PART_2)
)

print("Total images:", len(image_files))


# =========================================================
# 2. INITIAL COUNTERS
# =========================================================

records = []

unreadable = []
tiny_files = []
small_dimensions = []
non_rgb = []
unexpected_modes = []

dimension_counter = Counter()
format_counter = Counter()


# =========================================================
# 3. CHECK EVERY IMAGE
# =========================================================

print("\n[2] CHECKING ALL IMAGES")

for image_path in tqdm(
    image_files,
    desc="Quality audit"
):

    file_size_kb = (
        image_path.stat().st_size / 1024
    )

    if file_size_kb < MIN_FILE_SIZE_KB:
        tiny_files.append(
            {
                "image_id": image_path.stem,
                "file": str(image_path),
                "size_kb": file_size_kb,
            }
        )

    try:

        with Image.open(image_path) as img:

            # Force actual pixel decoding.
            img.load()

            width, height = img.size
            mode = img.mode
            image_format = img.format

            dimension_counter[
                (width, height)
            ] += 1

            format_counter[
                image_format
            ] += 1

            if width < MIN_DIMENSION or height < MIN_DIMENSION:

                small_dimensions.append(
                    {
                        "image_id": image_path.stem,
                        "file": str(image_path),
                        "width": width,
                        "height": height,
                    }
                )

            if mode != "RGB":

                non_rgb.append(
                    {
                        "image_id": image_path.stem,
                        "file": str(image_path),
                        "mode": mode,
                    }
                )

            if mode not in {
                "RGB",
                "L",
                "RGBA",
            }:

                unexpected_modes.append(
                    {
                        "image_id": image_path.stem,
                        "file": str(image_path),
                        "mode": mode,
                    }
                )

            records.append(
                {
                    "image_id": image_path.stem,
                    "file": str(image_path),
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "format": image_format,
                    "file_size_kb": round(
                        file_size_kb,
                        2
                    ),
                }
            )

    except Exception as e:

        unreadable.append(
            {
                "image_id": image_path.stem,
                "file": str(image_path),
                "error": str(e),
            }
        )


# =========================================================
# 4. SAVE MASTER QUALITY REPORT
# =========================================================

quality_df = pd.DataFrame(records)

quality_file = (
    REPORT_DIR /
    "full_image_quality_report.csv"
)

quality_df.to_csv(
    quality_file,
    index=False
)


# =========================================================
# 5. SAVE PROBLEM REPORTS
# =========================================================

if unreadable:

    pd.DataFrame(unreadable).to_csv(
        REPORT_DIR /
        "unreadable_images.csv",
        index=False
    )

if tiny_files:

    pd.DataFrame(tiny_files).to_csv(
        REPORT_DIR /
        "tiny_file_images.csv",
        index=False
    )

if small_dimensions:

    pd.DataFrame(small_dimensions).to_csv(
        REPORT_DIR /
        "small_dimension_images.csv",
        index=False
    )

if non_rgb:

    pd.DataFrame(non_rgb).to_csv(
        REPORT_DIR /
        "non_rgb_images.csv",
        index=False
    )

if unexpected_modes:

    pd.DataFrame(unexpected_modes).to_csv(
        REPORT_DIR /
        "unexpected_image_modes.csv",
        index=False
    )


# =========================================================
# 6. SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("IMAGE QUALITY AUDIT SUMMARY")
print("=" * 75)

print("Total image files:", len(image_files))
print("Successfully decoded:", len(records))
print("Unreadable:", len(unreadable))

print(
    "Files below "
    f"{MIN_FILE_SIZE_KB} KB:",
    len(tiny_files)
)

print(
    f"Images with width/height < {MIN_DIMENSION}:",
    len(small_dimensions)
)

print(
    "Non-RGB images:",
    len(non_rgb)
)

print(
    "Unexpected image modes:",
    len(unexpected_modes)
)


# =========================================================
# 7. FORMAT DISTRIBUTION
# =========================================================

print("\n[3] IMAGE FORMAT DISTRIBUTION")

for fmt, count in format_counter.items():
    print(f"{fmt}: {count}")


# =========================================================
# 8. TOP DIMENSIONS
# =========================================================

print("\n[4] MOST COMMON IMAGE DIMENSIONS")

for (width, height), count in dimension_counter.most_common(20):

    print(
        f"{width} x {height}: {count}"
    )


# =========================================================
# 9. FILE SIZE SUMMARY
# =========================================================

if not quality_df.empty:

    print("\n[5] FILE SIZE SUMMARY")

    print(
        quality_df["file_size_kb"]
        .describe()
        .to_string()
    )


# =========================================================
# 10. REPORT LOCATION
# =========================================================

print("\nReports saved to:")
print(REPORT_DIR)

print("\nMaster report:")
print(quality_file)

print("\n" + "=" * 75)
print("QUALITY AUDIT COMPLETE")
print("=" * 75)