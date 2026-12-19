from pathlib import Path
import pandas as pd

DATASET_ROOT = Path(r"D:\dataverse_files")

METADATA_FILE = DATASET_ROOT / "HAM10000_metadata"

DUPLICATE_FILE = Path(
    r"D:\SkinLesionResearch\reports\exact_duplicate_images.csv"
)

# ---------------------------------------------------------
# Load files
# ---------------------------------------------------------

df = pd.read_csv(METADATA_FILE)
duplicates = pd.read_csv(DUPLICATE_FILE)

duplicate_ids = duplicates["image_id"].astype(str).tolist()

result = df[
    df["image_id"].astype(str).isin(duplicate_ids)
].copy()

# Sort by lesion and image ID
result = result.sort_values(
    ["lesion_id", "image_id"]
)

print("=" * 75)
print("EXACT DUPLICATE RESOLUTION")
print("=" * 75)

print("\nDuplicate image records:\n")

print(
    result[
        [
            "lesion_id",
            "image_id",
            "dx",
            "dx_type",
            "age",
            "sex",
            "localization",
            "dataset",
        ]
    ].to_string(index=False)
)

print("\n" + "-" * 75)

# ---------------------------------------------------------
# Compare each duplicate pair
# ---------------------------------------------------------

for sha256, group in duplicates.groupby("sha256"):

    ids = group["image_id"].astype(str).tolist()

    print("\nDuplicate group:")
    print("SHA256:", sha256)

    for image_id in ids:

        row = df[
            df["image_id"].astype(str) == image_id
        ]

        if len(row) == 1:

            r = row.iloc[0]

            print(
                f"  {image_id}"
                f" | lesion_id={r['lesion_id']}"
                f" | dx={r['dx']}"
                f" | dx_type={r['dx_type']}"
                f" | age={r['age']}"
                f" | sex={r['sex']}"
                f" | localization={r['localization']}"
            )

print("\n" + "=" * 75)
print("CHECK COMPLETE")
print("=" * 75)