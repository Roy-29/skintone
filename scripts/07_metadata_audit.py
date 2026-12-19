from pathlib import Path
import re
import pandas as pd


# =========================================================
# PATHS
# =========================================================

DATASET_ROOT = Path(r"D:\dataverse_files")

METADATA_FILE = DATASET_ROOT / "HAM10000_metadata"

REPORT_DIR = Path(r"D:\SkinLesionResearch\reports")
REPORT_DIR.mkdir(exist_ok=True)


# =========================================================
# LOAD DATA
# =========================================================

print("=" * 75)
print("HAM10000 METADATA AUDIT")
print("=" * 75)

df = pd.read_csv(METADATA_FILE)

print("\nMetadata records:", len(df))
print("Columns:", df.columns.tolist())


# =========================================================
# 1. BASIC STRUCTURE
# =========================================================

print("\n" + "-" * 75)
print("[1] BASIC STRUCTURE")
print("-" * 75)

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nData types:")
print(df.dtypes)


# =========================================================
# 2. MISSING VALUES
# =========================================================

print("\n" + "-" * 75)
print("[2] MISSING VALUES")
print("-" * 75)

missing = df.isna().sum()

print(missing)


# Save missing-value summary
missing_df = pd.DataFrame({
    "column": missing.index,
    "missing_count": missing.values,
    "missing_percentage": (
        missing.values / len(df) * 100
    )
})

missing_df["missing_percentage"] = (
    missing_df["missing_percentage"]
    .round(4)
)

missing_df.to_csv(
    REPORT_DIR / "metadata_missing_values.csv",
    index=False
)


# =========================================================
# 3. IMAGE ID CHECK
# =========================================================

print("\n" + "-" * 75)
print("[3] IMAGE ID CHECK")
print("-" * 75)

duplicate_image_ids = (
    df["image_id"].duplicated().sum()
)

print(
    "Duplicate image IDs:",
    duplicate_image_ids
)

# Expected HAM10000 format: ISIC_ followed by 7 digits
image_id_pattern = re.compile(
    r"^ISIC_\d{7}$"
)

invalid_image_ids = df[
    ~df["image_id"]
    .astype(str)
    .str.match(image_id_pattern)
]

print(
    "Image IDs not matching expected format:",
    len(invalid_image_ids)
)

if not invalid_image_ids.empty:

    invalid_image_ids[
        ["image_id"]
    ].to_csv(
        REPORT_DIR /
        "invalid_image_ids.csv",
        index=False
    )


# =========================================================
# 4. LESION + IMAGE PAIR DUPLICATES
# =========================================================

print("\n" + "-" * 75)
print("[4] LESION / IMAGE PAIR CHECK")
print("-" * 75)

pair_duplicates = df[
    df.duplicated(
        subset=["lesion_id", "image_id"],
        keep=False
    )
]

print(
    "Duplicate lesion-image pairs:",
    len(pair_duplicates)
)

if not pair_duplicates.empty:

    pair_duplicates.to_csv(
        REPORT_DIR /
        "duplicate_lesion_image_pairs.csv",
        index=False
    )


# =========================================================
# 5. DIAGNOSIS
# =========================================================

print("\n" + "-" * 75)
print("[5] DIAGNOSIS (dx)")
print("-" * 75)

print(
    df["dx"]
    .value_counts()
    .to_string()
)

print(
    "\nUnique diagnosis values:",
    df["dx"].nunique()
)

dx_report = (
    df["dx"]
    .value_counts()
    .rename_axis("dx")
    .reset_index(name="count")
)

dx_report["percentage"] = (
    dx_report["count"]
    / len(df)
    * 100
).round(4)

dx_report.to_csv(
    REPORT_DIR /
    "diagnosis_distribution.csv",
    index=False
)


# =========================================================
# 6. DIAGNOSIS PER LESION
# =========================================================

print("\n" + "-" * 75)
print("[6] DIAGNOSIS CONSISTENCY PER LESION")
print("-" * 75)

lesion_dx_counts = (
    df.groupby("lesion_id")["dx"]
    .nunique()
)

inconsistent_lesions = lesion_dx_counts[
    lesion_dx_counts > 1
]

print(
    "Lesions with multiple diagnosis values:",
    len(inconsistent_lesions)
)

if not inconsistent_lesions.empty:

    inconsistent_df = df[
        df["lesion_id"]
        .isin(inconsistent_lesions.index)
    ]

    inconsistent_df.to_csv(
        REPORT_DIR /
        "metadata_lesion_dx_conflicts.csv",
        index=False
    )


# =========================================================
# 7. DX TYPE
# =========================================================

print("\n" + "-" * 75)
print("[7] DIAGNOSIS TYPE (dx_type)")
print("-" * 75)

print(
    df["dx_type"]
    .value_counts(dropna=False)
    .to_string()
)


# =========================================================
# 8. AGE
# =========================================================

print("\n" + "-" * 75)
print("[8] AGE AUDIT")
print("-" * 75)

print("Missing age:", df["age"].isna().sum())

print(
    "\nAge statistics:"
)

print(
    df["age"]
    .describe()
    .to_string()
)

print(
    "\nLowest 20 ages:"
)

print(
    sorted(
        df["age"]
        .dropna()
        .unique()
    )[:20]
)

print(
    "\nHighest 20 ages:"
)

print(
    sorted(
        df["age"]
        .dropna()
        .unique()
    )[-20:]
)


# =========================================================
# 9. SEX
# =========================================================

print("\n" + "-" * 75)
print("[9] SEX")
print("-" * 75)

print(
    df["sex"]
    .value_counts(dropna=False)
    .to_string()
)


# =========================================================
# 10. LOCALIZATION
# =========================================================

print("\n" + "-" * 75)
print("[10] LOCALIZATION")
print("-" * 75)

print(
    "Unique localization values:",
    df["localization"].nunique()
)

print(
    df["localization"]
    .value_counts(dropna=False)
    .to_string()
)

localization_report = (
    df["localization"]
    .value_counts(dropna=False)
    .rename_axis("localization")
    .reset_index(name="count")
)

localization_report.to_csv(
    REPORT_DIR /
    "localization_distribution.csv",
    index=False
)


# =========================================================
# 11. DATASET FIELD
# =========================================================

print("\n" + "-" * 75)
print("[11] DATASET FIELD")
print("-" * 75)

print(
    df["dataset"]
    .value_counts(dropna=False)
    .to_string()
)


# =========================================================
# 12. LESION SIZE
# =========================================================

print("\n" + "-" * 75)
print("[12] IMAGES PER LESION")
print("-" * 75)

images_per_lesion = (
    df["lesion_id"]
    .value_counts()
)

print(
    images_per_lesion
    .describe()
    .to_string()
)

print(
    "\nLesions with more than one image:",
    (images_per_lesion > 1).sum()
)

print(
    "Maximum images for one lesion:",
    images_per_lesion.max()
)


# =========================================================
# 13. CATEGORY CROSS-CHECK
# =========================================================

print("\n" + "-" * 75)
print("[13] DX × DX_TYPE")
print("-" * 75)

dx_type_table = pd.crosstab(
    df["dx"],
    df["dx_type"]
)

print(dx_type_table.to_string())

dx_type_table.to_csv(
    REPORT_DIR /
    "dx_by_dx_type.csv"
)


# =========================================================
# 14. SEX × DX
# =========================================================

print("\n" + "-" * 75)
print("[14] SEX × DX")
print("-" * 75)

sex_dx_table = pd.crosstab(
    df["sex"],
    df["dx"]
)

print(sex_dx_table.to_string())

sex_dx_table.to_csv(
    REPORT_DIR /
    "sex_by_dx.csv"
)


# =========================================================
# 15. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("METADATA AUDIT SUMMARY")
print("=" * 75)

print(
    "Total records:",
    len(df)
)

print(
    "Missing age:",
    df["age"].isna().sum()
)

print(
    "Duplicate image IDs:",
    duplicate_image_ids
)

print(
    "Invalid image ID format:",
    len(invalid_image_ids)
)

print(
    "Duplicate lesion-image pairs:",
    len(pair_duplicates)
)

print(
    "Unique diagnoses:",
    df["dx"].nunique()
)

print(
    "Lesion diagnosis conflicts:",
    len(inconsistent_lesions)
)

print(
    "Unique localization values:",
    df["localization"].nunique()
)

print(
    "Unique lesions:",
    df["lesion_id"].nunique()
)

print(
    "Multi-image lesions:",
    (images_per_lesion > 1).sum()
)

print("\nReports saved to:")
print(REPORT_DIR)

print("\nMetadata audit complete.")

print("=" * 75)