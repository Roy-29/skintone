from pathlib import Path
import pandas as pd


# =========================================================
# PATHS
# =========================================================

DATASET_ROOT = Path(r"D:\dataverse_files")

METADATA_FILE = DATASET_ROOT / "HAM10000_metadata"

CANDIDATE_FILE = Path(
    r"D:\SkinLesionResearch\reports\near_duplicate_candidates.csv"
)

REPORT_DIR = Path(r"D:\SkinLesionResearch\reports")
REPORT_DIR.mkdir(exist_ok=True)


# =========================================================
# LOAD DATA
# =========================================================

print("=" * 75)
print("NEAR-DUPLICATE METADATA REVIEW")
print("=" * 75)

metadata = pd.read_csv(METADATA_FILE)
candidates = pd.read_csv(CANDIDATE_FILE)

print("\nMetadata records:", len(metadata))
print("Near-duplicate candidate pairs:", len(candidates))


# =========================================================
# PREPARE METADATA
# =========================================================

metadata["image_id"] = metadata["image_id"].astype(str)


# Metadata for image A
meta_a = metadata[
    [
        "image_id",
        "lesion_id",
        "dx",
        "dx_type",
        "age",
        "sex",
        "localization",
    ]
].copy()

meta_a = meta_a.rename(
    columns={
        "image_id": "image_id_A",
        "lesion_id": "lesion_id_A",
        "dx": "dx_A",
        "dx_type": "dx_type_A",
        "age": "age_A",
        "sex": "sex_A",
        "localization": "localization_A",
    }
)


# Metadata for image B
meta_b = metadata[
    [
        "image_id",
        "lesion_id",
        "dx",
        "dx_type",
        "age",
        "sex",
        "localization",
    ]
].copy()

meta_b = meta_b.rename(
    columns={
        "image_id": "image_id_B",
        "lesion_id": "lesion_id_B",
        "dx": "dx_B",
        "dx_type": "dx_type_B",
        "age": "age_B",
        "sex": "sex_B",
        "localization": "localization_B",
    }
)


# =========================================================
# MERGE METADATA
# =========================================================

review = candidates.merge(
    meta_a,
    on="image_id_A",
    how="left"
)

review = review.merge(
    meta_b,
    on="image_id_B",
    how="left"
)


# =========================================================
# RELATIONSHIP FLAGS
# =========================================================

review["same_lesion"] = (
    review["lesion_id_A"]
    == review["lesion_id_B"]
)

review["same_dx"] = (
    review["dx_A"]
    == review["dx_B"]
)

review["same_localization"] = (
    review["localization_A"]
    == review["localization_B"]
)

review["same_sex"] = (
    review["sex_A"]
    == review["sex_B"]
)

review["distance"] = review["phash_distance"]


# =========================================================
# SUMMARY
# =========================================================

print("\n" + "-" * 75)
print("RELATIONSHIP SUMMARY")
print("-" * 75)

same_lesion_count = int(
    review["same_lesion"].sum()
)

different_lesion_count = int(
    (~review["same_lesion"]).sum()
)

print(
    "Same lesion candidates:",
    same_lesion_count
)

print(
    "Different lesion candidates:",
    different_lesion_count
)

print(
    "Same diagnosis candidates:",
    int(review["same_dx"].sum())
)

print(
    "Different diagnosis candidates:",
    int((~review["same_dx"]).sum())
)


# =========================================================
# DISTANCE DISTRIBUTION
# =========================================================

print("\n" + "-" * 75)
print("PHASH DISTANCE DISTRIBUTION")
print("-" * 75)

print(
    review["phash_distance"]
    .value_counts()
    .sort_index()
    .to_string()
)


# =========================================================
# SAME-LESION CANDIDATES
# =========================================================

same_lesion = (
    review[
        review["same_lesion"]
    ]
    .sort_values(
        "phash_distance"
    )
)

same_lesion_file = (
    REPORT_DIR /
    "near_duplicates_same_lesion.csv"
)

same_lesion.to_csv(
    same_lesion_file,
    index=False
)


# =========================================================
# CROSS-LESION HIGH-SIMILARITY CANDIDATES
# =========================================================

cross_lesion_high = (
    review[
        (~review["same_lesion"])
        &
        (review["phash_distance"] <= 4)
    ]
    .sort_values(
        "phash_distance"
    )
)

cross_lesion_file = (
    REPORT_DIR /
    "near_duplicates_cross_lesion_high_similarity.csv"
)

cross_lesion_high.to_csv(
    cross_lesion_file,
    index=False
)


# =========================================================
# ALL REVIEW DATA
# =========================================================

all_review_file = (
    REPORT_DIR /
    "near_duplicate_metadata_review.csv"
)

review.to_csv(
    all_review_file,
    index=False
)


# =========================================================
# SHOW TOP SAME-LESION CASES
# =========================================================

print("\n" + "-" * 75)
print("TOP SAME-LESION CANDIDATES")
print("-" * 75)

if not same_lesion.empty:

    print(
        same_lesion[
            [
                "image_id_A",
                "image_id_B",
                "lesion_id_A",
                "dx_A",
                "phash_distance",
            ]
        ]
        .head(30)
        .to_string(index=False)
    )

else:

    print(
        "No same-lesion candidates found."
    )


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("REVIEW COMPLETE")
print("=" * 75)

print(
    "Total candidate pairs:",
    len(review)
)

print(
    "Same-lesion candidates:",
    len(same_lesion)
)

print(
    "Cross-lesion candidates with pHash <= 4:",
    len(cross_lesion_high)
)

print("\nReports saved:")

print(same_lesion_file)
print(cross_lesion_file)
print(all_review_file)

print("=" * 75)