from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# CONFIG
# ============================================================

ROOT = Path(r"D:\SkinLesionResearch\data_skin_tone\DDI")
META_PATH = ROOT / "ddi_metadata.csv"
REPORT_DIR = Path(r"D:\SkinLesionResearch\reports\DDI")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("DDI DATASET AUDIT")
print("=" * 70)

df = pd.read_csv(META_PATH)

print(f"\nMetadata shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# ============================================================
# CLEAN COLUMNS
# ============================================================

df["DDI_file"] = df["DDI_file"].astype(str).str.strip()
df["skin_tone"] = df["skin_tone"].astype(str).str.strip()

# Boolean cleanup
df["malignant"] = (
    df["malignant"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "true": True,
        "false": False,
        "1": True,
        "0": False
    })
)

# ============================================================
# FIND ALL PNGS
# ============================================================

images = list(ROOT.rglob("*.png"))
image_names = {p.name for p in images}

df["image_exists"] = df["DDI_file"].isin(image_names)

missing_images = df.loc[~df["image_exists"]].copy()

print("\n" + "=" * 70)
print("IMAGE MATCHING")
print("=" * 70)

print(f"Metadata rows : {len(df)}")
print(f"PNG images    : {len(images)}")
print(f"Matched       : {df['image_exists'].sum()}")
print(f"Missing       : {len(missing_images)}")

if len(missing_images):
    print("\nMissing files:")
    print(missing_images["DDI_file"].to_string(index=False))

# ============================================================
# DUPLICATE CHECKS
# ============================================================

print("\n" + "=" * 70)
print("DUPLICATES")
print("=" * 70)

print("Duplicate DDI_file rows:")
print(df["DDI_file"].duplicated().sum())

print("Duplicate DDI_ID rows:")
print(df["DDI_ID"].duplicated().sum())

# ============================================================
# SKIN TONE DISTRIBUTION
# ============================================================

tone_counts = (
    df["skin_tone"]
    .value_counts(dropna=False)
    .rename_axis("skin_tone")
    .reset_index(name="count")
)

tone_counts["percentage"] = (
    tone_counts["count"] / len(df) * 100
)

print("\n" + "=" * 70)
print("SKIN TONE DISTRIBUTION")
print("=" * 70)
print(tone_counts.to_string(index=False))

# ============================================================
# MALIGNANCY DISTRIBUTION
# ============================================================

mal_counts = (
    df["malignant"]
    .value_counts(dropna=False)
    .rename_axis("malignant")
    .reset_index(name="count")
)

mal_counts["percentage"] = (
    mal_counts["count"] / len(df) * 100
)

print("\n" + "=" * 70)
print("MALIGNANCY DISTRIBUTION")
print("=" * 70)
print(mal_counts.to_string(index=False))

# ============================================================
# MALIGNANCY BY SKIN TONE
# ============================================================

tone_malignancy = pd.crosstab(
    df["skin_tone"],
    df["malignant"],
    margins=True
)

print("\n" + "=" * 70)
print("MALIGNANCY BY SKIN TONE")
print("=" * 70)
print(tone_malignancy)

# Rates by tone
tone_malignancy_rate = (
    df.groupby("skin_tone")["malignant"]
    .agg(
        images="count",
        malignant_count="sum",
        malignant_rate="mean"
    )
    .reset_index()
)

tone_malignancy_rate["malignant_rate_percent"] = (
    tone_malignancy_rate["malignant_rate"] * 100
)

print("\nMalignancy rate by skin tone:")
print(tone_malignancy_rate.to_string(index=False))

# ============================================================
# DISEASE DISTRIBUTION
# ============================================================

disease_counts = (
    df["disease"]
    .value_counts(dropna=False)
    .rename_axis("disease")
    .reset_index(name="count")
)

disease_counts["percentage"] = (
    disease_counts["count"] / len(df) * 100
)

print("\n" + "=" * 70)
print("DISEASE DISTRIBUTION")
print("=" * 70)
print(disease_counts.to_string(index=False))

# ============================================================
# DISEASE BY SKIN TONE
# ============================================================

disease_by_tone = pd.crosstab(
    df["disease"],
    df["skin_tone"]
)

print("\n" + "=" * 70)
print("DISEASE BY SKIN TONE")
print("=" * 70)
print(disease_by_tone.to_string())

# ============================================================
# MALIGNANT DISEASES
# ============================================================

malignant_diseases = (
    df[df["malignant"] == True]["disease"]
    .value_counts()
    .rename_axis("disease")
    .reset_index(name="count")
)

print("\n" + "=" * 70)
print("MALIGNANT DISEASES")
print("=" * 70)
print(malignant_diseases.to_string(index=False))

# ============================================================
# DISEASE LABELS RELEVANT TO HAM CLASSES
# ============================================================

keywords = [
    "melanoma",
    "nev",
    "basal",
    "squamous",
    "seborrheic",
    "actinic",
    "dermatofibroma",
    "vascular",
    "hemangioma",
    "angioma"
]

mask = df["disease"].str.lower().apply(
    lambda x: any(k in x for k in keywords)
)

relevant_labels = (
    df.loc[mask, "disease"]
    .value_counts()
    .rename_axis("disease")
    .reset_index(name="count")
)

print("\n" + "=" * 70)
print("POTENTIALLY RELEVANT DISEASE LABELS")
print("=" * 70)

if len(relevant_labels):
    print(relevant_labels.to_string(index=False))
else:
    print("No matching labels found.")

# ============================================================
# DISEASE x SKIN TONE x MALIGNANCY
# ============================================================

triple = (
    df.groupby(["skin_tone", "malignant", "disease"])
    .size()
    .reset_index(name="count")
    .sort_values(
        ["skin_tone", "malignant", "count"],
        ascending=[True, True, False]
    )
)

# ============================================================
# SAVE REPORTS
# ============================================================

tone_counts.to_csv(
    REPORT_DIR / "ddi_skin_tone_distribution.csv",
    index=False
)

mal_counts.to_csv(
    REPORT_DIR / "ddi_malignancy_distribution.csv",
    index=False
)

tone_malignancy_rate.to_csv(
    REPORT_DIR / "ddi_malignancy_by_skin_tone.csv",
    index=False
)

disease_counts.to_csv(
    REPORT_DIR / "ddi_disease_distribution.csv",
    index=False
)

disease_by_tone.to_csv(
    REPORT_DIR / "ddi_disease_by_skin_tone.csv"
)

malignant_diseases.to_csv(
    REPORT_DIR / "ddi_malignant_diseases.csv",
    index=False
)

relevant_labels.to_csv(
    REPORT_DIR / "ddi_ham_relevant_labels.csv",
    index=False
)

triple.to_csv(
    REPORT_DIR / "ddi_disease_skin_tone_malignancy.csv",
    index=False
)

df.to_csv(
    REPORT_DIR / "ddi_audited_metadata.csv",
    index=False
)

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print(f"Total metadata rows       : {len(df)}")
print(f"Total PNG images          : {len(images)}")
print(f"Missing images            : {len(missing_images)}")
print(f"Duplicate filenames       : {df['DDI_file'].duplicated().sum()}")
print(f"Duplicate DDI_IDs         : {df['DDI_ID'].duplicated().sum()}")
print(f"Skin-tone groups          : {df['skin_tone'].nunique()}")
print(f"Disease categories        : {df['disease'].nunique()}")
print(f"Malignant images          : {(df['malignant'] == True).sum()}")
print(f"Non-malignant images      : {(df['malignant'] == False).sum()}")

print("\nReports written to:")
print(REPORT_DIR)

print("\nAUDIT COMPLETE.")