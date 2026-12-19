from pathlib import Path
import hashlib
import pandas as pd


# =========================================================
# PATHS
# =========================================================

BCN_ROOT = Path(
    r"D:\SkinLesionResearch\data_external\BCN20000"
)

BCN_IMAGE_DIR = (
    BCN_ROOT / "bcn_20k_train"
)

BCN_CSV = (
    BCN_ROOT / "bcn_20k_train.csv"
)

HAM_PART_1 = Path(
    r"D:\dataverse_files\HAM10000_images_part_1"
)

HAM_PART_2 = Path(
    r"D:\dataverse_files\HAM10000_images_part_2"
)

SPLIT_DIR = Path(
    r"D:\SkinLesionResearch\splits"
)

REPORT_DIR = Path(
    r"D:\SkinLesionResearch\reports"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_CSV = (
    SPLIT_DIR /
    "bcn_external_eval_7class.csv"
)

OUTPUT_MAPPING_CSV = (
    REPORT_DIR /
    "bcn_label_mapping.csv"
)

OUTPUT_DUPLICATE_CSV = (
    REPORT_DIR /
    "bcn_duplicate_audit.csv"
)

OUTPUT_OVERLAP_CSV = (
    REPORT_DIR /
    "bcn_ham_exact_overlap.csv"
)

OUTPUT_SUMMARY = (
    REPORT_DIR /
    "bcn_external_preparation_summary.txt"
)


# =========================================================
# CONFIG
# =========================================================

LABEL_MAPPING = {
    "NV": "nv",
    "MEL": "mel",
    "BCC": "bcc",
    "BKL": "bkl",
    "AK": "akiec",
    "DF": "df",
    "VASC": "vasc"
}

EXCLUDED_LABELS = {
    "SCC"
}

FINAL_CLASSES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc"
]


# =========================================================
# HEADER
# =========================================================

print("=" * 80)
print("BCN20000 EXTERNAL 7-CLASS PREPARATION")
print("=" * 80)


# =========================================================
# CHECK PATHS
# =========================================================

required_paths = [
    BCN_IMAGE_DIR,
    BCN_CSV,
    HAM_PART_1,
    HAM_PART_2
]

for path in required_paths:

    if not path.exists():

        raise FileNotFoundError(
            f"Required path not found:\n{path}"
        )


# =========================================================
# LOAD BCN METADATA
# =========================================================

print(
    "\n[1] Loading BCN metadata..."
)

df = pd.read_csv(
    BCN_CSV
)

print(
    "Rows:",
    len(df)
)

print(
    "Columns:",
    list(df.columns)
)


# =========================================================
# REQUIRED COLUMNS
# =========================================================

required_columns = [
    "bcn_filename",
    "diagnosis",
    "lesion_id"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        "Missing required columns: "
        + str(missing_columns)
    )


# =========================================================
# NORMALIZE FILENAMES
# =========================================================

print(
    "\n[2] Checking image files..."
)


def normalize_filename(value):

    value = str(value).strip()

    return Path(
        value
    ).name


df["bcn_filename"] = (
    df["bcn_filename"]
    .map(normalize_filename)
)


# =========================================================
# VERIFY IMAGE EXISTENCE
# =========================================================

df["image_path"] = (
    df["bcn_filename"]
    .apply(
        lambda x:
        BCN_IMAGE_DIR / x
    )
)

missing_images = df[
    ~df["image_path"].apply(
        lambda x: x.exists()
    )
].copy()


print(
    "Missing image files:",
    len(missing_images)
)


if len(missing_images) > 0:

    missing_images[
        [
            "bcn_filename",
            "diagnosis",
            "lesion_id"
        ]
    ].to_csv(
        REPORT_DIR /
        "bcn_missing_images.csv",
        index=False
    )


    raise RuntimeError(
        "Some BCN metadata rows have no image file."
    )


# =========================================================
# ORIGINAL LABEL DISTRIBUTION
# =========================================================

print(
    "\n[3] Original diagnosis distribution:"
)

original_distribution = (
    df["diagnosis"]
    .astype(str)
    .value_counts()
)

print(
    original_distribution.to_string()
)


# =========================================================
# LABEL MAPPING TABLE
# =========================================================

mapping_rows = [

    {
        "bcn_label": "NV",
        "mapped_label": "nv",
        "action": "include"
    },

    {
        "bcn_label": "MEL",
        "mapped_label": "mel",
        "action": "include"
    },

    {
        "bcn_label": "BCC",
        "mapped_label": "bcc",
        "action": "include"
    },

    {
        "bcn_label": "BKL",
        "mapped_label": "bkl",
        "action": "include"
    },

    {
        "bcn_label": "AK",
        "mapped_label": "akiec",
        "action": "include - harmonized"
    },

    {
        "bcn_label": "DF",
        "mapped_label": "df",
        "action": "include"
    },

    {
        "bcn_label": "VASC",
        "mapped_label": "vasc",
        "action": "include"
    },

    {
        "bcn_label": "SCC",
        "mapped_label": "",
        "action": "exclude - no HAM10000 7-class equivalent"
    }
]

pd.DataFrame(
    mapping_rows
).to_csv(
    OUTPUT_MAPPING_CSV,
    index=False
)


# =========================================================
# LABEL CLEANING
# =========================================================

df["diagnosis"] = (
    df["diagnosis"]
    .astype(str)
    .str.strip()
    .str.upper()
)


# =========================================================
# EXCLUDE SCC
# =========================================================

print(
    "\n[4] Excluding unsupported labels..."
)

scc_count = (
    df["diagnosis"]
    .isin(EXCLUDED_LABELS)
    .sum()
)

print(
    "SCC excluded:",
    scc_count
)


df = df[
    ~df["diagnosis"].isin(
        EXCLUDED_LABELS
    )
].copy()


# =========================================================
# MAP LABELS
# =========================================================

df["mapped_label"] = (
    df["diagnosis"]
    .map(LABEL_MAPPING)
)


unmapped = df[
    df["mapped_label"].isna()
].copy()


if len(unmapped) > 0:

    print(
        "\nWARNING: Unmapped labels found:"
    )

    print(
        unmapped[
            "diagnosis"
        ].value_counts()
    )

    raise ValueError(
        "Unmapped BCN labels detected."
    )


# =========================================================
# HASH FUNCTION
# =========================================================

def sha256_file(path):

    sha = hashlib.sha256()

    with open(
        path,
        "rb"
    ) as file:

        while True:

            chunk = file.read(
                1024 * 1024
            )

            if not chunk:
                break

            sha.update(
                chunk
            )

    return sha.hexdigest()


# =========================================================
# HASH BCN IMAGES
# =========================================================

print(
    "\n[5] Hashing BCN images..."
)

df["sha256"] = None

total = len(df)

for i, index in enumerate(
    df.index,
    start=1
):

    path = df.at[
        index,
        "image_path"
    ]

    df.at[
        index,
        "sha256"
    ] = sha256_file(
        path
    )

    if i % 1000 == 0:

        print(
            f"  {i}/{total}"
        )


# =========================================================
# BCN INTERNAL EXACT DUPLICATES
# =========================================================

print(
    "\n[6] Handling BCN exact duplicates..."
)


duplicate_groups = (
    df.groupby(
        "sha256"
    )
    .filter(
        lambda x: len(x) > 1
    )
    .sort_values(
        "sha256"
    )
)


duplicate_audit_rows = []


duplicate_hashes = (
    df["sha256"]
    .value_counts()
)

duplicate_hashes = (
    duplicate_hashes[
        duplicate_hashes > 1
    ]
)


print(
    "Duplicate hash groups:",
    len(duplicate_hashes)
)


conflicting_duplicate_hashes = []


for sha256, count in (
    duplicate_hashes.items()
):

    group = df[
        df["sha256"] == sha256
    ].sort_values(
        "bcn_filename"
    )

    labels = (
        group[
            "mapped_label"
        ]
        .unique()
        .tolist()
    )

    conflicting = (
        len(labels) > 1
    )


    if conflicting:

        conflicting_duplicate_hashes.append(
            sha256
        )


    for _, row in group.iterrows():

        duplicate_audit_rows.append({

            "sha256":
                sha256,

            "bcn_filename":
                row["bcn_filename"],

            "lesion_id":
                row["lesion_id"],

            "original_diagnosis":
                row["diagnosis"],

            "mapped_label":
                row["mapped_label"],

            "duplicate_group_size":
                count,

            "label_conflict":
                conflicting
        })


pd.DataFrame(
    duplicate_audit_rows
).to_csv(
    OUTPUT_DUPLICATE_CSV,
    index=False
)


print(
    "Conflicting duplicate groups:",
    len(
        conflicting_duplicate_hashes
    )
)


# =========================================================
# REMOVE DUPLICATES
# =========================================================

# Deterministic rule:
# keep lexicographically smallest filename
# for non-conflicting duplicate groups.
#
# Entire conflicting group is removed.

duplicate_remove_hashes = set(
    duplicate_hashes.index
)

keep_hashes = set()


for sha256 in duplicate_hashes.index:

    group = df[
        df["sha256"] == sha256
    ].sort_values(
        "bcn_filename"
    )

    labels = (
        group[
            "mapped_label"
        ]
        .unique()
        .tolist()
    )


    if len(labels) == 1:

        keep_hashes.add(
            sha256
        )


# Rows with no duplicate stay automatically
unique_rows = df[
    ~df["sha256"].isin(
        duplicate_remove_hashes
    )
].copy()


# One row retained from each valid duplicate group

retained_duplicate_rows = []


for sha256 in keep_hashes:

    group = df[
        df["sha256"] == sha256
    ].sort_values(
        "bcn_filename"
    )

    retained_duplicate_rows.append(
        group.iloc[0]
    )


if retained_duplicate_rows:

    retained_df = pd.DataFrame(
        retained_duplicate_rows
    )

    df = pd.concat(
        [
            unique_rows,
            retained_df
        ],
        ignore_index=True
    )


# Remove conflicting duplicate groups completely
if conflicting_duplicate_hashes:

    df = df[
        ~df["sha256"].isin(
            conflicting_duplicate_hashes
        )
    ].copy()


# =========================================================
# HAM10000 EXACT OVERLAP CHECK
# =========================================================

print(
    "\n[7] Checking exact overlap with HAM10000..."
)


ham_paths = []

for folder in [
    HAM_PART_1,
    HAM_PART_2
]:

    ham_paths.extend(
        folder.glob("*.jpg")
    )


print(
    "HAM10000 images:",
    len(ham_paths)
)


ham_hashes = set()

for i, path in enumerate(
    ham_paths,
    start=1
):

    ham_hashes.add(
        sha256_file(path)
    )

    if i % 1000 == 0:

        print(
            f"  HAM hashing: "
            f"{i}/{len(ham_paths)}"
        )


bcn_ham_overlap = (
    df[
        df["sha256"].isin(
            ham_hashes
        )
    ]
    .copy()
)


print(
    "\nExact BCN/HAM overlap:",
    len(bcn_ham_overlap)
)


if len(
    bcn_ham_overlap
) > 0:

    bcn_ham_overlap[
        [
            "bcn_filename",
            "diagnosis",
            "mapped_label",
            "lesion_id",
            "sha256"
        ]
    ].to_csv(
        OUTPUT_OVERLAP_CSV,
        index=False
    )


    # Remove overlap
    df = df[
        ~df["sha256"].isin(
            ham_hashes
        )
    ].copy()

else:

    pd.DataFrame(
        columns=[
            "bcn_filename",
            "diagnosis",
            "mapped_label",
            "lesion_id",
            "sha256"
        ]
    ).to_csv(
        OUTPUT_OVERLAP_CSV,
        index=False
    )


# =========================================================
# FINAL CHECK
# =========================================================

print(
    "\n[8] Final external dataset..."
)


# deterministic ordering
df = df.sort_values(
    "bcn_filename"
).reset_index(
    drop=True
)


# =========================================================
# CLASS DISTRIBUTION
# =========================================================

final_distribution = (
    df["mapped_label"]
    .value_counts()
    .reindex(
        FINAL_CLASSES,
        fill_value=0
    )
)


print(
    "\nFinal 7-class distribution:"
)

print(
    final_distribution.to_string()
)


# =========================================================
# LESION DUPLICATE CHECK
# =========================================================

duplicate_lesion_ids = (
    df["lesion_id"]
    .duplicated()
    .sum()
)


print(
    "\nRepeated lesion IDs:",
    duplicate_lesion_ids
)


# =========================================================
# SAVE FINAL CSV
# =========================================================

final_columns = [

    "bcn_filename",

    "age_approx",

    "anatom_site_general",

    "diagnosis",

    "mapped_label",

    "lesion_id",

    "capture_date",

    "sex",

    "split",

    "sha256"
]


df[
    final_columns
].to_csv(
    OUTPUT_CSV,
    index=False
)


# =========================================================
# SAVE CLASS DISTRIBUTION
# =========================================================

final_distribution_df = (
    final_distribution
    .rename("count")
    .reset_index()
    .rename(
        columns={
            "index":
                "mapped_label"
        }
    )
)

final_distribution_df[
    "percentage"
] = (
    final_distribution_df[
        "count"
    ]
    / len(df)
    * 100
)

final_distribution_df.to_csv(
    REPORT_DIR /
    "bcn_external_class_distribution.csv",
    index=False
)


# =========================================================
# SUMMARY
# =========================================================

with open(
    OUTPUT_SUMMARY,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "BCN20000 EXTERNAL EVALUATION PREPARATION\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )

    file.write(
        f"Original BCN train rows: "
        f"{12413}\n"
    )

    file.write(
        f"SCC excluded: "
        f"{scc_count}\n"
    )

    file.write(
        f"BCN duplicate groups: "
        f"{len(duplicate_hashes)}\n"
    )

    file.write(
        f"Conflicting duplicate groups removed: "
        f"{len(conflicting_duplicate_hashes)}\n"
    )

    file.write(
        f"Exact BCN/HAM overlap removed: "
        f"{len(bcn_ham_overlap)}\n"
    )

    file.write(
        f"Final external images: "
        f"{len(df)}\n"
    )

    file.write(
        f"Repeated lesion IDs: "
        f"{duplicate_lesion_ids}\n\n"
    )

    file.write(
        "Final class distribution:\n"
    )

    file.write(
        final_distribution.to_string()
    )

    file.write(
        "\n\nLabel mapping:\n"
    )

    for row in mapping_rows:

        file.write(
            f"{row['bcn_label']} -> "
            f"{row['mapped_label']} : "
            f"{row['action']}\n"
        )


# =========================================================
# REMOVE INTERNAL COLUMNS FROM MEMORY ONLY
# =========================================================

print(
    "\n"
    + "=" * 80
)

print(
    "BCN EXTERNAL PREPARATION COMPLETE"
)

print(
    "=" * 80
)

print(
    "Final images:",
    len(df)
)

print(
    "\nFinal CSV:"
)

print(
    OUTPUT_CSV
)

print(
    "\nSummary:"
)

print(
    OUTPUT_SUMMARY
)

print(
    "\nRaw BCN dataset was NOT modified."
)

print(
    "=" * 80
)