from pathlib import Path
from itertools import combinations
import pandas as pd
import imagehash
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

# Conservative pHash threshold.
# Smaller distance = more visually similar.
PHASH_THRESHOLD = 6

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
    """Return all image files inside a folder."""

    return [
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]


def hamming_distance(hash_a, hash_b):
    """Calculate Hamming distance between two 64-bit hashes."""

    return (hash_a ^ hash_b).bit_count()


# =========================================================
# SIMPLE BK-TREE FOR HAMMING DISTANCE
# =========================================================

class BKNode:

    def __init__(self, hash_value):
        self.hash_value = hash_value
        self.indices = []
        self.children = {}


class BKTree:

    def __init__(self):
        self.root = None

    def insert(self, hash_value, index):

        if self.root is None:
            self.root = BKNode(hash_value)
            self.root.indices.append(index)
            return

        node = self.root

        while True:

            distance = hamming_distance(
                hash_value,
                node.hash_value
            )

            if distance == 0:

                node.indices.append(index)
                return

            if distance not in node.children:

                node.children[distance] = BKNode(
                    hash_value
                )

                node.children[distance].indices.append(
                    index
                )

                return

            node = node.children[distance]

    def search(self, hash_value, threshold):

        results = []

        if self.root is None:
            return results

        stack = [self.root]

        while stack:

            node = stack.pop()

            distance = hamming_distance(
                hash_value,
                node.hash_value
            )

            if distance <= threshold:

                for index in node.indices:
                    results.append(
                        (index, distance)
                    )

            lower = distance - threshold
            upper = distance + threshold

            for child_distance, child_node in node.children.items():

                if lower <= child_distance <= upper:

                    stack.append(child_node)

        return results


# =========================================================
# HEADER
# =========================================================

print("=" * 75)
print("HAM10000 NEAR-DUPLICATE AUDIT")
print("=" * 75)

print("\nPerceptual hashing method: pHash")
print("Candidate Hamming distance threshold:", PHASH_THRESHOLD)


# =========================================================
# 1. FIND IMAGES
# =========================================================

print("\n[1] INDEXING HAM10000 IMAGES")

ham_images = (
    get_image_files(HAM_PART_1)
    + get_image_files(HAM_PART_2)
)

ham_images = sorted(ham_images)

print("HAM10000 images found:", len(ham_images))


# =========================================================
# 2. CALCULATE PERCEPTUAL HASHES
# =========================================================

print("\n[2] CALCULATING PERCEPTUAL HASHES")

hash_records = []

for index, image_path in enumerate(
    tqdm(ham_images, desc="Computing pHash")
):

    try:

        with Image.open(image_path) as img:

            # Convert to RGB to ensure consistency.
            img = img.convert("RGB")

            phash = imagehash.phash(img)

            # Convert hash to Python integer.
            hash_int = int(str(phash), 16)

            hash_records.append(
                {
                    "index": index,
                    "image_id": image_path.stem,
                    "file": str(image_path),
                    "phash": str(phash),
                    "hash_int": hash_int,
                }
            )

    except Exception as e:

        print(
            f"\nCould not process: {image_path}"
        )

        print("Error:", e)


hash_df = pd.DataFrame(hash_records)

print(
    "\nSuccessfully hashed images:",
    len(hash_df)
)


# =========================================================
# 3. BUILD BK-TREE
# =========================================================

print("\n[3] BUILDING Hamming-distance SEARCH TREE")

tree = BKTree()

for _, row in hash_df.iterrows():

    tree.insert(
        int(row["hash_int"]),
        int(row["index"])
    )

print("BK-tree ready.")


# =========================================================
# 4. SEARCH FOR NEAR-DUPLICATES
# =========================================================

print("\n[4] SEARCHING FOR NEAR-DUPLICATES")

candidate_pairs = set()

index_to_row = {
    int(row["index"]): row
    for _, row in hash_df.iterrows()
}

for _, row in tqdm(
    hash_df.iterrows(),
    total=len(hash_df),
    desc="Searching candidates"
):

    current_index = int(row["index"])
    current_hash = int(row["hash_int"])

    neighbors = tree.search(
        current_hash,
        PHASH_THRESHOLD
    )

    for neighbor_index, distance in neighbors:

        neighbor_index = int(neighbor_index)

        # Avoid comparing an image with itself.
        if neighbor_index == current_index:
            continue

        # Save each pair only once.
        pair = tuple(
            sorted(
                [current_index, neighbor_index]
            )
        )

        candidate_pairs.add(
            (pair[0], pair[1], distance)
        )


# =========================================================
# 5. BUILD CANDIDATE TABLE
# =========================================================

candidate_records = []

for index_a, index_b, distance in candidate_pairs:

    row_a = index_to_row[index_a]
    row_b = index_to_row[index_b]

    candidate_records.append(
        {
            "image_id_A": row_a["image_id"],
            "image_id_B": row_b["image_id"],
            "file_A": row_a["file"],
            "file_B": row_b["file"],
            "phash_A": row_a["phash"],
            "phash_B": row_b["phash"],
            "phash_distance": distance,
        }
    )


candidate_df = pd.DataFrame(
    candidate_records
)


# =========================================================
# 6. REMOVE EXACT pHASH DUPLICATES
# =========================================================

if not candidate_df.empty:

    candidate_df = candidate_df[
        candidate_df["phash_distance"] > 0
    ].copy()

    candidate_df = candidate_df.sort_values(
        "phash_distance"
    )


# =========================================================
# 7. SAVE REPORT
# =========================================================

output_file = (
    REPORT_DIR /
    "near_duplicate_candidates.csv"
)

candidate_df.to_csv(
    output_file,
    index=False
)


# =========================================================
# 8. SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("NEAR-DUPLICATE AUDIT SUMMARY")
print("=" * 75)

print(
    "Images hashed:",
    len(hash_df)
)

print(
    "Near-duplicate candidate pairs:",
    len(candidate_df)
)

if not candidate_df.empty:

    print(
        "\nLowest pHash distances:"
    )

    print(
        candidate_df[
            [
                "image_id_A",
                "image_id_B",
                "phash_distance",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )

print(
    "\nReport saved to:"
)

print(output_file)

print("\nAudit complete.")

print("=" * 75)