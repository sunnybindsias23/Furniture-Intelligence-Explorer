import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path


# =====================================
# 1. PROJECT PATHS
# =====================================

ROOT = Path(__file__).resolve().parent

FEATURE_FOLDER = ROOT / "features"
OUTPUT_FOLDER = ROOT / "grid_orders"

OUTPUT_FOLDER.mkdir(exist_ok=True)


# =====================================
# 2. LOAD DATA
# =====================================

embeddings = np.load(
    FEATURE_FOLDER / "clip_embeddings.npy"
)

metadata = pd.read_csv(
    FEATURE_FOLDER / "clip_metadata.csv",
    dtype={"product_id": str}
)

if len(embeddings) != len(metadata):
    raise ValueError(
        "Embeddings and metadata do not match!"
    )

print("Total products:", len(metadata))
print("Embedding dimensions:", embeddings.shape)


# =====================================
# 3. NORMALISE CLIP EMBEDDINGS
# =====================================

norms = np.linalg.norm(
    embeddings,
    axis=1,
    keepdims=True
)

embeddings = embeddings / np.maximum(
    norms, 1e-12
)


# =====================================
# 4. ORIGINAL ORDER
# =====================================

original_order = np.arange(len(metadata))


# =====================================
# 5. RANDOM ORDER
# =====================================

rng = np.random.default_rng(42)

random_order = rng.permutation(
    len(metadata)
)


# =====================================
# 6. SIMILARITY-BASED ORDER
# =====================================

print("\nCalculating CLIP similarities...")

similarity_matrix = (
    embeddings @ embeddings.T
)

# Remove self-similarity
np.fill_diagonal(
    similarity_matrix, -np.inf
)

n = len(metadata)

used = np.zeros(n, dtype=bool)

similarity_order = np.empty(
    n, dtype=int
)

# Start with the MLA Easel
start_id = "500.210.76"

matches = np.where(
    metadata["product_id"].values == start_id
)[0]

current = int(matches[0]) if len(matches) else 0

print("Starting product:", metadata.iloc[current]["name"])

print("Generating similarity sequence...")

for position in range(n):

    similarity_order[position] = current

    used[current] = True

    if position < n - 1:

        remaining = np.flatnonzero(~used)

        scores = similarity_matrix[
            current, remaining
        ]

        current = int(
            remaining[np.argmax(scores)]
        )


# =====================================
# 7. SAVE GRID ORDERS
# =====================================

arrangements = {
    "original": original_order,
    "random": random_order,
    "similarity": similarity_order
}

for arrangement_name, order in arrangements.items():

    result = metadata.iloc[order].copy()

    result.insert(
        0,
        "grid_position",
        np.arange(1, len(result) + 1)
    )

    output_file = (
        OUTPUT_FOLDER /
        f"{arrangement_name}_order.csv"
    )

    result.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("Saved:", output_file.name)


# =====================================
# 8. GENERATE GRID PREVIEWS
# =====================================

def generate_preview(order, arrangement_name):

    # Display the first 100 products as a preview
    preview_order = order[:100]

    rows = 10
    columns = 10

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(18, 18)
    )

    axes = axes.flatten()

    for i, idx in enumerate(preview_order):

        product = metadata.iloc[idx]

        ax = axes[i]

        image_path = (
            ROOT / str(product["thumbnail_path"])
        )

        try:

            with Image.open(image_path) as img:

                ax.imshow(img.convert("RGB"))

            ax.set_title(
                f"{product['name']}\n"
                f"{product['category']}",
                fontsize=5
            )

        except Exception:

            ax.text(
                0.5, 0.5,
                "Image unavailable",
                ha="center",
                va="center"
            )

        ax.axis("off")

    for i in range(len(preview_order), len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"{arrangement_name.upper()} GRID "
        f"(First 100 of {len(metadata)} products)",
        fontsize=16
    )

    plt.tight_layout()

    output = (
        OUTPUT_FOLDER /
        f"{arrangement_name}_grid_preview.png"
    )

    plt.savefig(
        output,
        dpi=120,
        bbox_inches="tight"
    )

    plt.close()

    print("Generated preview:", output.name)


for name, order in arrangements.items():

    generate_preview(order, name)


# =====================================
# 9. FINAL SUMMARY
# =====================================

print("\nGRID GENERATION COMPLETE")
print("=" * 45)

print("Original arrangement:", len(original_order))
print("Random arrangement:", len(random_order))
print("Similarity arrangement:", len(similarity_order))

print("\nOutput folder:", OUTPUT_FOLDER.name)