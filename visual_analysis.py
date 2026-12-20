import numpy as np
import pandas as pd

from pathlib import Path


# =====================================
# 1. PROJECT PATHS
# =====================================

ROOT = Path(__file__).resolve().parent

FEATURE_FOLDER = ROOT / "features"


# =====================================
# 2. AVAILABLE FEATURE METHODS
# =====================================

FEATURE_FILES = {
    "colour": {
        "features": "colour_histograms.npy",
        "metadata": "feature_metadata.csv",
        "label": "Colour Histogram"
    },

    "hog": {
        "features": "hog_features.npy",
        "metadata": "feature_metadata.csv",
        "label": "HOG"
    },

    "clip": {
        "features": "clip_embeddings.npy",
        "metadata": "clip_metadata.csv",
        "label": "CLIP"
    }
}


# =====================================
# 3. LOAD FEATURE DATA
# =====================================

def load_feature_data(method):

    method = method.lower().strip()

    if method not in FEATURE_FILES:
        raise ValueError(
            "Choose colour, hog or clip."
        )

    config = FEATURE_FILES[method]

    features = np.load(
        FEATURE_FOLDER / config["features"]
    )

    metadata = pd.read_csv(
        FEATURE_FOLDER / config["metadata"],
        dtype={"product_id": str}
    )

    if len(features) != len(metadata):
        raise ValueError(
            "Feature and metadata counts do not match."
        )

    if metadata["product_id"].duplicated().any():
        raise ValueError(
            "Duplicate product IDs found."
        )

    # Normalise feature vectors
    norms = np.linalg.norm(
        features,
        axis=1,
        keepdims=True
    )

    features = features / np.maximum(
        norms, 1e-12
    )

    return features, metadata


# =====================================
# 4. FIND A PRODUCT
# =====================================

def get_product(product_id, metadata):

    product_id = str(product_id).strip()

    matches = metadata[
        metadata["product_id"].astype(str) == product_id
    ]

    if matches.empty:
        raise ValueError(
            f"Product ID {product_id} not found."
        )

    return matches.iloc[0]


# =====================================
# 5. FIND SIMILAR PRODUCTS
# =====================================

def find_similar_products(
    product_id,
    method="clip",
    top_n=10
):

    features, metadata = load_feature_data(method)

    product_id = str(product_id).strip()

    matches = np.where(
        metadata["product_id"].values == product_id
    )[0]

    if len(matches) == 0:
        raise ValueError(
            f"Product ID {product_id} not found."
        )

    query_index = matches[0]

    selected_product = metadata.iloc[query_index]

    # Calculate cosine similarity
    scores = features @ features[query_index]

    # Exclude selected product
    scores[query_index] = -np.inf

    # Find closest products
    top_indices = np.argsort(scores)[::-1][:top_n]

    results = metadata.iloc[top_indices].copy()

    results["similarity"] = scores[top_indices]

    results.insert(
        0,
        "rank",
        np.arange(1, len(results) + 1)
    )

    results["method"] = method

    return selected_product, results


# =====================================
# 6. NATIVE PYTHON EXPLORER
# =====================================

def run_native_explorer():

    print("\n" + "=" * 50)
    print("FURNITURE INTELLIGENCE EXPLORER")
    print("=" * 50)

    print("\nAvailable methods:")
    print("1. Colour Histogram")
    print("2. HOG")
    print("3. CLIP")

    method_choice = input(
        "\nSelect method (colour/hog/clip): "
    ).strip().lower()

    if not method_choice:
        method_choice = "clip"

    product_id = input(
        "Enter IKEA Product ID [default: 500.210.76]: "
    ).strip()

    if not product_id:
        product_id = "500.210.76"

    top_n = input(
        "Number of similar products [default: 10]: "
    ).strip()

    if not top_n:
        top_n = 10
    else:
        top_n = int(top_n)

    selected, results = find_similar_products(
        product_id,
        method=method_choice,
        top_n=top_n
    )

    print("\nSELECTED PRODUCT")
    print("-" * 45)

    print("Product ID:", selected["product_id"])
    print("Name:", selected["name"])
    print("Category:", selected["category"])
    print("Colour:", selected["color"])

    print("\nSIMILAR PRODUCTS")
    print("-" * 65)

    print(
        results[
            [
                "rank",
                "product_id",
                "name",
                "category",
                "color",
                "similarity"
            ]
        ].to_string(index=False)
    )

    output_file = (
        FEATURE_FOLDER / "native_query_results.csv"
    )

    results.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nResults saved:", output_file.name)


# =====================================
# 7. RUN PROGRAM
# =====================================

if __name__ == "__main__":

    try:
        run_native_explorer()

    except (ValueError, KeyError) as e:
        print("\nError:", e)