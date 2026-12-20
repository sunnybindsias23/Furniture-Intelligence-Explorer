import numpy as np
import pandas as pd

from pathlib import Path


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

FEATURE_FOLDER = ROOT / "features"
GRID_FOLDER = ROOT / "grid_orders"

OUTPUT_FOLDER = ROOT / "experiments"

OUTPUT_FOLDER.mkdir(exist_ok=True)

RANDOM_TRIALS = 20
RANDOM_SEED = 42


# ==================================================
# 2. LOAD CLIP FEATURES
# ==================================================

features = np.load(
    FEATURE_FOLDER / "clip_embeddings.npy"
)

metadata = pd.read_csv(
    FEATURE_FOLDER / "clip_metadata.csv",
    dtype={"product_id": str}
)

metadata["product_id"] = (
    metadata["product_id"].astype(str)
)

if len(features) != len(metadata):
    raise ValueError(
        "CLIP embeddings and metadata have different lengths."
    )

# Normalise embeddings

norms = np.linalg.norm(
    features,
    axis=1,
    keepdims=True
)

features = features / np.maximum(
    norms,
    1e-12
)

# Create product ID to embedding index mapping

feature_lookup = dict(
    zip(
        metadata["product_id"],
        range(len(metadata))
    )
)

print("CLIP features loaded:", features.shape)


# ==================================================
# 3. LOAD GRID ARRANGEMENTS
# ==================================================

filenames = {
    "Original": "original_order.csv",
    "Random": "random_order.csv",
    "Similarity-based": "similarity_order.csv"
}

orders = {}

for arrangement, filename in filenames.items():

    df = pd.read_csv(
        GRID_FOLDER / filename,
        dtype={"product_id": str}
    )

    orders[arrangement] = (
        df["product_id"].astype(str).tolist()
    )


# ==================================================
# 4. LOAD CATEGORY INFORMATION
# ==================================================

products = pd.read_csv(
    ROOT / "prepared_products.csv",
    dtype={"product_id": str}
)

products = products.drop_duplicates(
    subset=["product_id"]
)

category_lookup = dict(
    zip(
        products["product_id"].astype(str),
        products["category"].fillna("Unknown")
    )
)


# ==================================================
# 5. FIND COMMON PRODUCTS
# ==================================================

common_ids = (
    set(orders["Original"])
    & set(orders["Random"])
    & set(orders["Similarity-based"])
    & set(feature_lookup)
)

print("Common products:", len(common_ids))


# Preserve the order of each arrangement

def clean_order(order):

    result = []

    seen = set()

    for pid in order:

        if pid in common_ids and pid not in seen:

            result.append(pid)

            seen.add(pid)

    return result


orders = {
    name: clean_order(order)
    for name, order in orders.items()
}


# ==================================================
# 6. CALCULATE NEIGHBOUR SIMILARITY
# ==================================================

def calculate_metrics(product_order):

    if len(product_order) < 2:

        raise ValueError(
            "At least two products are required."
        )

    indices = [
        feature_lookup[pid]
        for pid in product_order
    ]

    vectors = features[indices]

    # Similarity between consecutive products

    similarities = np.sum(
        vectors[:-1] * vectors[1:],
        axis=1
    )

    # Category consistency between neighbours

    categories = [
        category_lookup.get(pid, "Unknown")
        for pid in product_order
    ]

    valid_pairs = [
        (categories[i], categories[i + 1])
        for i in range(len(categories) - 1)
        if categories[i] != "Unknown"
        and categories[i + 1] != "Unknown"
    ]

    if valid_pairs:

        same_category = np.mean([
            first == second
            for first, second in valid_pairs
        ]) * 100

    else:

        same_category = np.nan

    return {
        "products": len(product_order),
        "adjacent_pairs": len(similarities),
        "mean_similarity": np.mean(similarities),
        "median_similarity": np.median(similarities),
        "minimum_similarity": np.min(similarities),
        "maximum_similarity": np.max(similarities),
        "same_category_percentage": same_category
    }


# ==================================================
# 7. EVALUATE THREE ARRANGEMENTS
# ==================================================

results = []

for arrangement, order in orders.items():

    metrics = calculate_metrics(order)

    metrics["arrangement"] = arrangement

    results.append(metrics)

    print("\n" + "=" * 60)

    print("ARRANGEMENT:", arrangement)

    print("=" * 60)

    for key, value in metrics.items():

        if isinstance(value, (float, np.floating)):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")


# ==================================================
# 8. RANDOM BASELINE EXPERIMENT
# ==================================================

rng = np.random.default_rng(RANDOM_SEED)

baseline_scores = []

random_products = orders["Original"].copy()

for trial in range(RANDOM_TRIALS):

    shuffled = random_products.copy()

    rng.shuffle(shuffled)

    metrics = calculate_metrics(shuffled)

    baseline_scores.append(
        metrics["mean_similarity"]
    )

baseline_scores = np.array(baseline_scores)

random_baseline = {
    "arrangement": "Random baseline (20 trials)",
    "products": len(random_products),
    "adjacent_pairs": len(random_products) - 1,
    "mean_similarity": baseline_scores.mean(),
    "median_similarity": np.median(baseline_scores),
    "minimum_similarity": baseline_scores.min(),
    "maximum_similarity": baseline_scores.max(),
    "same_category_percentage": np.nan
}

results.append(random_baseline)


# ==================================================
# 9. SAVE RESULTS
# ==================================================

comparison = pd.DataFrame(results)

output_file = (
    OUTPUT_FOLDER /
    "grid_arrangement_comparison.csv"
)

comparison.to_csv(
    output_file,
    index=False
)

trial_file = (
    OUTPUT_FOLDER /
    "random_baseline_trials.csv"
)

pd.DataFrame({
    "trial": range(1, RANDOM_TRIALS + 1),
    "mean_adjacent_similarity": baseline_scores
}).to_csv(
    trial_file,
    index=False
)


# ==================================================
# 10. DISPLAY FINAL SUMMARY
# ==================================================

print("\n" + "=" * 70)

print("GRID ARRANGEMENT EXPERIMENT COMPLETED")

print("=" * 70)

print(
    comparison[
        [
            "arrangement",
            "products",
            "mean_similarity",
            "median_similarity",
            "same_category_percentage"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nResults saved to:")

print(output_file)

print("\nRandom baseline trials saved to:")

print(trial_file)