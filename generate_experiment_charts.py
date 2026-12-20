import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

EXPERIMENT_FOLDER = ROOT / "experiments"

CHART_FOLDER = EXPERIMENT_FOLDER / "charts"

CHART_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 2. LOAD EXPERIMENT RESULTS
# ==================================================

grid_results = pd.read_csv(
    EXPERIMENT_FOLDER / "grid_arrangement_comparison.csv"
)

random_trials = pd.read_csv(
    EXPERIMENT_FOLDER / "random_baseline_trials.csv"
)

similarity_results = pd.read_csv(
    EXPERIMENT_FOLDER / "similarity_comparison_all_products.csv"
)

products = pd.read_csv(
    ROOT / "prepared_products.csv",
    dtype={"product_id": str}
)

products["product_id"] = (
    products["product_id"].astype(str)
)


# ==================================================
# 3. CHART 1: GRID ARRANGEMENT COMPARISON
# ==================================================

print("\nGenerating Chart 1...")

grid_lookup = grid_results.set_index("arrangement")

labels = [
    "Original",
    "Random",
    "Similarity-based",
    "Random baseline\n(20 trials)"
]

values = [
    grid_lookup.loc[
        "Original", "mean_similarity"
    ],

    grid_lookup.loc[
        "Random", "mean_similarity"
    ],

    grid_lookup.loc[
        "Similarity-based", "mean_similarity"
    ],

    random_trials[
        "mean_adjacent_similarity"
    ].mean()
]

# Standard deviation for the random baseline

random_std = random_trials[
    "mean_adjacent_similarity"
].std()

errors = [
    0,
    0,
    0,
    random_std
]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    labels,
    values,
    yerr=errors,
    capsize=6
)

ax.set_title(
    "Visual Coherence Across Grid Arrangements",
    fontsize=15,
    pad=18
)

ax.set_ylabel(
    "Mean Adjacent CLIP Similarity",
    fontsize=11
)

ax.set_xlabel(
    "Grid Arrangement",
    fontsize=11
)

ax.set_ylim(0, 1)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=5
)

ax.grid(
    axis="y",
    alpha=0.3
)

ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    CHART_FOLDER / "grid_arrangement_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 4. CHART 2: CATEGORY CONSISTENCY
# ==================================================

print("Generating Chart 2...")

category_data = grid_results[
    grid_results["arrangement"].isin([
        "Original",
        "Random",
        "Similarity-based"
    ])
].copy()

labels = [
    "Original",
    "Random",
    "Similarity-based"
]

category_data = (
    category_data.set_index("arrangement")
    .loc[labels]
)

values = category_data[
    "same_category_percentage"
].tolist()

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(
    labels,
    values
)

ax.set_title(
    "Same-Category Neighbours Across Grid Arrangements",
    fontsize=14,
    pad=18
)

ax.set_ylabel(
    "Same-Category Neighbours (%)",
    fontsize=11
)

ax.set_xlabel(
    "Grid Arrangement",
    fontsize=11
)

ax.set_ylim(
    0,
    max(values) * 1.25
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=5
)

ax.grid(
    axis="y",
    alpha=0.3
)

ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    CHART_FOLDER / "category_consistency.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 5. CHART 3: SIMILARITY METHOD COMPARISON
# ==================================================

print("Generating Chart 3...")

# Obtain the original category of each query product.

query_categories = (
    products.set_index("product_id")["category"].to_dict()
)

similarity_results["query_product_id"] = (
    similarity_results["query_product_id"].astype(str)
)

similarity_results["query_category"] = (
    similarity_results["query_product_id"]
    .map(query_categories)
)

# Compare the recommendation category
# with the original query category.

similarity_results["category_match"] = (
    similarity_results["category"].fillna("").str.strip().str.casefold()
    ==
    similarity_results["query_category"].fillna("").str.strip().str.casefold()
)

# Calculate percentage of same-category recommendations.

method_summary = (
    similarity_results
    .groupby(
        [
            "query_product_name",
            "method"
        ]
    )["category_match"]
    .mean()
    .mul(100)
    .reset_index(name="category_match_percentage")
)

# Prepare grouped bar chart.

pivot_data = method_summary.pivot(
    index="query_product_name",
    columns="method",
    values="category_match_percentage"
)

method_order = [
    "Colour Histogram",
    "HOG",
    "CLIP"
]

pivot_data = pivot_data.reindex(
    columns=method_order
)

fig, ax = plt.subplots(figsize=(11, 6))

pivot_data.plot(
    kind="bar",
    ax=ax,
    width=0.75
)

ax.set_title(
    "Category Matching in Similarity Recommendations",
    fontsize=15,
    pad=18
)

ax.set_ylabel(
    "Same-Category Recommendations (%)",
    fontsize=11
)

ax.set_xlabel(
    "Query Product",
    fontsize=11
)

ax.set_ylim(0, 105)

ax.legend(
    title="Feature Method"
)

ax.grid(
    axis="y",
    alpha=0.3
)

ax.set_axisbelow(True)

ax.tick_params(
    axis="x",
    rotation=0
)

fig.tight_layout()

fig.savefig(
    CHART_FOLDER / "similarity_method_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 6. SAVE CATEGORY MATCHING RESULTS
# ==================================================

method_summary.to_csv(
    EXPERIMENT_FOLDER / "category_matching_summary.csv",
    index=False
)


# ==================================================
# 7. COMPLETION MESSAGE
# ==================================================

print("\n" + "=" * 60)

print("ALL CHARTS GENERATED SUCCESSFULLY")

print("=" * 60)

print("\nSaved charts:")

for file in CHART_FOLDER.glob("*.png"):

    print(file.name)

print("\nCategory matching summary:")
print(method_summary.to_string(index=False))

print("\nChart folder:")
print(CHART_FOLDER)