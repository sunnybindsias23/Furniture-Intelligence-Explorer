import pandas as pd
from pathlib import Path


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

EXPERIMENT_FOLDER = ROOT / "experiments"

INPUT_FILE = (
    EXPERIMENT_FOLDER /
    "similarity_comparison_all_products.csv"
)

OUTPUT_FILE = (
    EXPERIMENT_FOLDER /
    "product_family_matching_summary.csv"
)

DETAIL_FILE = (
    EXPERIMENT_FOLDER /
    "product_family_recommendation_details.csv"
)


# ==================================================
# 2. BROADER PRODUCT FAMILY RULES
# ==================================================

def identify_family(name, category):

    text = (
        str(name) + " " + str(category)
    ).lower()

    # Seating-related products

    seating_keywords = [
        "chair",
        "stool",
        "bench",
        "sofa",
        "armchair",
        "rocking-chair",
        "bar stool",
        "seat"
    ]

    # Storage-related products

    storage_keywords = [
        "box",
        "storage",
        "shelf",
        "shelving",
        "cabinet",
        "wardrobe",
        "drawer",
        "bookcase",
        "tray",
        "basket",
        "chest",
        "organiser",
        "organizer"
    ]

    if any(word in text for word in seating_keywords):

        return "Seating"

    if any(word in text for word in storage_keywords):

        return "Storage"

    return "Other"


# ==================================================
# 3. LOAD RESULTS
# ==================================================

results = pd.read_csv(
    INPUT_FILE,
    dtype={
        "query_product_id": str,
        "product_id": str
    }
)

required_columns = [
    "query_product_id",
    "query_product_name",
    "method",
    "rank",
    "product_id",
    "name",
    "category",
    "similarity"
]

missing = [
    column for column in required_columns
    if column not in results.columns
]

if missing:

    raise ValueError(
        f"Missing columns: {missing}"
    )


# ==================================================
# 4. IDENTIFY QUERY PRODUCT FAMILIES
# ==================================================

query_products = (
    results[
        [
            "query_product_id",
            "query_product_name"
        ]
    ]
    .drop_duplicates()
)

# Load original query categories

products = pd.read_csv(
    ROOT / "prepared_products.csv",
    dtype={"product_id": str}
)

products = products.drop_duplicates(
    subset=["product_id"]
)

product_lookup = products.set_index(
    "product_id"
).to_dict("index")

query_families = {}

for _, row in query_products.iterrows():

    pid = str(row["query_product_id"])

    product = product_lookup.get(pid, {})

    query_families[pid] = identify_family(
        product.get("name", ""),
        product.get("category", "")
    )


results["query_family"] = (
    results["query_product_id"]
    .map(query_families)
)


# ==================================================
# 5. IDENTIFY RECOMMENDATION FAMILIES
# ==================================================

results["recommended_family"] = results.apply(
    lambda row: identify_family(
        row["name"],
        row["category"]
    ),
    axis=1
)


# ==================================================
# 6. CHECK FAMILY MATCHES
# ==================================================

results["family_match"] = (
    (results["query_family"] == results["recommended_family"])
    &
    (results["query_family"] != "Other")
)


# ==================================================
# 7. SUMMARISE RESULTS
# ==================================================

summary = (
    results
    .groupby(
        [
            "query_product_name",
            "query_product_id",
            "query_family",
            "method"
        ],
        dropna=False
    )
    .agg(
        total_recommendations=(
            "product_id",
            "count"
        ),

        matching_recommendations=(
            "family_match",
            "sum"
        )
    )
    .reset_index()
)

summary["family_match_percentage"] = (
    summary["matching_recommendations"]
    / summary["total_recommendations"]
    * 100
)

# Do not interpret products outside our two
# defined families as family matches.

summary.loc[
    summary["query_family"] == "Other",
    "family_match_percentage"
] = float("nan")


# ==================================================
# 8. DISPLAY RESULTS
# ==================================================

print("\n" + "=" * 75)

print("BROADER PRODUCT FAMILY ANALYSIS")

print("=" * 75)

for query_name in query_products["query_product_name"].unique():

    print("\nQUERY PRODUCT:", query_name)

    subset = summary[
        summary["query_product_name"] == query_name
    ]

    family = subset["query_family"].iloc[0]

    print("PRODUCT FAMILY:", family)

    if family == "Other":

        print(
            "No predefined family evaluation for this product."
        )

        continue

    for _, row in subset.iterrows():

        print(
            f"{row['method']}: "
            f"{int(row['matching_recommendations'])}/"
            f"{int(row['total_recommendations'])} recommendations "
            f"({row['family_match_percentage']:.2f}%)"
        )


# ==================================================
# 9. DISPLAY RECOMMENDATION DETAILS
# ==================================================

print("\n" + "=" * 75)

print("RECOMMENDATION FAMILY DETAILS")

print("=" * 75)

columns = [
    "query_product_name",
    "method",
    "rank",
    "name",
    "category",
    "query_family",
    "recommended_family",
    "family_match"
]

print(
    results[columns].to_string(
        index=False
    )
)


# ==================================================
# 10. SAVE RESULTS
# ==================================================

summary.to_csv(
    OUTPUT_FILE,
    index=False
)

results.to_csv(
    DETAIL_FILE,
    index=False
)

print("\n" + "=" * 75)

print("ANALYSIS COMPLETED")

print("=" * 75)

print("\nSummary saved to:")
print(OUTPUT_FILE)

print("\nDetailed results saved to:")
print(DETAIL_FILE)