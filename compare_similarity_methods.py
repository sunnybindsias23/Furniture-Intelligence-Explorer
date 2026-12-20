import pandas as pd
from pathlib import Path

from visual_analysis import find_similar_products


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

PRODUCT_IDS = [
    "500.210.76",  # MLA Easel
    "402.753.42",  # NORRKER Chair
    "902.461.54"   # RISSLA Box File
]

TOP_N = 10

OUTPUT_FOLDER = ROOT / "experiments"
OUTPUT_FOLDER.mkdir(exist_ok=True)


# ==================================================
# 2. LOAD PRODUCT INFORMATION
# ==================================================

products = pd.read_csv(
    ROOT / "prepared_products.csv",
    dtype={"product_id": str}
)

products = products.drop_duplicates(
    subset=["product_id"]
).copy()

product_info = products[
    ["product_id", "name", "category", "color"]
].copy()

product_info["product_id"] = (
    product_info["product_id"].astype(str)
)

product_lookup = product_info.set_index("product_id")


# ==================================================
# 3. SIMILARITY METHODS
# ==================================================

methods = {
    "Colour Histogram": "colour",
    "HOG": "hog",
    "CLIP": "clip"
}

all_results = []


# ==================================================
# 4. RUN EXPERIMENTS
# ==================================================

for product_id in PRODUCT_IDS:

    product_id = str(product_id)

    if product_id not in product_lookup.index:

        print(f"\nProduct {product_id} not found. Skipping.")
        continue

    query_product = product_lookup.loc[product_id]

    print("\n" + "=" * 75)
    print(f"QUERY PRODUCT: {query_product['name']}")
    print(f"PRODUCT ID: {product_id}")
    print("=" * 75)

    for method_name, method_code in methods.items():

        print("\n" + "-" * 65)
        print(f"METHOD: {method_name}")
        print("-" * 65)

        try:

            selected, results = find_similar_products(
                product_id=product_id,
                method=method_code,
                top_n=TOP_N
            )

            if results.empty:

                print("No similar products returned.")
                continue

            if not {"product_id", "similarity"}.issubset(results.columns):

                raise ValueError(
                    "Missing product_id or similarity column."
                )

            results = results[
                ["product_id", "similarity"]
            ].copy()

            results["product_id"] = (
                results["product_id"].astype(str)
            )

            results["similarity"] = pd.to_numeric(
                results["similarity"],
                errors="coerce"
            )

            results = results.dropna(
                subset=["similarity"]
            )

            results = results.merge(
                product_info,
                on="product_id",
                how="left",
                validate="many_to_one"
            )

            results["query_product_id"] = product_id

            results["query_product_name"] = query_product["name"]

            results["method"] = method_name

            results["rank"] = range(
                1,
                len(results) + 1
            )

            results = results[
                [
                    "query_product_id",
                    "query_product_name",
                    "method",
                    "rank",
                    "product_id",
                    "name",
                    "category",
                    "color",
                    "similarity"
                ]
            ]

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
                ].to_string(
                    index=False,
                    formatters={
                        "similarity": lambda x: f"{x:.4f}"
                    }
                )
            )

            all_results.append(results)

        except Exception as e:

            print(f"Error: {e}")


# ==================================================
# 5. SAVE RESULTS
# ==================================================

if all_results:

    comparison = pd.concat(
        all_results,
        ignore_index=True
    )

    output_file = (
        OUTPUT_FOLDER /
        "similarity_comparison_all_products.csv"
    )

    comparison.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 75)
    print("EXPERIMENT COMPLETED")
    print("=" * 75)

    print(
        f"Products tested: "
        f"{comparison['query_product_id'].nunique()}"
    )

    print(
        f"Methods tested: "
        f"{comparison['method'].nunique()}"
    )

    print(
        f"Total recommendations: "
        f"{len(comparison)}"
    )

    print(f"\nResults saved to:\n{output_file}")

else:

    print("No comparison results were generated.")