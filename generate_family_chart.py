import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

EXPERIMENTS = ROOT / "experiments"

INPUT_FILE = (
    EXPERIMENTS /
    "product_family_matching_summary.csv"
)

CHART_FOLDER = EXPERIMENTS / "charts"

CHART_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. LOAD RESULTS
# ==========================================

df = pd.read_csv(INPUT_FILE)

# MLA Easel is excluded because it belongs
# to neither of our two predefined families.

df = df[
    df["query_family"].isin(
        ["Seating", "Storage"]
    )
].copy()

method_order = [
    "Colour Histogram",
    "HOG",
    "CLIP"
]

product_order = [
    "NORRKER",
    "RISSLA"
]


# ==========================================
# 3. PREPARE CHART DATA
# ==========================================

pivot = df.pivot(
    index="query_product_name",
    columns="method",
    values="family_match_percentage"
)

pivot = pivot.reindex(
    index=product_order,
    columns=method_order
)

print("\nProduct Family Matching Results")
print(pivot.to_string())


# ==========================================
# 4. CREATE CHART
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

pivot.plot(
    kind="bar",
    ax=ax,
    width=0.72
)

ax.set_title(
    "Broader Product-Family Matching",
    fontsize=15,
    pad=18
)

ax.set_xlabel(
    "Query Product",
    fontsize=11
)

ax.set_ylabel(
    "Matching Recommendations (%)",
    fontsize=11
)

ax.set_ylim(0, 110)

ax.legend(
    title="Similarity Method"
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

# Add percentage labels.

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.0f%%",
        padding=3
    )

fig.tight_layout()


# ==========================================
# 5. SAVE CHART
# ==========================================

output_file = (
    CHART_FOLDER /
    "broader_product_family_comparison.png"
)

fig.savefig(
    output_file,
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("\nChart generated successfully!")
print(output_file)