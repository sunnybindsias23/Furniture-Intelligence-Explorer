import pickle
import pandas as pd

from pathlib import Path


# =====================================
# 1. PROJECT PATHS
# =====================================

ROOT = Path(__file__).resolve().parent
TEXT_FOLDER = ROOT / "text_data"


# =====================================
# 2. LOAD DATA
# =====================================

with open(TEXT_FOLDER / "room_to_items.p", "rb") as f:
    room_to_items = pickle.load(f)

with open(TEXT_FOLDER / "item_to_room.p", "rb") as f:
    item_to_room = pickle.load(f)

with open(TEXT_FOLDER / "products_dict.p", "rb") as f:
    products = pickle.load(f)

prepared = pd.read_csv(
    ROOT / "prepared_products.csv",
    dtype={"product_id": str}
)

prepared_index = prepared.set_index(
    "product_id",
    drop=False
)


# =====================================
# 3. MATCH PRODUCTS WITH ROOMS
# =====================================

room_to_products = {}

unmatched_items = 0
invalid_room_links = 0

for item_path, room_paths in item_to_room.items():

    # Extract product ID from image filename
    product_id = Path(item_path).stem

    if product_id not in products:
        unmatched_items += 1
        continue

    for room_path in room_paths:

        full_room_path = ROOT / room_path

        if not full_room_path.is_file():
            invalid_room_links += 1
            continue

        room_to_products.setdefault(
            room_path, set()
        ).add(product_id)


# =====================================
# 4. PREPARE ROOM METADATA
# =====================================

room_rows = []
product_rows = []

for room_path, listed_items in room_to_items.items():

    full_room_path = ROOT / room_path

    # Ignore unavailable room photographs
    if not full_room_path.is_file():
        continue

    product_ids = sorted(
        room_to_products.get(room_path, set())
    )

    # Create readable room name
    room_name = Path(room_path).stem

    room_name = room_name.replace("ikea-", "")
    room_name = room_name.split("__")[0]
    room_name = room_name.replace("-", " ").title()

    room_rows.append({

        "room_path": room_path,
        "room_name": room_name,
        "listed_item_count": len(listed_items),
        "matched_product_count": len(product_ids)

    })

    # Connect each room with its products
    for product_id in product_ids:

        details = products[product_id]

        product_info = prepared_index.loc[product_id]

        product_rows.append({

            "room_path": room_path,
            "room_name": room_name,

            "product_id": product_id,
            "name": details.get("name", ""),
            "category": details.get("type", ""),
            "color": details.get("color", ""),
            "description": details.get("desc", ""),

            "image_path": product_info["resolved_image_path"],
            "thumbnail_path": product_info["thumbnail_path"]

        })


# =====================================
# 5. CREATE DATAFRAMES
# =====================================

room_df = pd.DataFrame(room_rows)
room_products_df = pd.DataFrame(product_rows)


# =====================================
# 6. SAVE FILES
# =====================================

room_df.to_csv(
    ROOT / "room_metadata.csv",
    index=False,
    encoding="utf-8-sig"
)

room_products_df.to_csv(
    ROOT / "room_products.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 7. DISPLAY SUMMARY
# =====================================

print("\nROOM DATA PREPARATION COMPLETE")
print("=" * 50)

print("Total room records:", len(room_to_items))
print("Accessible rooms:", len(room_df))
print("Invalid room paths:", len(room_to_items) - len(room_df))

print("Room-product relationships:", len(room_products_df))

print(
    "Unique products with accessible room relationships:",
    room_products_df["product_id"].nunique()
)

print("Unmatched furniture image records:", unmatched_items)
print("Invalid room associations:", invalid_room_links)

print("\nSaved files:")
print("room_metadata.csv")
print("room_products.csv")

print("\nROOMS WITH MOST MATCHED PRODUCTS")

print(
    room_df.sort_values(
        "matched_product_count",
        ascending=False
    )[
        ["room_name", "matched_product_count"]
    ].head(10).to_string(index=False)
)