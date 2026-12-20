import pandas as pd

from pathlib import Path


# =====================================
# 1. PROJECT PATHS
# =====================================

ROOT = Path(__file__).resolve().parent

ROOM_METADATA_FILE = ROOT / "room_metadata.csv"
ROOM_PRODUCTS_FILE = ROOT / "room_products.csv"


# =====================================
# 2. LOAD ROOM DATA
# =====================================

def load_room_data():

    rooms = pd.read_csv(
        ROOM_METADATA_FILE
    )

    room_products = pd.read_csv(
        ROOM_PRODUCTS_FILE,
        dtype={"product_id": str}
    )

    # Handle missing values
    for column in [
        "room_name",
        "room_path"
    ]:
        rooms[column] = rooms[column].fillna("")

    for column in [
        "room_name",
        "room_path",
        "product_id",
        "name",
        "category",
        "color",
        "description",
        "image_path",
        "thumbnail_path"
    ]:
        room_products[column] = (
            room_products[column].fillna("")
        )

    return rooms, room_products


# =====================================
# 3. GET AVAILABLE ROOMS
# =====================================

def get_available_rooms():

    rooms, _ = load_room_data()

    return rooms.to_dict("records")


# =====================================
# 4. GET ROOM DETAILS
# =====================================

def get_room_details(room_path):

    rooms, _ = load_room_data()

    selected = rooms[
        rooms["room_path"] == room_path
    ]

    if selected.empty:

        raise ValueError(
            "Selected room was not found."
        )

    return selected.iloc[0].to_dict()


# =====================================
# 5. GET ROOM IMAGE
# =====================================

def get_room_image(room_path):

    image_path = ROOT / room_path

    if not image_path.is_file():
        return None

    return image_path


# =====================================
# 6. GET PRODUCTS IN A ROOM
# =====================================

def get_room_products(
    room_path,
    category=None,
    search=None
):

    _, room_products = load_room_data()

    results = room_products[
        room_products["room_path"] == room_path
    ].copy()

    # Filter by category
    if category and category != "All categories":

        results = results[
            results["category"] == category
        ]

    # Search products
    if search:

        query = str(search).strip()

        columns = [
            "product_id",
            "name",
            "category",
            "color",
            "description"
        ]

        mask = pd.Series(
            False,
            index=results.index
        )

        for column in columns:

            mask |= results[column].astype(str).str.contains(
                query,
                case=False,
                regex=False,
                na=False
            )

        results = results[mask]

    return results.reset_index(drop=True)


# =====================================
# 7. GET ROOM CATEGORIES
# =====================================

def get_room_categories(room_path):

    results = get_room_products(room_path)

    return sorted(
        results["category"].unique().tolist()
    )


# =====================================
# 8. SUMMARY
# =====================================

if __name__ == "__main__":

    rooms, room_products = load_room_data()

    print("\nROOM EXPLORER")
    print("=" * 45)

    print("Available rooms:", len(rooms))

    print(
        "Room-product relationships:",
        len(room_products)
    )

    print(
        "Unique products:",
        room_products["product_id"].nunique()
    )

    # Select a sample room
    sample = rooms.iloc[0]

    room_path = sample["room_path"]

    print("\nSAMPLE ROOM")
    print("=" * 45)

    print("Room:", sample["room_name"])

    print(
        "Room image:",
        get_room_image(room_path)
    )

    room_items = get_room_products(room_path)

    print(
        "Associated furniture:",
        len(room_items)
    )

    print("\nPRODUCTS IN THIS ROOM")

    print(
        room_items[
            [
                "product_id",
                "name",
                "category",
                "color"
            ]
        ].to_string(index=False)
    )