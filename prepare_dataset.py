import pickle
import csv
from pathlib import Path

# Main project directory
ROOT = Path(__file__).resolve().parent

IMAGE_FOLDER = ROOT / "images"
TEXT_FOLDER = ROOT / "text_data"

# Load product information
with open(TEXT_FOLDER / "products_dict.p", "rb") as f:
    products = pickle.load(f)

# Create an index of available images
image_index = {}

for image in IMAGE_FOLDER.rglob("*"):
    if image.is_file():
        image_index.setdefault(image.name.lower(), []).append(image)

rows = []

original_paths = 0
corrected_paths = 0
missing_images = 0
ambiguous_images = 0

for product_id, details in products.items():

    original_path = ROOT / details["img"]
    filename = Path(details["img"]).name.lower()

    resolved_path = ""
    status = ""

    # First, check the original image path
    if original_path.is_file():

        resolved_path = original_path.relative_to(ROOT).as_posix()
        status = "Original path"
        original_paths += 1

    else:

        matches = image_index.get(filename, [])

        if len(matches) == 1:

            resolved_path = matches[0].relative_to(ROOT).as_posix()
            status = "Path corrected"
            corrected_paths += 1

        elif len(matches) > 1:

            status = "Ambiguous path"
            ambiguous_images += 1

        else:

            status = "Image missing"
            missing_images += 1

    rows.append({
        "product_id": product_id,
        "name": details.get("name", ""),
        "category": details.get("type", ""),
        "color": details.get("color", ""),
        "size": details.get("size", ""),
        "description": details.get("desc", ""),
        "original_image_path": details.get("img", ""),
        "resolved_image_path": resolved_path,
        "image_status": status
    })

# Save the prepared metadata
output_file = ROOT / "prepared_products.csv"

with open(output_file, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nDATASET PREPARATION COMPLETE")
print("=" * 45)

print("Total products:", len(products))
print("Original paths working:", original_paths)
print("Paths corrected:", corrected_paths)
print("Images missing:", missing_images)
print("Ambiguous paths:", ambiguous_images)

print("\nSaved:", output_file.name)