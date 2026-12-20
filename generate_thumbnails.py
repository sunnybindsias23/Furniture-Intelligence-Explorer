import pandas as pd
from PIL import Image, ImageOps
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CSV_FILE = ROOT / "prepared_products.csv"
IMAGE_FOLDER = ROOT / "thumbnails"

# Create thumbnails folder
IMAGE_FOLDER.mkdir(exist_ok=True)

# Load prepared product information
df = pd.read_csv(CSV_FILE)

generated = 0
missing = 0
failed = 0

thumbnail_paths = []
thumbnail_status = []

print("Generating IKEA product thumbnails...")
print("-" * 45)

for _, row in df.iterrows():

    product_id = str(row["product_id"])
    image_path = ROOT / str(row["resolved_image_path"])

    thumbnail_name = f"{product_id}.jpg"
    thumbnail_path = IMAGE_FOLDER / thumbnail_name

    if not image_path.is_file():

        thumbnail_paths.append("")
        thumbnail_status.append("Source missing")
        missing += 1
        continue

    try:

        with Image.open(image_path) as img:

            # Correct image orientation
            img = ImageOps.exif_transpose(img)

            # Convert image to RGB or RGBA
            if img.mode not in ("RGB", "RGBA"):
                img = img.convert("RGBA")

            # Resize without cropping
            img.thumbnail(
                (224, 224),
                Image.Resampling.LANCZOS
            )

            # Create a square background
            canvas = Image.new(
                "RGB",
                (256, 256),
                (245, 245, 245)
            )

            # Centre the product image
            x = (256 - img.width) // 2
            y = (256 - img.height) // 2

            if img.mode == "RGBA":
                canvas.paste(img, (x, y), img)
            else:
                canvas.paste(img, (x, y))

            # Save thumbnail
            canvas.save(
                thumbnail_path,
                "JPEG",
                quality=90,
                optimize=True
            )

            thumbnail_paths.append(
                thumbnail_path.relative_to(ROOT).as_posix()
            )

            thumbnail_status.append("Generated")
            generated += 1

    except Exception as e:

        print(f"Error processing {product_id}: {e}")

        thumbnail_paths.append("")
        thumbnail_status.append("Processing error")
        failed += 1


# Update metadata CSV
df["thumbnail_path"] = thumbnail_paths
df["thumbnail_status"] = thumbnail_status

df.to_csv(
    CSV_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nTHUMBNAIL GENERATION COMPLETE")
print("=" * 45)

print("Total products:", len(df))
print("Thumbnails generated:", generated)
print("Source images missing:", missing)
print("Processing errors:", failed)

print("\nUpdated:", CSV_FILE.name)
print("Thumbnail folder:", IMAGE_FOLDER.name)