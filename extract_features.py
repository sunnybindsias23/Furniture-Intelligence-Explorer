import numpy as np
import pandas as pd

from PIL import Image
from skimage.feature import hog
from pathlib import Path
from tqdm import tqdm


# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

ROOT = Path(__file__).resolve().parent

CSV_FILE = ROOT / "prepared_products.csv"
FEATURE_FOLDER = ROOT / "features"

FEATURE_FOLDER.mkdir(exist_ok=True)


# --------------------------------
# 2. LOAD PRODUCT DATA
# --------------------------------

df = pd.read_csv(CSV_FILE)

df = df[
    df["thumbnail_path"].notna() &
    (df["thumbnail_path"].astype(str).str.strip() != "")
].copy()

print("Products to process:", len(df))


# --------------------------------
# 3. FEATURE EXTRACTION
# --------------------------------

colour_features = []
hog_features = []
metadata = []

failed = 0

for _, row in tqdm(df.iterrows(), total=len(df)):

    image_path = ROOT / row["thumbnail_path"]

    try:

        with Image.open(image_path) as img:

            img = img.convert("RGB")
            img = img.resize((128, 128))

            image_array = np.asarray(img)

            # ------------------------
            # A. COLOUR HISTOGRAM
            # ------------------------

            # Remove the light-grey padding added during
            # thumbnail generation from the colour calculation.

            background = np.array([245, 245, 245])

            mask = np.any(
                np.abs(
                    image_array.astype(np.int16) -
                    background
                ) > 3,
                axis=2
            )

            pixels = image_array[mask]

            if len(pixels) < 50:
                pixels = image_array.reshape(-1, 3)

            histogram = np.histogramdd(
                pixels.astype(np.float32),
                bins=(8, 8, 8),
                range=((0, 256), (0, 256), (0, 256))
            )[0]

            histogram = histogram.flatten()

            histogram = histogram / (
                histogram.sum() + 1e-8
            )

            colour_features.append(histogram)


            # ------------------------
            # B. HOG FEATURES
            # ------------------------

            grayscale = np.asarray(
                img.convert("L")
            )

            hog_feature = hog(
                grayscale,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                feature_vector=True
            )

            hog_features.append(hog_feature)


            # ------------------------
            # C. SAVE PRODUCT METADATA
            # ------------------------

            metadata.append({
                "product_id": row["product_id"],
                "name": row["name"],
                "category": row["category"],
                "color": row["color"],
                "thumbnail_path": row["thumbnail_path"]
            })

    except Exception as e:

        print(
            f"\nError processing {row['product_id']}: {e}"
        )

        failed += 1


# --------------------------------
# 4. CONVERT TO NUMPY ARRAYS
# --------------------------------

colour_features = np.array(
    colour_features,
    dtype=np.float32
)

hog_features = np.array(
    hog_features,
    dtype=np.float32
)

metadata_df = pd.DataFrame(metadata)


# --------------------------------
# 5. SAVE FEATURE FILES
# --------------------------------

np.save(
    FEATURE_FOLDER / "colour_histograms.npy",
    colour_features
)

np.save(
    FEATURE_FOLDER / "hog_features.npy",
    hog_features
)

metadata_df.to_csv(
    FEATURE_FOLDER / "feature_metadata.csv",
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------
# 6. DISPLAY RESULTS
# --------------------------------

print("\nFEATURE EXTRACTION COMPLETE")
print("=" * 45)

print("Successfully processed:", len(metadata_df))
print("Failed images:", failed)

print(
    "Colour histogram shape:",
    colour_features.shape
)

print(
    "HOG feature shape:",
    hog_features.shape
)

print("\nSaved files:")
print("features/colour_histograms.npy")
print("features/hog_features.npy")
print("features/feature_metadata.csv")