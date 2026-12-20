import torch
import open_clip
import numpy as np
import pandas as pd

from PIL import Image
from pathlib import Path
from tqdm import tqdm


# ======================================
# 1. PROJECT CONFIGURATION
# ======================================

ROOT = Path(__file__).resolve().parent

CSV_FILE = ROOT / "prepared_products.csv"
FEATURE_FOLDER = ROOT / "features"

FEATURE_FOLDER.mkdir(exist_ok=True)

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

BATCH_SIZE = 16

DEVICE = "cpu"


# ======================================
# 2. LOAD PRODUCT METADATA
# ======================================

df = pd.read_csv(
    CSV_FILE,
    dtype={"product_id": str}
)

df["resolved_image_path"] = (
    df["resolved_image_path"].fillna("").astype(str)
)

df = df[
    df["resolved_image_path"].str.strip() != ""
].copy()

df = df.reset_index(drop=True)

print("Products available:", len(df))


# ======================================
# 3. LOAD PRETRAINED CLIP MODEL
# ======================================

print("\nLoading CLIP model...")
print("Model:", MODEL_NAME)
print("Pretrained weights:", PRETRAINED)

model, _, preprocess = open_clip.create_model_and_transforms(
    MODEL_NAME,
    pretrained=PRETRAINED
)

model = model.to(DEVICE)
model.eval()

print("CLIP model loaded successfully!")


# ======================================
# 4. EXTRACT IMAGE EMBEDDINGS
# ======================================

all_embeddings = []
successful_metadata = []

failed_images = []

print("\nStarting CLIP feature extraction...")

for start in tqdm(
    range(0, len(df), BATCH_SIZE),
    desc="Processing furniture"
):

    batch_df = df.iloc[
        start:start + BATCH_SIZE
    ]

    batch_images = []
    batch_metadata = []

    for _, row in batch_df.iterrows():

        image_path = ROOT / row["resolved_image_path"]

        try:

            with Image.open(image_path) as img:

                img = img.convert("RGB")

                processed_image = preprocess(img)

                batch_images.append(processed_image)
                batch_metadata.append(row.to_dict())

        except Exception as e:

            failed_images.append({
                "product_id": row["product_id"],
                "image_path": str(image_path),
                "error": str(e)
            })

    if not batch_images:
        continue

    # Combine images into one batch
    image_batch = torch.stack(
        batch_images
    ).to(DEVICE)

    # Extract CLIP features
    with torch.inference_mode():

        image_features = model.encode_image(
            image_batch
        )

        # L2 normalisation
        image_features = torch.nn.functional.normalize(
            image_features,
            dim=-1
        )

    # Convert to NumPy
    embeddings = image_features.cpu().numpy()

    all_embeddings.append(embeddings)
    successful_metadata.extend(batch_metadata)


# ======================================
# 5. SAVE EMBEDDINGS
# ======================================

if not all_embeddings:
    raise RuntimeError(
        "No embeddings were generated. "
        "Check the image paths and model installation."
    )

clip_embeddings = np.concatenate(
    all_embeddings,
    axis=0
).astype(np.float32)

clip_metadata = pd.DataFrame(
    successful_metadata
)

np.save(
    FEATURE_FOLDER / "clip_embeddings.npy",
    clip_embeddings
)

clip_metadata.to_csv(
    FEATURE_FOLDER / "clip_metadata.csv",
    index=False,
    encoding="utf-8-sig"
)


# ======================================
# 6. SAVE FAILURE REPORT
# ======================================

if failed_images:

    pd.DataFrame(failed_images).to_csv(
        FEATURE_FOLDER / "clip_failed_images.csv",
        index=False
    )


# ======================================
# 7. DISPLAY RESULTS
# ======================================

print("\nCLIP FEATURE EXTRACTION COMPLETE")
print("=" * 45)

print("Products in original dataset:", len(df))

print("Successfully processed:", len(clip_metadata))

print("Failed images:", len(failed_images))

print("CLIP embedding shape:", clip_embeddings.shape)

print("\nSaved files:")
print("features/clip_embeddings.npy")
print("features/clip_metadata.csv")

if failed_images:
    print("features/clip_failed_images.csv")