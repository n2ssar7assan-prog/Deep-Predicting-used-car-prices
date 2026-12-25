
import csv
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from transformers import pipeline

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT = Path(__file__).resolve().parent

CSV_PATH = PROJECT / "brand_data_external" / "train.csv"

OUTPUT = (
    PROJECT
    / "brand_data_external"
    / "exterior_full_results.csv"
)

PHOTOS_ROOT = Path(
    r"D:\desktop\DL project\egypt-car-price-collector-v35-image-capture-f430305b\egypt-car-price-collector-v35-image-capture\data\collection\photos"
)

# ==========================================
# SETTINGS
# ==========================================

BATCH_SIZE = 8

# Confidence threshold for automatic classification
CONFIDENCE_THRESHOLD = 85.0

LABELS = [
    "an exterior photograph of a car",
    "an interior photograph of a car showing its seats and dashboard",
]

# ==========================================
# START
# ==========================================

print("=" * 60)
print("FULL EXTERIOR / INTERIOR IMAGE CLASSIFICATION")
print("=" * 60)

if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)
df = df.drop_duplicates(subset=["image_path"])

# Collect valid images
items = []

for _, row in df.iterrows():
    image_path = PHOTOS_ROOT / str(row["image_path"])

    if image_path.exists():
        items.append({
            "image_path": str(image_path),
            "relative_path": str(row["image_path"]),
            "brand": str(row["brand"]),
            "listing_id": str(row["listing_id"]),
        })

print(f"AVAILABLE IMAGES: {len(items)}")

if not items:
    raise RuntimeError("No images found.")

# ==========================================
# RESUME SUPPORT
# ==========================================

completed = set()

if OUTPUT.exists():
    old_results = pd.read_csv(OUTPUT)

    if "relative_path" in old_results.columns:
        completed = set(
            old_results["relative_path"].dropna().astype(str)
        )

print(f"ALREADY CLASSIFIED: {len(completed)}")

remaining = [
    item for item in items
    if item["relative_path"] not in completed
]

print(f"REMAINING IMAGES: {len(remaining)}")

if not remaining:
    print("ALL IMAGES HAVE ALREADY BEEN CLASSIFIED.")
    raise SystemExit

# ==========================================
# LOAD CLIP
# ==========================================

device = 0 if torch.cuda.is_available() else -1

print(f"DEVICE: {'CUDA' if device == 0 else 'CPU'}")
print("Loading CLIP model...")

classifier = pipeline(
    "zero-shot-image-classification",
    model="openai/clip-vit-base-patch32",
    device=device,
)

# ==========================================
# PROCESS IMAGES IN BATCHES
# ==========================================

file_exists = OUTPUT.exists()

with open(
    OUTPUT,
    "a",
    newline="",
    encoding="utf-8-sig"
) as output_file:

    writer = csv.DictWriter(
        output_file,
        fieldnames=[
            "brand",
            "listing_id",
            "image",
            "relative_path",
            "prediction",
            "confidence",
            "status",
        ],
    )

    if not file_exists:
        writer.writeheader()

    total = len(remaining)
    processed = 0

    for start in range(0, total, BATCH_SIZE):

        batch = remaining[start:start + BATCH_SIZE]

        images = []
        valid_items = []

        # Load images safely
        for item in batch:
            try:
                with Image.open(item["image_path"]) as img:
                    images.append(img.convert("RGB"))

                valid_items.append(item)

            except Exception as error:
                writer.writerow({
                    "brand": item["brand"],
                    "listing_id": item["listing_id"],
                    "image": Path(item["image_path"]).name,
                    "relative_path": item["relative_path"],
                    "prediction": "ERROR",
                    "confidence": "",
                    "status": str(error)[:200],
                })

                processed += 1

        output_file.flush()

        if not images:
            continue

        try:
            predictions_batch = classifier(
                images,
                candidate_labels=LABELS,
            )

            # Normalize single-image output if necessary
            if (
                len(images) == 1
                and predictions_batch
                and isinstance(predictions_batch[0], dict)
            ):
                predictions_batch = [predictions_batch]

            for item, predictions in zip(
                valid_items,
                predictions_batch
            ):

                best = predictions[0]

                confidence = round(
                    float(best["score"]) * 100,
                    1
                )

                if best["label"] == LABELS[0]:
                    raw_prediction = "EXTERIOR"
                else:
                    raw_prediction = "INTERIOR"

                if confidence >= CONFIDENCE_THRESHOLD:
                    status = raw_prediction
                else:
                    status = "REVIEW"

                writer.writerow({
                    "brand": item["brand"],
                    "listing_id": item["listing_id"],
                    "image": Path(item["image_path"]).name,
                    "relative_path": item["relative_path"],
                    "prediction": raw_prediction,
                    "confidence": confidence,
                    "status": status,
                })

                processed += 1

            output_file.flush()

        except Exception as error:
            print(f"BATCH ERROR: {error}")

            for item in valid_items:
                writer.writerow({
                    "brand": item["brand"],
                    "listing_id": item["listing_id"],
                    "image": Path(item["image_path"]).name,
                    "relative_path": item["relative_path"],
                    "prediction": "ERROR",
                    "confidence": "",
                    "status": str(error)[:200],
                })

                processed += 1

            output_file.flush()

        print(
            f"PROGRESS: {processed}/{total} "
            f"({processed / total * 100:.1f}%)"
        )

        # Release image memory
        images.clear()

# ==========================================
# SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("CLASSIFICATION FINISHED")
print(f"RESULT FILE: {OUTPUT}")

results = pd.read_csv(OUTPUT)

print("\nSTATUS SUMMARY:")
print(results["status"].value_counts(dropna=False))

print("\nTOTAL RESULTS:", len(results))
print("ORIGINAL IMAGES AND MODELS WERE NOT MODIFIED.")
print("=" * 60)
