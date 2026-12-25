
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
DATA_DIR = PROJECT / "brand_data_external"

PHOTOS_ROOT = Path(
    r"D:\desktop\DL project\egypt-car-price-collector-v35-image-capture-f430305b\egypt-car-price-collector-v35-image-capture\data\collection\photos"
)

# ==========================================
# SETTINGS
# ==========================================

BATCH_SIZE = 8

SPLITS = ["train", "val", "test"]

LABELS = [
    "an exterior photograph of a car",
    "an interior photograph of a car showing its seats and dashboard",
]

# REVIEW is based on the difference between the two scores.
REVIEW_MARGIN = 15.0

# ==========================================
# START
# ==========================================

print("=" * 60)
print("FULL DATASET EXTERIOR / INTERIOR CLASSIFICATION")
print("=" * 60)

if not torch.cuda.is_available():
    print("WARNING: CUDA is not available. Using CPU.")
    device = -1
else:
    device = 0
    print("GPU:", torch.cuda.get_device_name(0))

print("Loading CLIP model...")

classifier = pipeline(
    "zero-shot-image-classification",
    model="openai/clip-vit-base-patch32",
    device=device,
)

# ==========================================
# PROCESS EACH SPLIT
# ==========================================

for split in SPLITS:

    input_csv = DATA_DIR / f"{split}.csv"
    output_csv = DATA_DIR / f"{split}_clip_results.csv"

    print("\n" + "=" * 60)
    print("PROCESSING:", split.upper())
    print("=" * 60)

    if not input_csv.exists():
        raise FileNotFoundError(
            f"Missing input CSV: {input_csv}"
        )

    df = pd.read_csv(input_csv)
    df = df.drop_duplicates(subset=["image_path"])

    # --------------------------------------
    # RESUME SUPPORT
    # --------------------------------------

    completed = set()

    if output_csv.exists():
        old_results = pd.read_csv(output_csv)

        if "relative_path" in old_results.columns:
            completed = set(
                old_results["relative_path"]
                .dropna()
                .astype(str)
            )

    print("ALREADY CLASSIFIED:", len(completed))

    # --------------------------------------
    # COLLECT REMAINING IMAGES
    # --------------------------------------

    items = []

    for _, row in df.iterrows():

        relative_path = str(
            row["image_path"]
        ).replace("\\", "/")

        if relative_path in completed:
            continue

        image_path = PHOTOS_ROOT / relative_path

        if not image_path.is_file():
            continue

        items.append({
            "image_path": image_path,
            "relative_path": relative_path,
            "brand": str(row["brand"]),
            "listing_id": str(row["listing_id"]),
        })

    print("REMAINING IMAGES:", len(items))

    if not items:
        print("ALL IMAGES ALREADY CLASSIFIED.")
        continue

    # --------------------------------------
    # OUTPUT FILE
    # --------------------------------------

    file_exists = output_csv.exists()

    fields = [
        "brand",
        "listing_id",
        "image",
        "relative_path",
        "exterior_score",
        "interior_score",
        "prediction",
        "confidence",
        "margin",
        "status",
    ]

    with open(
        output_csv,
        "a",
        newline="",
        encoding="utf-8-sig",
    ) as output_file:

        writer = csv.DictWriter(
            output_file,
            fieldnames=fields,
        )

        if not file_exists:
            writer.writeheader()

        total = len(items)
        processed = 0

        # ----------------------------------
        # BATCH PROCESSING
        # ----------------------------------

        for start in range(0, total, BATCH_SIZE):

            batch = items[start:start + BATCH_SIZE]

            images = []
            valid_items = []

            # Load images
            for item in batch:

                try:
                    with Image.open(item["image_path"]) as img:
                        images.append(img.convert("RGB"))

                    valid_items.append(item)

                except Exception as error:

                    writer.writerow({
                        "brand": item["brand"],
                        "listing_id": item["listing_id"],
                        "image": item["image_path"].name,
                        "relative_path": item["relative_path"],
                        "exterior_score": "",
                        "interior_score": "",
                        "prediction": "ERROR",
                        "confidence": "",
                        "margin": "",
                        "status": str(error)[:200],
                    })

                    processed += 1

            if not images:
                output_file.flush()
                continue

            # Run CLIP
            try:

                predictions = classifier(
                    images,
                    candidate_labels=LABELS,
                )

                if (
                    len(images) == 1
                    and predictions
                    and isinstance(predictions[0], dict)
                ):
                    predictions = [predictions]

                for item, result in zip(
                    valid_items,
                    predictions,
                ):

                    scores = {
                        entry["label"]: float(entry["score"]) * 100
                        for entry in result
                    }

                    exterior_score = scores[LABELS[0]]
                    interior_score = scores[LABELS[1]]

                    if exterior_score > interior_score:
                        prediction = "EXTERIOR"
                    else:
                        prediction = "INTERIOR"

                    confidence = max(
                        exterior_score,
                        interior_score,
                    )

                    margin = abs(
                        exterior_score - interior_score
                    )

                    if margin >= REVIEW_MARGIN:
                        status = prediction
                    else:
                        status = "REVIEW"

                    writer.writerow({
                        "brand": item["brand"],
                        "listing_id": item["listing_id"],
                        "image": item["image_path"].name,
                        "relative_path": item["relative_path"],
                        "exterior_score": round(exterior_score, 2),
                        "interior_score": round(interior_score, 2),
                        "prediction": prediction,
                        "confidence": round(confidence, 2),
                        "margin": round(margin, 2),
                        "status": status,
                    })

                    processed += 1

            except Exception as error:

                print("BATCH ERROR:", error)

                for item in valid_items:

                    writer.writerow({
                        "brand": item["brand"],
                        "listing_id": item["listing_id"],
                        "image": item["image_path"].name,
                        "relative_path": item["relative_path"],
                        "exterior_score": "",
                        "interior_score": "",
                        "prediction": "ERROR",
                        "confidence": "",
                        "margin": "",
                        "status": str(error)[:200],
                    })

                    processed += 1

            output_file.flush()

            print(
                f"{split.upper()} PROGRESS: "
                f"{processed}/{total} "
                f"({processed / total * 100:.1f}%)"
            )

            images.clear()

    # --------------------------------------
    # SUMMARY
    # --------------------------------------

    results = pd.read_csv(output_csv)

    print("\n" + "-" * 50)
    print(split.upper(), "FINAL SUMMARY")
    print("-" * 50)

    print(results["status"].value_counts(dropna=False))

    print("TOTAL RESULTS:", len(results))
    print("OUTPUT:", output_csv)

# ==========================================
# FINISH
# ==========================================

print("\n" + "=" * 60)
print("ALL SPLITS CLASSIFICATION FINISHED")
print("=" * 60)

print("Original images were not modified.")
print("Original models were not modified.")
