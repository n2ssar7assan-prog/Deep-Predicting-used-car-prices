
import csv
import os
import shutil
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.paths import BRAND_DATASET_DIR, LEGACY_DIR
from collections import Counter

# ==========================================
# PATHS
# ==========================================

SOURCE_IMAGES = Path(os.environ.get(
    "COLLECTOR_IMAGES_ROOT",
    r"D:\desktop\DL project\egypt-car-price-collector-v35-image-capture-f430305b"
    r"\egypt-car-price-collector-v35-image-capture\data\collection\photos\images",
))

OLD_DATA = LEGACY_DIR / "datasets" / "brand_data_external"

OUTPUT = BRAND_DATASET_DIR

SPLITS = ["train", "val", "test"]

# ==========================================
# VALIDATION
# ==========================================

print("=" * 60)
print("PREPARE EXTERIOR BRAND DATASET V2")
print("=" * 60)

if not SOURCE_IMAGES.is_dir():
    raise FileNotFoundError(
        f"Source images folder not found:\n{SOURCE_IMAGES}"
    )

if not OLD_DATA.is_dir():
    raise FileNotFoundError(
        f"Classification results folder not found:\n{OLD_DATA}"
    )

if OUTPUT.exists():
    raise FileExistsError(
        f"\nOutput folder already exists:\n{OUTPUT}\n"
        "Nothing was overwritten. Rename or move the old folder first."
    )

for split in SPLITS:
    csv_file = OLD_DATA / f"{split}_clip_results.csv"
    if not csv_file.is_file():
        raise FileNotFoundError(f"Missing file: {csv_file}")

# ==========================================
# CHECK LISTING SPLITS
# ==========================================

listing_sets = {}

for split in SPLITS:
    with open(
        OLD_DATA / f"{split}_clip_results.csv",
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    listing_sets[split] = {
        row["listing_id"] for row in rows
    }

for i, first in enumerate(SPLITS):
    for second in SPLITS[i + 1:]:
        overlap = listing_sets[first] & listing_sets[second]

        if overlap:
            raise RuntimeError(
                f"Listing leakage between {first} and {second}: "
                f"{len(overlap)} listings"
            )

print("Listing split validation: PASSED")

# ==========================================
# CREATE DATASET
# ==========================================

OUTPUT.mkdir(parents=True)

summary = {}
all_brands = set()
total_copied = 0
total_missing = 0

for split in SPLITS:

    print("\n" + "=" * 60)
    print(f"PROCESSING: {split.upper()}")
    print("=" * 60)

    input_csv = OLD_DATA / f"{split}_clip_results.csv"

    with open(
        input_csv,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    exterior_rows = [
        row for row in rows
        if row.get("status", "").strip().upper() == "EXTERIOR"
    ]

    output_rows = []
    brand_images = Counter()
    brand_cars = {}

    for index, row in enumerate(exterior_rows, start=1):

        brand = row["brand"].strip()
        listing_id = row["listing_id"].strip()
        image_name = row["image"].strip()

        relative_source = row["relative_path"].replace("\\", "/")

        # CSV path starts with images/, but SOURCE_IMAGES
        # already points directly to the images folder.
        parts = Path(relative_source).parts

        if parts and parts[0].lower() == "images":
            parts = parts[1:]

        source_file = SOURCE_IMAGES.joinpath(*parts)

        if not source_file.is_file():
            total_missing += 1
            print(f"MISSING: {source_file}")
            continue

        # Keep images grouped by split, brand and listing.
        destination_dir = (
            OUTPUT / split / brand / listing_id
        )

        destination_dir.mkdir(parents=True, exist_ok=True)

        destination_file = destination_dir / image_name

        if destination_file.exists():
            raise FileExistsError(
                f"Duplicate destination file: {destination_file}"
            )

        shutil.copy2(source_file, destination_file)

        relative_destination = destination_file.relative_to(
            OUTPUT
        ).as_posix()

        output_rows.append({
            "image_path": str(destination_file.resolve()),
            "relative_path": relative_destination,
            "brand": brand,
            "listing_id": listing_id,
            "image": image_name,
            "split": split
        })

        brand_images[brand] += 1
        brand_cars.setdefault(brand, set()).add(listing_id)

        all_brands.add(brand)
        total_copied += 1

        if index % 250 == 0:
            print(f"Processed {index}/{len(exterior_rows)}")

    # Save split CSV.
    output_csv = OUTPUT / f"{split}.csv"

    columns = [
        "image_path",
        "relative_path",
        "brand",
        "listing_id",
        "image",
        "split"
    ]

    with open(
        output_csv,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(output_rows)

    summary[split] = {
        "images": len(output_rows),
        "cars": sum(len(v) for v in brand_cars.values()),
        "brands": len(brand_cars)
    }

    print(f"\nCOPIED IMAGES: {len(output_rows)}")
    print(f"UNIQUE CARS: {summary[split]['cars']}")
    print(f"BRANDS: {summary[split]['brands']}")
    print(f"SAVED: {output_csv}")

# ==========================================
# SAVE CLASSES
# ==========================================

classes = sorted(all_brands)

with open(
    OUTPUT / "classes.csv",
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:
    writer = csv.writer(f)
    writer.writerow(["brand", "class_id"])

    for class_id, brand in enumerate(classes):
        writer.writerow([brand, class_id])

# ==========================================
# SAVE SUMMARY
# ==========================================

with open(
    OUTPUT / "summary.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("EXTERIOR BRAND DATASET V2\n")
    f.write("=" * 40 + "\n")

    for split in SPLITS:
        info = summary[split]

        f.write(
            f"{split.upper()}: "
            f"{info['images']} images | "
            f"{info['cars']} cars | "
            f"{info['brands']} brands\n"
        )

    f.write(f"\nTOTAL COPIED: {total_copied}\n")
    f.write(f"MISSING IMAGES: {total_missing}\n")
    f.write(f"TOTAL BRANDS: {len(classes)}\n")

# ==========================================
# FINAL REPORT
# ==========================================

print("\n" + "=" * 60)
print("DATASET PREPARATION FINISHED")
print("=" * 60)

for split in SPLITS:
    info = summary[split]

    print(
        f"{split.upper():5} | "
        f"Images: {info['images']:4} | "
        f"Cars: {info['cars']:4} | "
        f"Brands: {info['brands']:2}"
    )

print("-" * 60)
print(f"TOTAL COPIED: {total_copied}")
print(f"MISSING: {total_missing}")
print(f"BRANDS: {len(classes)}")
print(f"OUTPUT: {OUTPUT}")

if total_missing:
    print("\nWARNING: Some images were missing. Review the output.")
else:
    print("\nALL EXTERIOR IMAGES COPIED SUCCESSFULLY.")

print("\nOriginal images and models were not modified.")
