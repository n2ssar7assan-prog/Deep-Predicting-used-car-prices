
import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw
import math

DATA = Path("car_price/brand_data_external")

PHOTOS_ROOT = Path(
    r"D:\desktop\DL project\egypt-car-price-collector-v35-image-capture-f430305b\egypt-car-price-collector-v35-image-capture\data\collection\photos"
)

OUTPUT = DATA / "inspection_sheets"
OUTPUT.mkdir(exist_ok=True)

# Read all original listing IDs from the source manifest
manifest = PHOTOS_ROOT / "image_manifest.csv"
df = pd.read_csv(manifest)

print("COLUMNS:", df.columns.tolist())

# Use the prepared training listing IDs to ensure relevant cars
train = pd.read_csv(DATA / "train.csv")
selected = train[["listing_id", "brand"]].drop_duplicates()

selected = selected.sample(
    min(20, len(selected)),
    random_state=42
)

thumb_w = 220
thumb_h = 165
label_h = 28
columns = 4

for start in range(0, len(selected), 4):
    batch = selected.iloc[start:start + 4]
    cards = []

    for _, car in batch.iterrows():
        listing_id = car["listing_id"]
        brand = car["brand"]

        rows = df[
            df.astype(str).apply(
                lambda col: col.str.contains(
                    str(listing_id), regex=False
                )
            ).any(axis=1)
        ]

        images = []

        for _, item in rows.iterrows():
            values = item.astype(str).tolist()

            relative = next(
                (v for v in values
                 if str(listing_id) in v and
                 (".jpg" in v.lower() or ".jpeg" in v.lower() or ".png" in v.lower())),
                None
            )

            if not relative:
                continue

            path = PHOTOS_ROOT / relative

            try:
                number = int(Path(relative).stem)
            except ValueError:
                number = 999

            try:
                img = Image.open(path).convert("RGB")
                img.thumbnail((thumb_w, thumb_h))
                images.append((number, img.copy(), path.name))
            except Exception:
                print("ERROR:", path)

        images.sort(key=lambda x: x[0])

        print(
            f"{listing_id} | {brand} | "
            f"{len(images)} images"
        )

        cards.append((listing_id, brand, images))

    max_images = max(
        (len(images) for _, _, images in cards),
        default=1
    )

    rows_count = len(cards)
    sheet = Image.new(
        "RGB",
        (
            columns * thumb_w,
            rows_count * (thumb_h + label_h) *
            math.ceil(max_images / columns),
        ),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for card_index, (listing_id, brand, images) in enumerate(cards):
        for image_index, (number, img, filename) in enumerate(images):
            x = (image_index % columns) * thumb_w
            y = (
                card_index * math.ceil(max_images / columns)
                * (thumb_h + label_h)
                + (image_index // columns) * (thumb_h + label_h)
            )

            sheet.paste(img, (x, y))
            draw.text(
                (x + 4, y + thumb_h + 4),
                f"{brand} | {number} | {filename}",
                fill="black"
            )

    output_file = OUTPUT / f"sheet_{start // 4 + 1}.jpg"
    sheet.save(output_file)
    print("SAVED:", output_file)

print("\nINSPECTION COMPLETE")
