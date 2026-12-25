
import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw

DATA = Path("car_price/brand_data_external")

PHOTOS_ROOT = Path(
    r"D:\desktop\DL project\egypt-car-price-collector-v35-image-capture-f430305b\egypt-car-price-collector-v35-image-capture\data\collection\photos"
)

OUTPUT = DATA / "samples_check.jpg"

df = pd.read_csv(DATA / "train.csv")

ids = df["listing_id"].drop_duplicates().sample(
    min(5, df["listing_id"].nunique()),
    random_state=42
)

thumb_w = 240
thumb_h = 180
label_h = 35

rows = []

for listing_id in ids:
    car = df[df["listing_id"] == listing_id].copy()

    car["photo_number"] = car["image_path"].map(
        lambda p: int(Path(p).stem)
        if Path(p).stem.isdigit() else 999
    )

    car = car.sort_values("photo_number")

    loaded = []

    print(f"\n{listing_id} | {car['brand'].iloc[0]}")

    for _, item in car.iterrows():
        path = PHOTOS_ROOT / Path(item["image_path"])

        try:
            img = Image.open(path).convert("RGB")
            img.thumbnail((thumb_w, thumb_h))

            loaded.append((
                img.copy(),
                item["brand"],
                path.stem
            ))

        except Exception as e:
            print("MISSING / ERROR:", path)

    print("LOADED IMAGES:", len(loaded))
    rows.append((listing_id, car["brand"].iloc[0], loaded))

canvas = Image.new(
    "RGB",
    (6 * thumb_w, 5 * (thumb_h + label_h)),
    "white"
)

draw = ImageDraw.Draw(canvas)

total_loaded = 0
total_missing = 0

for row, (listing_id, brand, images) in enumerate(rows):

    total_loaded += len(images)

    for col, (img, img_brand, number) in enumerate(images[:6]):
        x = col * thumb_w
        y = row * (thumb_h + label_h)

        canvas.paste(img, (x, y))

        draw.text(
            (x + 5, y + thumb_h + 5),
            f"{brand} | {number}",
            fill="black"
        )

    total_missing += max(0, len(
        df[df["listing_id"] == listing_id]
    ) - len(images))

canvas.save(OUTPUT)

print("\n==============================")
print("TOTAL LOADED:", total_loaded)
print("TOTAL MISSING:", total_missing)
print("SAVED:", OUTPUT)
print("==============================")
