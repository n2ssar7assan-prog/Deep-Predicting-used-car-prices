
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parent

CSV_PATH = PROJECT / "brand_data_external" / "exterior_full_results.csv"

PHOTOS_ROOT = Path(
    r"D:\desktop\DL project\egypt-car-price-collector-v35-image-capture-f430305b\egypt-car-price-collector-v35-image-capture\data\collection\photos"
)

OUTPUT_DIR = PROJECT / "brand_data_external" / "review_sheets"

THUMB_W = 190
THUMB_H = 125
TEXT_H = 55
COLS = 4
ROWS = 5
PER_SHEET = COLS * ROWS

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)
df = df[df["status"] == "REVIEW"].copy()
df = df.sort_values(["listing_id", "image"])

print("REVIEW IMAGES:", len(df))

for sheet_number, start in enumerate(
    range(0, len(df), PER_SHEET), 1
):
    batch = df.iloc[start:start + PER_SHEET]

    sheet = Image.new(
        "RGB",
        (
            COLS * THUMB_W,
            ROWS * (THUMB_H + TEXT_H)
        ),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for position, (_, row) in enumerate(batch.iterrows()):
        image_path = PHOTOS_ROOT / str(row["relative_path"])

        x = (position % COLS) * THUMB_W
        y = (position // COLS) * (THUMB_H + TEXT_H)

        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                img.thumbnail((THUMB_W - 8, THUMB_H - 8))

                px = x + (THUMB_W - img.width) // 2
                py = y + (THUMB_H - img.height) // 2

                sheet.paste(img, (px, py))

        except Exception as error:
            draw.text(
                (x + 5, y + 5),
                "IMAGE ERROR",
                fill="red"
            )

        text = (
            f"{row['brand']} | {row['listing_id']}\n"
            f"{row['image']} | {row['prediction']}\n"
            f"Confidence: {row['confidence']}%"
        )

        draw.text(
            (x + 5, y + THUMB_H),
            text,
            fill="black"
        )

    output_path = (
        OUTPUT_DIR / f"review_{sheet_number}.jpg"
    )

    sheet.save(output_path, quality=90)

    print("SAVED:", output_path)

print("ALL REVIEW SHEETS CREATED.")
