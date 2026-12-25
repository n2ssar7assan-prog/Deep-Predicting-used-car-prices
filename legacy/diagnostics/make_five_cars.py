import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(r"D:\desktop\DL project\egypt-car-price-collector-v35-image-capture-f430305b\egypt-car-price-collector-v35-image-capture\data\collection\photos")

d = pd.read_csv("car_price/brand_data/train.csv")
d["num"] = d["image_path"].map(lambda p: int(Path(p).stem))

full = d.groupby("listing_id").filter(lambda x: len(x) == 12)
ids = full["listing_id"].drop_duplicates().sample(5, random_state=42)

W, H = 220, 180
sheet = Image.new("RGB", (W*6, H*10), "white")
draw = ImageDraw.Draw(sheet)

for r, listing_id in enumerate(ids):
    x = full[full.listing_id == listing_id].sort_values("num")

    for _, row in x.iterrows():
        n = int(row["num"])
        img = Image.open(root / row["image_path"]).convert("RGB")
        img.thumbnail((W-8, H-35))

        col = n % 6
        line = r*2 + n//6
        px, py = col*W, line*H

        sheet.paste(img, (px+(W-img.width)//2, py))
        draw.text((px+4, py+H-25), f'{listing_id} - {n:02d}', fill="black")

out = Path("car_price/brand_data/five_cars.jpg")
sheet.save(out, quality=90)
print("SAVED:", out.resolve())
