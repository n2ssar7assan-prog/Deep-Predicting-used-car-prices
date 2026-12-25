import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(r"D:\desktop\DL project\egypt-car-price-collector-v35-image-capture-f430305b\egypt-car-price-collector-v35-image-capture\data\collection\photos")
d = pd.read_csv("car_price/brand_data/train.csv")
d = d[d.listing_id == 7334109]

sheet = Image.new("RGB", (800, 900), "white")
draw = ImageDraw.Draw(sheet)

for i, (_, row) in enumerate(d.iterrows()):
    img = Image.open(root / row["image_path"]).convert("RGB")
    img.thumbnail((260, 260))
    x, y = (i % 3) * 266, (i // 3) * 225
    sheet.paste(img, (x, y))
    draw.text((x+5, y+195), row["image_path"], fill="red")

sheet.save("car_price/brand_data/jetour_check.jpg")
print("DONE")
