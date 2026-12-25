import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(r"D:\desktop\DL project\egypt-car-price-collector-v35-image-capture-f430305b\egypt-car-price-collector-v35-image-capture\data\collection\photos")
csv = Path("car_price/brand_data/train.csv")
df = pd.read_csv(csv).sample(12, random_state=42)

W, H = 320, 240
sheet = Image.new("RGB", (W*4, H*3), "white")
draw = ImageDraw.Draw(sheet)
font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)

for i, (_, row) in enumerate(df.iterrows()):
    path = root / row["image_path"]
    img = Image.open(path).convert("RGB")
    img.thumbnail((W-10, H-45))
    x, y = (i % 4)*W, (i // 4)*H
    sheet.paste(img, (x+(W-img.width)//2, y+5))
    draw.text((x+5, y+H-35), f'{row["brand"]} | {row["listing_id"]}', fill="black", font=font)

out = Path("car_price/brand_data/sample_images.jpg")
sheet.save(out, quality=90)
print("SAVED:", out.resolve())
