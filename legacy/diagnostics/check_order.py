import pandas as pd
from pathlib import Path

base = Path("car_price/brand_data")

for split in ["train", "val", "test"]:
    d = pd.read_csv(base / f"{split}.csv")
    d["photo_number"] = d["image_path"].map(
        lambda p: int(Path(p).stem)
    )

    g = d.groupby("listing_id")["photo_number"].agg(
        ["min", "max", "count"]
    )

    bad = (
        (g["min"] != 0) |
        (g["max"] != 11) |
        (g["count"] != 12)
    )

    print(
        f"{split.upper()}: {len(g)} cars | "
        f"irregular cars: {bad.sum()}"
    )
