import pandas as pd
from pathlib import Path

base = Path("car_price/brand_data")

for split in ["train", "val", "test"]:
    d = pd.read_csv(base / f"{split}.csv")
    counts = d.groupby("listing_id").size()
    print(f"\n{split.upper()}")
    print(counts.value_counts().sort_index().to_string())
