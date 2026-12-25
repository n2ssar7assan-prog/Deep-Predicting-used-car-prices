import pandas as pd
import torch
from torch.utils.data import DataLoader
from train_brand import DATA, OUT, DEVICE, BrandDataset, BrandNet, evaluate

classes = sorted(pd.read_csv(DATA / "classes.csv")["brand"].tolist())

checkpoint = torch.load(OUT, map_location=DEVICE, weights_only=True)
model = BrandNet(len(classes)).to(DEVICE)
model.load_state_dict(checkpoint["state"])

for split in ["train", "val", "test"]:
    ds = BrandDataset(DATA / f"{split}.csv", classes, train=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    acc, f1, _, _ = evaluate(model, loader, classes)
    print(f"{split.upper()} | Accuracy: {acc*100:.2f}% | Macro F1: {f1*100:.2f}%")

