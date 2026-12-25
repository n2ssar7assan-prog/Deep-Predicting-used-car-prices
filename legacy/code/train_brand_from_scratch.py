
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import classification_report, accuracy_score, f1_score
from common import SIZE, transform


# =========================
# PATHS AND CONFIGURATION
# =========================

BASE = Path(__file__).resolve().parent

# Use exterior-only dataset
DATA = BASE / "brand_data_external"

IMAGE_ROOT = Path(
    r"D:\desktop\DL project\egypt-car-price-collector-v35-image-capture-f430305b\egypt-car-price-collector-v35-image-capture\data\collection\photos"
)

# New checkpoint: never overwrite the old model
OUT = DATA / "best_brand_external.pth"

EPOCHS = 35
BATCH_SIZE = 32
LR = 0.001
SEED = 42
PATIENCE = 7
NUM_WORKERS = 0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# REPRODUCIBILITY
# =========================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =========================
# DATASET
# =========================

class BrandDataset(Dataset):

    def __init__(self, csv_path, classes, train=False):

        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: {csv_path}"
            )

        self.df = pd.read_csv(
            csv_path,
            encoding="utf-8-sig"
        ).reset_index(drop=True)

        self.label_map = {
            name: i for i, name in enumerate(classes)
        }

        self.tf = transform(train)

        if self.df.empty:
            raise ValueError(
                f"Dataset is empty: {csv_path}"
            )

        unknown = set(self.df["brand"]) - set(self.label_map)

        if unknown:
            raise ValueError(
                f"Unknown brands in {csv_path}: {unknown}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        path = IMAGE_ROOT / str(
            row["image_path"]
        ).replace("\\", "/")

        with Image.open(path) as im:
            image = self.tf(im.convert("RGB"))

        label = self.label_map[row["brand"]]

        return image, label, str(row["listing_id"])


# =========================
# CNN BLOCK
# =========================

def block(in_channels, out_channels):

    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2)
    )


# =========================
# BRAND CNN MODEL
# =========================

class BrandNet(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
            block(128, 256)
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)

        return x


# =========================
# CAR-LEVEL EVALUATION
# =========================

def evaluate(model, loader, classes):

    model.eval()

    rows = []

    with torch.no_grad():

        for images, labels, ids in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            outputs = model(images)

            preds = outputs.argmax(dim=1).cpu().tolist()

            rows.extend(
                zip(ids, preds, labels.tolist())
            )

    frame = pd.DataFrame(
        rows,
        columns=["id", "pred", "true"]
    )

    results = []

    # Combine all photos belonging to the same car
    for _, group in frame.groupby("id"):

        votes = np.bincount(
            group["pred"],
            minlength=len(classes)
        )

        true_label = int(group["true"].iloc[0])
        predicted_label = int(votes.argmax())

        results.append(
            (true_label, predicted_label)
        )

    y_true = [x[0] for x in results]
    y_pred = [x[1] for x in results]

    acc = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        average="macro",
        zero_division=0
    )

    return acc, macro_f1, y_true, y_pred


# =========================
# MAIN TRAINING
# =========================

def main():

    # Check required files
    required_files = [
        DATA / "train.csv",
        DATA / "val.csv",
        DATA / "test.csv",
        DATA / "classes.csv"
    ]

    for file in required_files:

        if not file.is_file():
            raise FileNotFoundError(
                f"Required file missing: {file}"
            )

    # Load classes
    classes = sorted(
        pd.read_csv(
            DATA / "classes.csv",
            encoding="utf-8-sig"
        )["brand"].tolist()
    )

    if len(classes) == 0:
        raise ValueError("No brand classes found.")

    # Load datasets
    train_ds = BrandDataset(
        DATA / "train.csv",
        classes,
        train=True
    )

    val_ds = BrandDataset(
        DATA / "val.csv",
        classes,
        train=False
    )

    test_ds = BrandDataset(
        DATA / "test.csv",
        classes,
        train=False
    )

    # Check that every training class has cars
    car_counts = (
        train_ds.df
        .drop_duplicates("listing_id")
        ["brand"]
        .value_counts()
        .to_dict()
    )

    missing_classes = [
        brand for brand in classes
        if car_counts.get(brand, 0) == 0
    ]

    if missing_classes:
        raise ValueError(
            f"Brands without training cars: {missing_classes}"
        )

    # Count photos per car
    image_counts = (
        train_ds.df["listing_id"]
        .value_counts()
        .to_dict()
    )

    # Balance brands and give each car equal total weight
    weights = [
        1.0 / car_counts[row["brand"]]
        / image_counts[row["listing_id"]]
        for _, row in train_ds.df.iterrows()
    ]

    sampler = WeightedRandomSampler(
        torch.DoubleTensor(weights),
        num_samples=len(weights),
        replacement=True
    )

    # DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda")
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda")
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda")
    )

    # Model
    model = BrandNet(
        num_classes=len(classes)
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.01
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    loss_fn = nn.CrossEntropyLoss()

    best_f1 = -1.0
    wait = 0

    # =========================
    # TRAINING INFORMATION
    # =========================

    print("=" * 50)
    print("EXTERIOR-ONLY BRAND TRAINING")
    print("=" * 50)

    print("DEVICE:", DEVICE)
    print("CLASSES:", len(classes))
    print("TRAIN IMAGES:", len(train_ds))
    print("VAL IMAGES:", len(val_ds))
    print("TEST IMAGES:", len(test_ds))

    print(
        "TRAIN CARS:",
        train_ds.df["listing_id"].nunique()
    )

    print(
        "VAL CARS:",
        val_ds.df["listing_id"].nunique()
    )

    print(
        "TEST CARS:",
        test_ds.df["listing_id"].nunique()
    )

    if DEVICE == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("OUTPUT MODEL:", OUT)
    print("=" * 50)

    # =========================
    # TRAINING LOOP
    # =========================

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for images, labels, _ in train_loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            outputs = model(images)

            loss = loss_fn(
                outputs,
                labels
            )

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += (
                loss.item() * len(labels)
            )

        # Validation at car level
        val_acc, val_f1, _, _ = evaluate(
            model,
            val_loader,
            classes
        )

        scheduler.step(val_f1)

        average_loss = (
            total_loss / len(train_ds)
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Val Accuracy: {val_acc * 100:.2f}% | "
            f"Val Macro F1: {val_f1 * 100:.2f}%"
        )

        # Save best model
        if val_f1 > best_f1:

            best_f1 = val_f1
            wait = 0

            torch.save(
                {
                    "state": model.state_dict(),
                    "classes": classes,
                    "size": SIZE,
                    "val_accuracy": val_acc,
                    "val_macro_f1": val_f1
                },
                OUT
            )

            print(
                "BEST MODEL SAVED:",
                OUT
            )

        else:

            wait += 1

            if wait >= PATIENCE:

                print("EARLY STOPPING")
                break

    # =========================
    # FINAL TEST
    # =========================

    if not OUT.is_file():
        raise RuntimeError(
            "Training finished without saving a checkpoint."
        )

    checkpoint = torch.load(
        OUT,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["state"]
    )

    test_acc, test_f1, y_true, y_pred = evaluate(
        model,
        test_loader,
        classes
    )

    print("\n========== FINAL TEST ==========")

    print(
        f"Test Accuracy: {test_acc * 100:.2f}%"
    )

    print(
        f"Test Macro F1: {test_f1 * 100:.2f}%"
    )

    print("\nCLASSIFICATION REPORT:\n")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(classes))),
            target_names=classes,
            zero_division=0
        )
    )

    print("MODEL:", OUT)


if __name__ == "__main__":

    main()
