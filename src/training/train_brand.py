
import csv
import copy
import random
import time
from pathlib import Path
from collections import Counter, defaultdict

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.paths import MODELS_DIR, RESULTS_DIR, BRAND_DATASET_DIR, resolve_image

import numpy as np
from PIL import Image, ImageFile

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms

# =========================================================
# CONFIG
# =========================================================

PROJECT = Path(__file__).resolve().parent
DATA_DIR = BRAND_DATASET_DIR
OUTPUT_DIR = MODELS_DIR
CHECKPOINT = OUTPUT_DIR / "best_effnet_b0.pth"
HISTORY_FILE = RESULTS_DIR / "training_history.csv"

IMAGE_SIZE = 224
BATCH_SIZE = 24
EPOCHS = 30
HEAD_ONLY_EPOCHS = 2
PATIENCE = 7
NUM_WORKERS = 0

SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ImageFile.LOAD_TRUNCATED_IMAGES = True

# =========================================================
# REPRODUCIBILITY
# =========================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# =========================================================
# DATA
# =========================================================

class CarDataset(Dataset):

    def __init__(self, csv_path, class_to_idx, training=False):

        self.csv_path = Path(csv_path)
        self.class_to_idx = class_to_idx
        self.training = training

        with open(
            self.csv_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:
            self.rows = list(csv.DictReader(f))

        if not self.rows:
            raise RuntimeError(f"Empty dataset: {csv_path}")

        for row in self.rows:

            if row["brand"] not in class_to_idx:
                raise ValueError(
                    f"Unknown brand: {row['brand']}"
                )

            image_path = resolve_image(row, DATA_DIR)

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

        if training:

            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(
                    IMAGE_SIZE,
                    scale=(0.80, 1.0)
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.10
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

        else:

            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        image_path = resolve_image(row, DATA_DIR)

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(
                f"Could not read image: {image_path}"
            ) from e

        image = self.transform(image)

        label = self.class_to_idx[row["brand"]]

        return (
            image,
            label,
            row["listing_id"]
        )


# =========================================================
# METRICS
# =========================================================

def calculate_macro_f1(y_true, y_pred, num_classes):

    scores = []

    for class_id in range(num_classes):

        tp = sum(
            1 for a, b in zip(y_true, y_pred)
            if a == class_id and b == class_id
        )

        fp = sum(
            1 for a, b in zip(y_true, y_pred)
            if a != class_id and b == class_id
        )

        fn = sum(
            1 for a, b in zip(y_true, y_pred)
            if a == class_id and b != class_id
        )

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        scores.append(f1)

    return float(np.mean(scores))


def aggregate_by_listing(probabilities, labels, listing_ids):

    grouped = defaultdict(list)

    for probs, label, listing_id in zip(
        probabilities,
        labels,
        listing_ids
    ):
        grouped[listing_id].append((probs, label))

    car_true = []
    car_pred = []

    for listing_id, items in grouped.items():

        true_labels = {item[1] for item in items}

        if len(true_labels) != 1:
            raise RuntimeError(
                f"Inconsistent labels for listing {listing_id}"
            )

        average_probs = np.mean(
            [item[0] for item in items],
            axis=0
        )

        car_true.append(next(iter(true_labels)))
        car_pred.append(int(np.argmax(average_probs)))

    return car_true, car_pred


# =========================================================
# VALIDATION
# =========================================================

def evaluate(model, loader, criterion, num_classes):

    model.eval()

    total_loss = 0
    total_images = 0

    all_probabilities = []
    all_labels = []
    all_listing_ids = []

    with torch.no_grad():

        for images, labels, listing_ids in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.amp.autocast(
                device_type="cuda",
                enabled=DEVICE.type == "cuda"
            ):

                logits = model(images)
                loss = criterion(logits, labels)

            probabilities = torch.softmax(
                logits.float(),
                dim=1
            )

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_images += batch_size

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_labels.extend(labels.cpu().numpy())
            all_listing_ids.extend(listing_ids)

    image_predictions = np.argmax(
        np.array(all_probabilities),
        axis=1
    )

    image_accuracy = float(
        np.mean(image_predictions == np.array(all_labels))
    )

    car_true, car_pred = aggregate_by_listing(
        all_probabilities,
        all_labels,
        all_listing_ids
    )

    car_accuracy = float(
        np.mean(np.array(car_true) == np.array(car_pred))
    )

    car_macro_f1 = calculate_macro_f1(
        car_true,
        car_pred,
        num_classes
    )

    return {
        "loss": total_loss / total_images,
        "image_accuracy": image_accuracy,
        "car_accuracy": car_accuracy,
        "car_macro_f1": car_macro_f1,
        "cars": len(car_true)
    }


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 65)
    print("EFFICIENNET-B0 BRAND TRAINING")
    print("=" * 65)

    print("DEVICE:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(DATA_DIR)

    if CHECKPOINT.exists():
        raise FileExistsError(
            f"Checkpoint already exists:\n{CHECKPOINT}\n"
            "Rename it or choose a new output filename."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------
    # CLASSES
    # -----------------------------------------------------

    with open(
        DATA_DIR / "classes.csv",
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        class_rows = list(csv.DictReader(f))

    classes = [
        row["brand"]
        for row in sorted(
            class_rows,
            key=lambda x: int(x["class_id"])
        )
    ]

    class_to_idx = {
        brand: index
        for index, brand in enumerate(classes)
    }

    num_classes = len(classes)

    print("\nCLASSES:", num_classes)

    for index, brand in enumerate(classes):
        print(index, brand)

    # -----------------------------------------------------
    # DATASETS
    # -----------------------------------------------------

    train_dataset = CarDataset(
        DATA_DIR / "train.csv",
        class_to_idx,
        training=True
    )

    val_dataset = CarDataset(
        DATA_DIR / "val.csv",
        class_to_idx,
        training=False
    )

    print("\nTRAIN IMAGES:", len(train_dataset))
    print("VAL IMAGES:", len(val_dataset))

    # -----------------------------------------------------
    # CLASS BALANCING
    # -----------------------------------------------------

    class_counts = Counter(
        row["brand"]
        for row in train_dataset.rows
    )

    print("\nTRAIN CLASS COUNTS:")

    for brand in classes:
        print(f"{brand}: {class_counts[brand]}")

    sample_weights = []

    for row in train_dataset.rows:

        count = class_counts[row["brand"]]

        sample_weights.append(1.0 / count)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    # -----------------------------------------------------
    # DATALOADERS
    # -----------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda"
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda"
    )

    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------

    print("\nLoading pretrained EfficientNet-B0...")

    weights = models.EfficientNet_B0_Weights.DEFAULT

    model = models.efficientnet_b0(weights=weights)

    input_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        input_features,
        num_classes
    )

    model = model.to(DEVICE)

    # -----------------------------------------------------
    # FREEZE BACKBONE INITIALLY
    # -----------------------------------------------------

    for parameter in model.features.parameters():
        parameter.requires_grad = False

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=DEVICE.type == "cuda"
    )

    scheduler = None

    # -----------------------------------------------------
    # TRAINING
    # -----------------------------------------------------

    best_car_accuracy = -1
    best_macro_f1 = -1
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    print("\nStarting training...")

    for epoch in range(1, EPOCHS + 1):

        start_time = time.time()

        # Unfreeze complete model after head warm-up.
        if epoch == HEAD_ONLY_EPOCHS + 1:

            print("\nUnfreezing complete EfficientNet backbone...")

            for parameter in model.features.parameters():
                parameter.requires_grad = True

            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": model.features.parameters(),
                        "lr": 0.0001
                    },
                    {
                        "params": model.classifier.parameters(),
                        "lr": 0.0005
                    }
                ],
                weight_decay=0.0001
            )

            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=0.5,
                patience=2
            )

        model.train()

        if epoch <= HEAD_ONLY_EPOCHS:
            model.features.eval()

        running_loss = 0
        correct = 0
        total = 0

        for images, labels, _ in train_loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type="cuda",
                enabled=DEVICE.type == "cuda"
            ):

                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            batch_size = labels.size(0)

            running_loss += loss.item() * batch_size

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

        train_loss = running_loss / total
        train_accuracy = correct / total

        # -------------------------------------------------
        # VALIDATION
        # -------------------------------------------------

        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            num_classes
        )

        if scheduler is not None:
            scheduler.step(val_metrics["car_accuracy"])

        elapsed = time.time() - start_time

        print("\n" + "-" * 65)

        print(f"EPOCH: {epoch}/{EPOCHS}")

        print(f"TRAIN LOSS: {train_loss:.4f}")
        print(f"TRAIN IMAGE ACC: {train_accuracy * 100:.2f}%")

        print(f"VAL LOSS: {val_metrics['loss']:.4f}")

        print(
            f"VAL IMAGE ACC: "
            f"{val_metrics['image_accuracy'] * 100:.2f}%"
        )

        print(
            f"VAL CAR ACC: "
            f"{val_metrics['car_accuracy'] * 100:.2f}%"
        )

        print(
            f"VAL CAR MACRO F1: "
            f"{val_metrics['car_macro_f1'] * 100:.2f}%"
        )

        print("VAL CARS:", val_metrics["cars"])
        print(f"TIME: {elapsed:.1f}s")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_image_accuracy": train_accuracy,
            "val_loss": val_metrics["loss"],
            "val_image_accuracy": val_metrics["image_accuracy"],
            "val_car_accuracy": val_metrics["car_accuracy"],
            "val_car_macro_f1": val_metrics["car_macro_f1"]
        })

        # -------------------------------------------------
        # SAVE BEST MODEL
        # -------------------------------------------------

        current_acc = val_metrics["car_accuracy"]
        current_f1 = val_metrics["car_macro_f1"]

        improved = (
            current_acc > best_car_accuracy
            or (
                current_acc == best_car_accuracy
                and current_f1 > best_macro_f1
            )
        )

        if improved:

            best_car_accuracy = current_acc
            best_macro_f1 = current_f1
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                {
                    "model_name": "efficientnet_b0",
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "num_classes": num_classes,
                    "image_size": IMAGE_SIZE,
                    "best_epoch": best_epoch,
                    "val_car_accuracy": best_car_accuracy,
                    "val_car_macro_f1": best_macro_f1
                },
                CHECKPOINT
            )

            print("\n*** NEW BEST MODEL SAVED ***")

        else:

            epochs_without_improvement += 1

        print(
            f"BEST VAL CAR ACC: "
            f"{best_car_accuracy * 100:.2f}% "
            f"(epoch {best_epoch})"
        )

        if epochs_without_improvement >= PATIENCE:

            print("\nEARLY STOPPING")
            break

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # -----------------------------------------------------
    # SAVE TRAINING HISTORY
    # -----------------------------------------------------

    if history:

        with open(
            HISTORY_FILE,
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(history[0].keys())
            )

            writer.writeheader()
            writer.writerows(history)

    # -----------------------------------------------------
    # FINAL REPORT
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("TRAINING FINISHED")
    print("=" * 65)

    print("BEST EPOCH:", best_epoch)

    print(
        "BEST VAL CAR ACC:",
        f"{best_car_accuracy * 100:.2f}%"
    )

    print(
        "BEST VAL CAR MACRO F1:",
        f"{best_macro_f1 * 100:.2f}%"
    )

    print("CHECKPOINT:", CHECKPOINT)
    print("HISTORY:", HISTORY_FILE)

    print("\nTEST DATA WAS NOT USED.")
    print("OLD MODELS WERE NOT MODIFIED.")


if __name__ == "__main__":
    main()
