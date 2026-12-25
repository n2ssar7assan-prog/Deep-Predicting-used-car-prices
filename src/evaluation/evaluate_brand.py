
import csv
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.paths import MODELS_DIR, RESULTS_DIR, BRAND_DATASET_DIR, resolve_image
from collections import defaultdict

import numpy as np
from PIL import Image, ImageFile

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# ==========================================
# PATHS
# ==========================================

PROJECT = Path(__file__).resolve().parent
DATA_DIR = BRAND_DATASET_DIR
CHECKPOINT = MODELS_DIR / "best_effnet_b0.pth"
OUTPUT_DIR = RESULTS_DIR

IMAGE_SIZE = 224
BATCH_SIZE = 24

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ==========================================
# DATASET
# ==========================================

class TestDataset(Dataset):

    def __init__(self, csv_path, class_to_idx):

        with open(
            csv_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:
            self.rows = list(csv.DictReader(f))

        self.class_to_idx = class_to_idx

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        if not self.rows:
            raise RuntimeError("TEST dataset is empty.")

        for row in self.rows:

            path = resolve_image(row, DATA_DIR)

            if not path.is_file():
                raise FileNotFoundError(path)

            if row["brand"] not in class_to_idx:
                raise ValueError(
                    f"Unknown brand: {row['brand']}"
                )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        image = Image.open(
            resolve_image(row, DATA_DIR)
        ).convert("RGB")

        image = self.transform(image)

        label = self.class_to_idx[row["brand"]]

        return image, label, row["listing_id"]


# ==========================================
# METRICS
# ==========================================

def calculate_metrics(y_true, y_pred, num_classes):

    matrix = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64
    )

    for true, pred in zip(y_true, y_pred):
        matrix[true, pred] += 1

    results = []

    for class_id in range(num_classes):

        tp = matrix[class_id, class_id]
        fp = matrix[:, class_id].sum() - tp
        fn = matrix[class_id, :].sum() - tp

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        support = int(matrix[class_id, :].sum())

        results.append({
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support
        })

    macro_f1 = np.mean([
        item["f1"] for item in results
    ])

    accuracy = float(
        np.mean(np.array(y_true) == np.array(y_pred))
    )

    return matrix, results, accuracy, float(macro_f1)


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 65)
    print("EFFICIENNET-B0 FINAL TEST")
    print("=" * 65)

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("DEVICE:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------
    # LOAD CHECKPOINT
    # --------------------------------------

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    classes = checkpoint["classes"]

    class_to_idx = {
        brand: i for i, brand in enumerate(classes)
    }

    num_classes = len(classes)

    print("CLASSES:", num_classes)
    print("BEST TRAINING EPOCH:", checkpoint["best_epoch"])

    # --------------------------------------
    # LOAD TEST DATA
    # --------------------------------------

    dataset = TestDataset(
        DATA_DIR / "test.csv",
        class_to_idx
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda"
    )

    print("TEST IMAGES:", len(dataset))

    # --------------------------------------
    # BUILD MODEL
    # --------------------------------------

    model = models.efficientnet_b0(weights=None)

    input_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        input_features,
        num_classes
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    # --------------------------------------
    # INFERENCE
    # --------------------------------------

    all_probs = []
    all_labels = []
    all_listing_ids = []

    with torch.no_grad():

        for batch_index, (images, labels, listing_ids) in enumerate(loader):

            images = images.to(DEVICE)

            with torch.amp.autocast(
                device_type="cuda",
                enabled=DEVICE.type == "cuda"
            ):
                logits = model(images)

            probabilities = torch.softmax(
                logits.float(),
                dim=1
            )

            all_probs.extend(
                probabilities.cpu().numpy()
            )

            all_labels.extend(labels.numpy())
            all_listing_ids.extend(listing_ids)

            if (batch_index + 1) % 5 == 0:
                print(
                    f"Processed batches: {batch_index + 1}"
                )

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # --------------------------------------
    # IMAGE LEVEL METRICS
    # --------------------------------------

    image_predictions = np.argmax(
        all_probs,
        axis=1
    )

    image_accuracy = float(
        np.mean(image_predictions == all_labels)
    )

    # --------------------------------------
    # LISTING LEVEL AGGREGATION
    # Average probabilities of all images
    # belonging to the same car.
    # --------------------------------------

    grouped = defaultdict(list)

    for probs, label, listing_id in zip(
        all_probs,
        all_labels,
        all_listing_ids
    ):
        grouped[listing_id].append((probs, int(label)))

    car_true = []
    car_pred = []
    prediction_rows = []

    for listing_id, items in grouped.items():

        labels_for_car = {
            item[1] for item in items
        }

        if len(labels_for_car) != 1:
            raise RuntimeError(
                f"Inconsistent labels: {listing_id}"
            )

        true_id = next(iter(labels_for_car))

        average_probs = np.mean(
            [item[0] for item in items],
            axis=0
        )

        predicted_id = int(
            np.argmax(average_probs)
        )

        confidence = float(
            average_probs[predicted_id]
        )

        car_true.append(true_id)
        car_pred.append(predicted_id)

        prediction_rows.append({
            "listing_id": listing_id,
            "true_brand": classes[true_id],
            "predicted_brand": classes[predicted_id],
            "correct": predicted_id == true_id,
            "confidence": round(confidence, 5),
            "images_used": len(items)
        })

    # --------------------------------------
    # FINAL METRICS
    # --------------------------------------

    matrix, class_metrics, car_accuracy, macro_f1 = (
        calculate_metrics(
            car_true,
            car_pred,
            num_classes
        )
    )

    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)

    print("TEST IMAGES:", len(all_labels))
    print("TEST CARS:", len(car_true))

    print(
        f"IMAGE ACCURACY: {image_accuracy * 100:.2f}%"
    )

    print(
        f"CAR ACCURACY: {car_accuracy * 100:.2f}%"
    )

    print(
        f"CAR MACRO F1: {macro_f1 * 100:.2f}%"
    )

    print("\nPER BRAND RESULTS")
    print("-" * 75)

    for brand, metrics in zip(classes, class_metrics):

        print(
            f"{brand:15} | "
            f"Cars: {metrics['support']:2} | "
            f"Precision: {metrics['precision'] * 100:6.2f}% | "
            f"Recall: {metrics['recall'] * 100:6.2f}% | "
            f"F1: {metrics['f1'] * 100:6.2f}%"
        )

    # --------------------------------------
    # SAVE CAR PREDICTIONS
    # --------------------------------------

    predictions_file = OUTPUT_DIR / "test_car_predictions.csv"

    with open(
        predictions_file,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(prediction_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(prediction_rows)

    # --------------------------------------
    # SAVE CLASS METRICS
    # --------------------------------------

    metrics_file = OUTPUT_DIR / "test_brand_metrics.csv"

    with open(
        metrics_file,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "brand",
                "cars",
                "precision",
                "recall",
                "f1"
            ]
        )

        writer.writeheader()

        for brand, metrics in zip(classes, class_metrics):

            writer.writerow({
                "brand": brand,
                "cars": metrics["support"],
                "precision": round(metrics["precision"], 5),
                "recall": round(metrics["recall"], 5),
                "f1": round(metrics["f1"], 5)
            })

    # --------------------------------------
    # SAVE CONFUSION MATRIX
    # --------------------------------------

    matrix_file = OUTPUT_DIR / "confusion_matrix.csv"

    with open(
        matrix_file,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.writer(f)
        writer.writerow(["true/predicted"] + classes)

        for brand, row in zip(classes, matrix):
            writer.writerow([brand] + row.tolist())

    print("\n" + "=" * 65)
    print("TEST FINISHED")
    print("=" * 65)

    print("PREDICTIONS:", predictions_file)
    print("BRAND METRICS:", metrics_file)
    print("CONFUSION MATRIX:", matrix_file)

    print("\nTEST was used only for final evaluation.")


if __name__ == "__main__":
    main()
