# The complete pipeline, from a photo to a price

One car, followed end to end. Every number and shape below is what the code in
this repository actually produces.

---

## Step 0 — the application starts

`python src/app.py` imports `src/app.py`, which does three things before serving
a single request:

1. `src/core/paths.py` resolves `PROJECT_ROOT` from its own location, so nothing
   depends on the current working directory.
2. `torch.load("models/best_image.pth")` → `CarPriceNet(sizes, use_image=True)`
   → `load_state_dict` → `.eval()`.
3. `torch.load("models/best_effnet_b0.pth")` → `efficientnet_b0(weights=None)`
   with `classifier[1]` replaced by `Linear(1280, 18)` → `load_state_dict` →
   `.eval()`.

Both models sit in memory. Device selection is `cuda` if available, else `cpu`,
per model.

---

## Step 1 — the browser asks what it may offer

```
GET /options
```

returns, straight out of the price checkpoint:

```json
{
  "use_image": true,
  "models": { "مرسيدس": ["C180", "C200", "E200", ...], ... },
  "transmission": ["مانيوال", "اتوماتيك"],
  "fuel": ["بنزين", "ديزل", "هجين", ...],
  "colour": ["آخر", "أبيض", "أحمر", ...]
}
```

The page fills three dropdowns and constrains the model list to the chosen brand.
Nothing here touches the classifier.

---

## Step 2 — the user uploads a photo, the brand is detected

```
POST /detect-brand      multipart/form-data, field name: file
```

1. Bytes are read into memory and opened with PIL, converted to RGB. A non-image
   returns HTTP 400.
2. `brand_transform`:
   `Resize(256) → CenterCrop(224) → ToTensor → Normalize(ImageNet)`
   → tensor `[1, 3, 224, 224]`.
3. `brand_net(tensor)` → logits `[1, 18]`.
4. `softmax(dim=1)` → `max` → `(confidence, index)`.
5. `brand_classes[index]` → an Arabic brand string.
6. `normalize_brand()` strips Unicode format characters, `brand_lookup` maps it
   into the price model's 57-brand vocabulary.

Response:

```json
{"brand": "شيفروليه", "confidence": 36.99}
```

`confidence` is the classifier's softmax probability for the winning class, not a
calibrated accuracy.

---

## Step 3 — the user completes the form

The brand is pre-filled from step 2 and can be corrected. The user picks a model
(only that brand's models are offered), then enters year and mileage and picks
transmission, fuel and colour.

---

## Step 4 — the price is predicted

```
POST /predict    multipart/form-data
                 file, brand, model, year, mileage_km, transmission, fuel, colour
```

**Validation, before any arithmetic:**

- the photo must open as an image, else HTTP 400
- `brand` must exist in `price_ck["vocab"]["brand"]`, else HTTP 400
- `model` must appear in `price_ck["models"][brand]`, else HTTP 400

**Categorical encoding:**

```python
cat = [[ vocab[c].get(value, 0) for c in CATS ]]
# CATS = ["brand", "model", "transmission", "fuel", "colour"]
```

Index 0 means "unknown" and is what an unseen value falls back to, so the model
is never asked for an embedding it does not have.

**Numeric encoding:**

```python
num = [[ (value − stats[c][0]) / stats[c][1] for c in NUMS ]]
# NUMS = ["year", "mileage_km"]
# stats = {"year": (2020.875, 5.114), "mileage_km": (82730.7, 70729.7)}
```

**Forward pass:**

```
image  [1,3,160,160] → CNN tower → [1,64]
cat    [1,5]         → 5 embeddings → concat → [1, Σemb]
num    [1,2]
       concat(Σemb + 2) → Linear 256 → ReLU → Dropout → Linear 128 → ReLU → [1,128]
       concat([1,128], [1,64]) → [1,192]
       Linear 192→64 → ReLU → Linear 64→1 → scalar p
```

**Back to EGP:**

```python
price = exp(p * ys + ym)      # ys = 0.8291, ym = 14.3531
price = round(price, -3)      # to the nearest 1000 EGP
```

Response:

```json
{"price": 593000.0, "error_pct": 20.8}
```

`error_pct` is the checkpoint's stored validation MAPE — one number for the whole
model, identical on every request. It is not a per-prediction error estimate.

---

## The training pipeline, same project

```
datasets/price_labels/manifest_reconstructed.csv   (8,669 rows, images absent)
        │
        ├─ drop rows whose image file is missing
        ├─ split by listing_id, 80/10/10, RandomState(42)
        ├─ fit vocab / stats / ym,ys on the TRAIN split only
        │
        ├─ train up to 40 epochs, AdamW, SmoothL1 on standardised log price
        ├─ every epoch: evaluate on val, select on val MAPE
        └─ once: evaluate the selected checkpoint on test
                 → models/best_image.pth + results/price_test_metrics.csv
```

```
datasets/brand_exterior_v2/{train,val,test}.csv   (3,902 images, present)
        │
        ├─ CarDataset: resolve_image(row) → PIL → transforms
        ├─ 30 epochs, batch 24, 2-epoch head warm-up
        ├─ every epoch: image accuracy + car-level accuracy + macro F1 on val
        └─ select on car-level accuracy
                 → models/best_effnet_b0.pth + results/training_history.csv
```

## The evaluation pipeline, same project

```
datasets/brand_exterior_v2/test.csv  (410 images, 89 cars)
        │
        ├─ predict every image with best_effnet_b0.pth
        ├─ average softmax per listing_id  → one prediction per car
        ├─ accuracy, per-brand P/R/F1, 18×18 confusion matrix
        └─ results/test_car_predictions.csv
           results/test_brand_metrics.csv
           results/confusion_matrix.csv
```

Recorded outcome: 72 of 89 cars correct, 80.9 %.
