# Architecture

## 1. System view

```
┌──────────────────────────────────────────────────────────────────────┐
│ browser                                                              │
│   frontend/index.html                                                │
│     · photo drop zone                                                │
│     · brand + model selects, year, mileage, transmission, fuel, colour│
└───────────────┬──────────────────────────────────────────────────────┘
                │  HTTP (JSON + multipart)
┌───────────────▼──────────────────────────────────────────────────────┐
│ src/app.py — FastAPI                                                 │
│                                                                      │
│   GET  /              → frontend/index.html                          │
│   GET  /options       → brands, models per brand, enum lists         │
│   POST /detect-brand  → {brand, confidence}                          │
│   POST /predict       → {price, error_pct}                           │
│                                                                      │
│   loads at import:                                                   │
│     models/best_image.pth      → CarPriceNet(use_image=True)         │
│     models/best_effnet_b0.pth  → EfficientNet-B0(18 classes)         │
└───────────────┬───────────────────────────┬──────────────────────────┘
                │                           │
┌───────────────▼─────────────┐  ┌──────────▼───────────────────────────┐
│ src/core/common.py          │  │ torchvision.models.efficientnet_b0   │
│   CarPriceNet               │  │   classifier[1] → Linear(1280, 18)   │
│   transform()               │  │   ImageNet normalisation             │
│   CATS / NUMS / SIZE        │  └──────────────────────────────────────┘
└─────────────────────────────┘
                │
┌───────────────▼──────────────────────────────────────────────────────┐
│ src/core/paths.py                                                    │
│   PROJECT_ROOT and every derived folder, resolved from __file__      │
│   resolve_image(row, dataset_dir) → portable image resolution        │
└──────────────────────────────────────────────────────────────────────┘
```

## 2. CarPriceNet in detail

Defined in `src/core/common.py`.

### 2.1 Constants

```python
CATS = ["brand", "model", "transmission", "fuel", "colour"]
NUMS = ["year", "mileage_km"]
SIZE = 160
```

### 2.2 Layers

| Stage | Operation | Output shape |
|---|---|---|
| categorical | `Embedding(n_i, min(32, n_i//2 + 1))` per field | 5 × (9…32) |
| numeric | `(year − mean) / std`, `(mileage − mean) / std` | 2 |
| tabular | `Linear(Σemb + 2 → 256) → ReLU → Dropout(0.2) → Linear(256 → 128) → ReLU` | 128 |
| image (arm 1) | `Conv3×3(3→32)+BN+ReLU+MaxPool` | 32×80×80 |
| | `Conv3×3(32→64)+BN+ReLU+MaxPool` | 64×40×40 |
| | `Conv3×3(64→128)+BN+ReLU+MaxPool` | 128×20×20 |
| | `Conv3×3(128→256)+BN+ReLU+MaxPool` | 256×10×10 |
| | `AdaptiveAvgPool2d(1) → Flatten → Linear(256→64) → ReLU → Dropout(0.4)` | 64 |
| fusion | `concat(tabular, image)` | 192 (or 128 without image) |
| head | `Linear(→64) → ReLU → Linear(64→1)` | scalar |

Embedding sizes are taken from the checkpoint, not hard-coded: brand 57, model
244, transmission 2, fuel 5, colour 19. Parameter counts: 481,479 (image arm),
72,039 (tabular arm).

### 2.3 Target and loss

Price is learned in log space and standardised again:

```
y = (log(price_egp) − ym) / ys          ym = 14.3531, ys = 0.8291
loss = SmoothL1Loss(prediction, y)
prediction_egp = exp(prediction * ys + ym)
```

`ym` and `ys` travel inside the checkpoint, so inference cannot drift from
training.

## 3. Checkpoint contents

| File | Keys | Notes |
|---|---|---|
| `models/best_image.pth` | `state, sizes, use_image, vocab, stats, ym, ys, val_mape, models` | `val_mape = 20.7558` |
| `models/best_tabular.pth` | same | `val_mape = 20.1026`, `use_image = False` |
| `models/best_effnet_b0.pth` | `model_name, model_state_dict, classes, num_classes, image_size, best_epoch, val_car_accuracy, val_car_macro_f1` | 18 classes, `best_epoch = 19` |

The price checkpoints carry everything inference needs: vocabulary, numeric
statistics, target statistics, and the brand → model list used to populate the
frontend dropdowns. Nothing is recomputed from data at serve time.

## 4. Brand model

Transfer learning on an ImageNet-pretrained backbone:
`torchvision.models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)`,
classifier replaced by `nn.Linear(1280, 18)`. 5,288,548 parameters.

Training: 2 epochs with the backbone frozen and in `eval()` mode (head only,
lr 1e-3), then full fine-tuning with differential learning rates (backbone 1e-4,
head 5e-4), AdamW, and `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)`.

Inference builds the same architecture with `weights=None`; the checkpoint
carries every weight, so no download is needed at serve time.

Preprocessing for inference:

```python
Resize(256) → CenterCrop(224) → ToTensor()
→ Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
```

Training used the same normalisation with `RandomResizedCrop(224, scale=(0.80,1.0))`,
flip and `ColorJitter(0.15)` in place of the resize/crop pair.

## 5. How the two models are joined

They are joined by **brand name strings**, not by a shared index.

```python
price_brands = price_ck["vocab"]["brand"]        # 57 Arabic brand names
brand_lookup = {normalize_brand(n): n for n in price_brands}

detected = brand_classes[argmax]                 # 18-class classifier output
matched  = brand_lookup.get(normalize_brand(detected))
```

`normalize_brand()` strips Unicode format characters (`Cf` category) before
comparing, which is what makes Arabic strings from two different sources match.

If the classifier returns a brand the price vocabulary does not contain, the
endpoint returns HTTP 500 with an explicit message. Today the 18 classifier
brands are a subset of the 57 price brands, so the bridge always resolves.

`/predict` then re-validates the pair: the brand must exist in the price
vocabulary and the model must belong to that brand, otherwise HTTP 400.

## 6. Module dependency graph

```
src/app.py
 ├── src/core/common.py        (CarPriceNet, transform, CATS, NUMS, clean)
 └── src/core/paths.py         (MODELS_DIR, FRONTEND_DIR)

src/training/train_price.py
 ├── src/core/common.py
 └── src/core/paths.py         (MODELS_DIR, RESULTS_DIR, PRICE_LABELS_DIR)

src/training/train_brand.py
 └── src/core/paths.py         (MODELS_DIR, RESULTS_DIR, BRAND_DATASET_DIR, resolve_image)

src/evaluation/evaluate_brand.py
 └── src/core/paths.py         (MODELS_DIR, RESULTS_DIR, BRAND_DATASET_DIR, resolve_image)

src/training/prepare_brand_dataset.py
 └── src/core/paths.py         (BRAND_DATASET_DIR, LEGACY_DIR)
```

No module imports another training or evaluation script. `core` is the only
shared layer, and it holds no I/O of its own.
