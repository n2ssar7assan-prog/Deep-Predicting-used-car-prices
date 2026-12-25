# File reference

Every file in the project, what it does, and what it takes and returns. Paths are
relative to the project root.

---

## Entry points

### `src/app.py`
The FastAPI application. **Input:** HTTP requests. **Output:** HTML at `/`, JSON
at the three API endpoints. Loads both checkpoints at import time.

| Function | Input | Output |
|---|---|---|
| `home()` | — | `frontend/index.html` |
| `options()` | — | brands, models per brand, enum lists, `use_image` |
| `detect_brand(file)` | uploaded image | `{brand, confidence}` |
| `predict(file, brand, model, year, mileage_km, transmission, fuel, colour)` | image + 7 fields | `{price, error_pct}` |
| `normalize_brand(value)` | Arabic string | string with Unicode format characters removed |

Libraries: `fastapi`, `starlette`, `torch`, `torchvision`, `PIL`, `math`,
`unicodedata`, `io`, `os`.

### `frontend/index.html`
Single-page interface. No framework, no build step, no external assets. Fetches
`/options` on load, posts to `/detect-brand` when a photo is chosen, and to
`/predict` when the form is submitted.

---

## Shared core

### `src/core/paths.py`
The only place in the project that decides where anything lives.

- `PROJECT_ROOT` — two levels above this file
- `MODELS_DIR`, `DATASETS_DIR`, `FRONTEND_DIR`, `RESULTS_DIR`, `LEGACY_DIR`
- `BRAND_DATASET_DIR`, `PRICE_LABELS_DIR`
- `resolve_image(row, dataset_dir)` — returns the image path for a dataset row.
  Prefers the portable `relative_path` column; falls back to `image_path`.

This module is what makes the project runnable on a machine other than the one
that produced the data.

### `src/core/common.py`
The price model and its transforms.

| Name | Kind | Purpose |
|---|---|---|
| `CATS`, `NUMS`, `SIZE` | constants | the five categorical fields, the two numeric fields, image size 160 |
| `clean(s)` | function | strips LRM/RLM marks and whitespace from a label |
| `transform(train=False)` | function | train vs eval image transform |
| `block(i, o)` | function | one Conv+BN+ReLU+MaxPool block |
| `CarPriceNet(sizes, use_image)` | `nn.Module` | the whole regressor |
| `CarPriceNet.forward(img, cat, num)` | method | returns a scalar per sample |

Libraries: `torch`, `torch.nn`, `torchvision.transforms`.

---

## Training

### `src/training/train_price.py`
Trains and evaluates the price model. **Input:** a manifest CSV and an image root.
**Output:** a checkpoint in `models/` and a metrics row in `results/`.

- `Cars(Dataset)` — returns `(image, categorical tensor, numeric tensor, target, listing_id)`
- `main()` — argparse, split, fit statistics on train only, train loop, evaluate, save

Flags: `--csv` (default `datasets/price_labels/manifest_reconstructed.csv`),
`--root` (folder containing `images/`), `--epochs` (40), `--batch` (32),
`--no-image` (tabular-only arm).

Libraries: `torch`, `torch.utils.data`, `pandas`, `numpy`, `PIL`, `argparse`, `csv`.

### `src/training/train_brand.py`
Trains the EfficientNet-B0 brand classifier. **Input:** `datasets/brand_exterior_v2/*.csv`
and the images they reference. **Output:** `models/best_effnet_b0.pth` and
`results/training_history.csv`.

| Name | Purpose |
|---|---|
| `CarDataset` | loads rows, resolves each image, applies transforms, validates every path at construction |
| `calculate_macro_f1()` | macro F1 over the 18 classes |
| `aggregate_by_listing()` | averages per-image probabilities into one prediction per car |
| `evaluate()` | image accuracy, car accuracy, macro F1 on a loader |
| `main()` | training loop, selection, checkpointing, history |

Libraries: `torch`, `torch.utils.data` (incl. `WeightedRandomSampler`),
`torchvision.models`, `numpy`, `PIL`, `csv`, `copy`, `random`, `time`.

### `src/training/prepare_brand_dataset.py`
Rebuilds `datasets/brand_exterior_v2/` from the exterior/interior classification
results and the original photo collection. **Input:** `legacy/datasets/brand_data_external/*_clip_results.csv`
plus the photo root (environment variable `COLLECTOR_IMAGES_ROOT`, default the
original Windows path). **Output:** the split CSVs and the copied image tree.

Kept for provenance. It cannot run from this package because the original photo
collection is not included.

Libraries: `csv`, `shutil`, `os`, `pathlib`, `collections.Counter`.

---

## Evaluation

### `src/evaluation/evaluate_brand.py`
Evaluates the brand classifier on the held-out test split. **Input:**
`datasets/brand_exterior_v2/test.csv`, `models/best_effnet_b0.pth`. **Output:**
three files in `results/`.

| Name | Purpose |
|---|---|
| `TestDataset` | test-time dataset, validates every image path |
| `calculate_metrics()` | per-brand precision, recall, F1 and the confusion matrix |
| `main()` | predict, aggregate per car, score, write |

Libraries: `torch`, `torchvision`, `numpy`, `PIL`, `csv`, `pathlib`.

---

## Data

### `datasets/brand_exterior_v2/`
The brand classifier's dataset. `classes.csv` plus three split CSVs plus the
image tree `split/brand/listing/image.jpg`. 3,902 images, 893 cars, 18 brands.

### `datasets/price_labels/`
The price model's label tables: `train.csv`, `val.csv`, `test.csv` and
`manifest_reconstructed.csv` (the three concatenated, 8,669 rows). The
photographs these rows reference are **not** included.

### `models/`
`best_image.pth` (481,479 parameters), `best_tabular.pth` (72,039),
`best_effnet_b0.pth` (4,030,606 learnable parameters; the stock 1000-class EfficientNet-B0 is 5,288,548). See `docs/ARCHITECTURE.md` section 3 for contents.

### `results/`
`training_history.csv` (26 epochs), `test_brand_metrics.csv` (18 brands),
`test_car_predictions.csv` (89 cars), `confusion_matrix.csv` (18x18). These are
the recorded numbers quoted in the README.

---

## Scripts

### `scripts/verify_install.py`
Checks that the environment is complete: imports every dependency, loads all
three checkpoints into their models, resolves every dataset image, and runs one
prediction through the API in-process. **Input:** none. **Output:** a pass/fail
line per check and a non-zero exit code on failure.

### `scripts/restore_images.py`
Takes the original archive and repopulates `datasets/brand_exterior_v2/` with the
images, decoding the escaped `#Uxxxx` folder names. Only needed if the image
folders were ever removed; the package ships with the images in place.

---

## Legacy — kept, not used

Everything in `legacy/` is superseded or was never part of the running pipeline.
It is kept because it is evidence of how the project was built, and because
deleting a trained checkpoint or a dataset on a guess is worse than carrying it.

| Path | What it is |
|---|---|
| `legacy/code/app_backup.py` | earlier, 36-line version of the API (price model only) |
| `legacy/code/index_backup.html` | earlier version of the front end |
| `legacy/code/train_brand_from_scratch.py` | the first brand model, a small from-scratch CNN |
| `legacy/checkpoints/best_brand.pth` | that model's weights |
| `legacy/checkpoints/best_brand_external.pth` | its earlier run on `brand_data_external` |
| `legacy/datasets/brand_data_external/` | the previous brand split plus CLIP filter results and review sheets |
| `legacy/datasets/brand_data_old/` | class list of the first brand split |
| `legacy/diagnostics/*.py` | nine scratch scripts: counts, ordering, sampling, contact sheets, CLIP experiments |

None of these are imported by anything in `src/`. The diagnostics reference the
original Windows photo collection and cannot run without it.
