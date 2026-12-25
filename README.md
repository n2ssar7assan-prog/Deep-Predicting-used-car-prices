# CarVision

**Used-car brand classification and price prediction for the Egyptian market.**

Give it a photograph of a car and its basic specifications, and it returns the
brand and an estimated market price in Egyptian pounds.

---

## 1. Project Overview

### What it is

CarVision is an end-to-end deep learning system with two models behind one web
application. A convolutional classifier identifies the car's brand from a
photograph; a regression network estimates its price from the same photograph
plus seven specifications. The two are joined in a single FastAPI service with a
browser interface.

### The problem

Pricing a used car in Egypt is done by memory and negotiation. Two identical cars
can be listed hundreds of thousands of pounds apart, and a buyer has no
independent estimate. At the same time, a photograph of a car already contains
most of what a human appraiser looks at first: the brand, the model line, the
body shape, the era.

### The solution

Learn both answers from data. The brand classifier handles what is visible in
the photo. The price regressor combines what the photo shows with what the seller
states: brand, model, year, mileage, transmission, fuel and colour.

### Intended audience

- **Car buyers and sellers** who want a second opinion on a listing price.
- **Students and researchers** studying a small-data computer-vision problem
  where the tabular metadata is stronger than the image.
- **Developers** reading this repository to understand a complete, runnable
  PyTorch + FastAPI project without a framework hiding the details.

### Scope and boundaries

**In scope**

- 18 car brands common in the Egyptian market.
- Two model families written in plain PyTorch.
- A local web application that runs on CPU or GPU.
- A documented, reproducible training and evaluation pipeline for the brand
  classifier, and a documented training pipeline for the price model.

**Out of scope**

- Production deployment, authentication, rate limiting or multi-user hosting.
- Brands outside the 18 trained classes.
- Prices other than asking prices from listings.
- Retraining the price model from this repository alone: the 8,669 source
  photographs are not included (see section 5).

---

## 2. Key Features

| Feature | What it does | Where it lives |
|---|---|---|
| **Car brand classification** | photo → one of 18 brands + confidence | `src/app.py` `/detect-brand`, `models/best_effnet_b0.pth` |
| **Used car price prediction** | photo + 7 fields → price in EGP | `src/app.py` `/predict`, `models/best_image.pth` |
| **Image-based analysis** | two independent vision paths: EfficientNet-B0 at 224×224 for brand, a from-scratch CNN at 160×160 for price | `src/core/common.py`, `src/app.py` |
| **Tabular data processing** | embeddings for 5 categorical fields, standardised numerics for year and mileage | `src/core/common.py` |
| **User interface** | single page, no framework, upload + form + result | `frontend/index.html` |
| **API integration** | four HTTP endpoints, JSON in and out, models loaded once at startup | `src/app.py` |

---

## 3. System Workflow

```mermaid
flowchart TD
    A[User opens the page] --> B["GET /options"]
    B --> C["Brands, models per brand,<br/>transmission, fuel, colour lists"]
    C --> D[User selects a car photo]
    D --> E["POST /detect-brand<br/>multipart: file"]
    E --> F[EfficientNet-B0<br/>224x224, 18 classes]
    F --> G["brand + confidence"]
    G --> H[Brand pre-selected in the form,<br/>model list rebuilt]
    H --> I[User completes year, mileage,<br/>transmission, fuel, colour]
    I --> J["POST /predict<br/>file + 7 fields"]
    J --> K[CarPriceNet<br/>CNN + embeddings + numerics]
    K --> L["price in EGP<br/>+ validation MAPE"]
    L --> M[Result panel in the page]
```

Step by step:

1. **Input.** The user picks a photograph and fills in the car's specifications.
2. **Pass through the system.** The photo is posted to `/detect-brand` as soon as
   it is chosen, before the form is submitted.
3. **Brand detection.** EfficientNet-B0 returns 18 logits; softmax gives the
   winning brand and its probability.
4. **Input processing.** `/predict` validates the brand and that the model belongs
   to it, then encodes the five categorical fields as embedding indices and
   standardises year and mileage with statistics stored in the checkpoint.
5. **Price prediction.** The photo passes through the CNN tower, the metadata
   through the embedding and MLP tower, the two vectors are concatenated and
   passed through the head.
6. **Result.** The scalar is de-standardised and exponentiated back to EGP,
   rounded to the nearest 1,000, and returned with the model's stored validation
   MAPE.

---

## 4. AI Models

### 4.1 EfficientNet-B0 — brand classification

| | |
|---|---|
| Task | 18-class classification |
| Backbone | `torchvision.models.efficientnet_b0`, **ImageNet-pretrained** |
| Head | `nn.Linear(1280, 18)` |
| Parameters | 4,030,606 (learnable; 5,288,548 is the stock 1000-class model) |
| Input | 224×224 RGB, ImageNet normalisation |
| Output | 18 logits → softmax → brand + confidence |
| Training | 2 epochs frozen backbone (head only, lr 1e-3), then full fine-tune with differential learning rates (1e-4 backbone, 5e-4 head) |

### 4.2 CarPriceNet — price regression

| | |
|---|---|
| Task | scalar regression |
| Backbone | hand-written, **no pretrained weights** |
| Parameters | 481,479 (image arm) / 72,039 (tabular arm) |
| Input | 160×160 RGB + 5 categorical fields + 2 numeric fields |
| Output | one scalar, de-standardised to EGP |
| Target | `log(price)`, standardised again |
| Loss | `SmoothL1Loss` (Huber) |

### 4.3 Role of each model

The classifier answers *what is this car*. The regressor answers *what is it
worth*. They are deliberately separate: the price model also receives brand and
model as **inputs**, so a wrong classification does not silently corrupt the
price — it is visible in the form and the user can correct it.

### 4.4 Relationship between the two models

```mermaid
flowchart LR
    P[photo] --> CLS[EfficientNet-B0]
    CLS --> B["brand string"]
    B --> N["normalize_brand()<br/>strip Unicode format chars"]
    N --> L["brand_lookup<br/>57-brand price vocabulary"]
    L --> M["matched brand"]
    M --> PR[CarPriceNet]
    P --> PR
    F["year, mileage, transmission,<br/>fuel, colour, model"] --> PR
    PR --> OUT["price in EGP"]
```

The join is a **string match**, not a shared index. The classifier knows 18
brands; the price model knows 57. `normalize_brand()` strips Unicode format
characters so that Arabic names coming from two different sources compare equal.
If the classifier returns a brand the price vocabulary does not contain, the
endpoint returns HTTP 500 rather than guessing.

---

## 5. Dataset

### 5.1 Sources

Data was collected from online car listings and reviews by a project-specific
collection workflow. **The collector's source code is not part of this
repository.** What the project does record, per row, is:

- `source_url` — the listing the row came from
- `posted_at` — the listing date
- `capture_method`, `sha256`, `image_index`, `n_images` — capture provenance

No website names are asserted in this document, because the collector is not
available to verify them.

### 5.2 Brand dataset (present)

| | Train | Validation | Test | Total |
|---|---|---|---|---|
| Images | 3,076 | 416 | 410 | **3,902** |
| Cars (listings) | 714 | 90 | 89 | **893** |
| Brands | 18 | 18 | 18 | **18** |

The 18 brands: ام جى، اوبل، اودي، بورش، بي ام دبليو، بيجو، تويوتا، جيب، جيتور،
رينو، سكودا، شيفروليه، فولكس فاغن، كيا، لاند روفر، مرسيدس، نيسان، هيونداي.

Layout: `datasets/brand_exterior_v2/<split>/<brand>/<listing_id>/<n>.jpg`.

### 5.3 Tabular data

`datasets/price_labels/` holds the price model's label table:

| File | Rows | Listings |
|---|---|---|
| `train.csv` | 6,886 | 716 |
| `val.csv` | 894 | 90 |
| `test.csv` | 889 | 90 |
| `manifest_reconstructed.csv` | 8,669 | 896 |

Columns: `image_path, listing_id, price_egp, price_raw, brand, model, year,
mileage_km, transmission, fuel, colour, location, posted_at, source_url,
image_index, n_images, sha256, capture_method, full_path`.

Price range 265,000–18,200,000 EGP, 18 brands, 191 distinct model strings.

> **The 8,669 photographs these rows reference are not in this repository.**
> The label table is a reconstruction of the three splits and covers only the 18
> brands that have photographs. It is **not** the table the price checkpoints
> were trained on: the checkpoints carry a 57-brand, 244-model, 5-fuel vocabulary
> and different target statistics (ym 14.3531 / ys 0.8291, against 14.4072 /
> 0.7552 rebuilt from this table). The price model therefore runs from its
> checkpoint and can neither be retrained nor re-evaluated here.

### 5.4 How the data was prepared

1. Listings and photographs collected per listing.
2. A CLIP-based interior/exterior classifier scored every image; only exterior
   shots were kept for the brand dataset.
3. Images copied into `split/brand/listing/` and split **by listing**, so every
   photo of one car lands in exactly one split.
4. `classes.csv` and the three split CSVs written.

### 5.5 Split rule

The split is by `listing_id`, never by image. Verified: the three splits share
**zero** listings — 714 + 90 + 89 = 893 distinct cars, intersection empty.

This is the single most important data decision in the project. Splitting by
image would put near-identical photographs of the same car in training and test,
and every reported accuracy would be meaningless.

### 5.6 Data constraints

- **Class imbalance.** Mercedes is 26.5% of training, 26.7% of validation and
  27.0% of test. Four brands have only 2 test cars; thirteen have 4 or fewer.
- **Small test set.** 89 cars in total.
- **Asking prices, not sale prices.** The target is the price in the listing.
- **Missing photographs for the price model** (see 5.3).
- **Third-party content.** The images and listing text were not created by the
  project and may carry their own usage restrictions.

---

## 6. Technology Stack

| Library | Version pinned | Why it is here |
|---|---|---|
| Python | 3.10 – 3.12 | 3.10.12 used for the verification run; the original development machine used 3.11 |
| `torch` | 2.14.1 | the models, the training loops, checkpoint serialisation |
| `torchvision` | 0.29.2 | `efficientnet_b0`, image transforms |
| `numpy` | 2.2.6 | array maths, the seeded split |
| `pandas` | 2.3.3 | reading and slicing the CSV manifests |
| `pillow` | 12.3.0 | decoding uploaded and dataset images |
| `fastapi` | 0.162.5 | the HTTP API |
| `uvicorn` | 0.54.0 | the ASGI server that runs FastAPI |
| `python-multipart` | 0.0.32 | parses `multipart/form-data` photo uploads |
| `httpx` | 0.29.0 | only for `scripts/verify_install.py` (FastAPI `TestClient`) |

Frontend: plain HTML, CSS and JavaScript. No framework, no build step, no CDN,
no external assets — it runs offline.

---

## 7. Project Structure

```
car_price_final/
├── README.md                     this document
├── README.backup.md              previous README, kept
├── requirements.txt              pinned dependencies
├── run_app.bat / run_app.sh      one-line launchers
├── .gitignore
│
├── src/
│   ├── app.py                    FastAPI service — 4 endpoints, 2 models
│   ├── core/
│   │   ├── common.py             CarPriceNet, transforms, CATS/NUMS/SIZE
│   │   └── paths.py              every path, resolved from __file__
│   ├── training/
│   │   ├── train_price.py        price model: train + evaluate
│   │   ├── train_brand.py        EfficientNet-B0: train
│   │   └── prepare_brand_dataset.py  build the brand dataset
│   └── evaluation/
│       └── evaluate_brand.py     brand model: test + metrics
│
├── frontend/
│   └── index.html                the entire UI
│
├── models/
│   ├── best_image.pth            price, image + tabular (481,479 params)
│   ├── best_tabular.pth          price, tabular only (72,039 params)
│   └── best_effnet_b0.pth        brand classifier (4,030,606 params)
│
├── datasets/
│   ├── brand_exterior_v2/        brand images + split CSVs (3,902 images)
│   └── price_labels/             price label tables (images absent)
│
├── results/
│   ├── training_history.csv      26 epochs of training metrics
│   ├── test_brand_metrics.csv    per-brand precision/recall/F1
│   ├── test_car_predictions.csv  one row per test car
│   └── confusion_matrix.csv      18×18
│
├── docs/
│   ├── ARCHITECTURE.md           the deep technical document
│   ├── PIPELINE.md               end-to-end walkthrough with shapes
│   ├── FILES.md                  every file, function, input and output
│   ├── DATASET.md                dataset reference and per-brand tables
│   └── ARCHITECTURE.backup.md    previous version, kept
│
├── reports/
│   ├── TESTS.md                  what was tested and what was not
│   ├── CODE_CHANGES.md           every code change and why
│   └── DELETED_FILES.md          what was deleted and why
│
├── scripts/
│   ├── verify_install.py         4-point environment check
│   └── restore_images.py         rebuild the image tree from the original archive
│
└── legacy/                       superseded code, checkpoints and datasets, kept for provenance
```

---

## 8. Installation & Setup

### Requirements

- Windows 10/11, macOS or Linux
- Python 3.10, 3.11 or 3.12
- No GPU required; CUDA is used automatically if present

### Steps (Windows)

```bat
cd path\to\car_price_final

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

macOS / Linux:

```bash
cd path/to/car_price_final
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The prompt should show `(.venv)` after activation. If `pip install` reports
"Defaulting to user installation", the virtual environment is **not** active.

### CUDA build

`requirements.txt` pins the CPU wheels that were verified. On a GPU machine,
install PyTorch from the matching CUDA index first, then the rest:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install numpy pandas pillow fastapi uvicorn python-multipart httpx
```

### Model setup

The three checkpoints ship inside `models/`. Nothing is downloaded at runtime.
`src/app.py` builds EfficientNet-B0 with `weights=None` because the checkpoint
supplies every weight.

### Verify the installation

```bash
python scripts/verify_install.py
```

Expected:

```
PASS  dependencies import
PASS  checkpoints load
PASS  dataset images resolve  (3902/3902 images)
PASS  API answers end to end
All checks passed.
```

### Run

```bash
python src/app.py
```

or `run_app.bat` on Windows. The application listens on
**<http://127.0.0.1:8000>**.

---

## 9. Usage Guide

1. **Open** <http://127.0.0.1:8000>.
2. **Upload a photo** — drag it onto the drop zone or click to browse. The page
   immediately shows a preview and sends it for brand detection.
3. **Read the detection** — the detected brand and its confidence appear above
   the form, and the brand dropdown is pre-selected.
4. **Correct it if it is wrong.** The detection is a convenience, not a
   constraint. Change the brand and the model list updates to that brand's models.
5. **Fill in the car's details** — model, year, mileage in km, transmission, fuel
   and colour. All are required.
6. **Press Predict.**
7. **Read the result** — the estimated market price in EGP, rounded to the nearest
   1,000, plus the model's validation error percentage.

Reading the result: the price is the model's estimate of the **asking price** for
a car with those specifications. The percentage beside it is the model's average
validation error (MAPE) across all cars, not an error bar for this particular
prediction.

---

## 10. Model Performance

All figures below are read from `results/`. Nothing is estimated.

### 10.1 Brand classifier

| Metric | Split | Value |
|---|---|---|
| Car-level accuracy | validation | **74.4%** (best epoch 19) |
| Macro F1 | validation | **0.698** |
| Car-level accuracy | test | **80.9%** (72 of 89 cars) |

Metrics used:

- **Car-level accuracy** — a car counts as correct only if the majority prediction
  over all its photographs is right. This is the primary metric, because it
  answers the question a user asks.
- **Macro F1** — the unweighted mean of the 18 per-brand F1 scores. It gives a
  two-car brand the same weight as Mercedes, which is the honest counterweight to
  the class imbalance.
- **Per-brand precision / recall / F1** — recorded in
  `results/test_brand_metrics.csv`.

Per-brand test F1 (from `results/test_brand_metrics.csv`):

| Brand | Test cars | F1 | | Brand | Test cars | F1 |
|---|---|---|---|---|---|---|
| اودي | 3 | 1.000 | | هيونداي | 6 | 0.714 |
| بيجو | 3 | 1.000 | | جيب | 3 | 0.667 |
| ام جى | 4 | 1.000 | | جيتور | 2 | 0.667 |
| مرسيدس | 24 | 0.958 | | تويوتا | 5 | 0.600 |
| لاند روفر | 4 | 0.889 | | اوبل | 2 | 0.500 |
| بي ام دبليو | 9 | 0.857 | | رينو | 4 | 0.500 |
| شيفروليه | 3 | 0.857 | | فولكس فاغن | 2 | 0.500 |
| كيا | 6 | 0.833 | | نيسان | 4 | 0.400 |
| سكودا | 3 | 0.800 | | بورش | 2 | 0.000 |

### 10.2 Confusion matrix

The full 18×18 matrix is in `results/confusion_matrix.csv`. What it shows:

- **Mercedes dominates the diagonal**: 23 of 24 correct. It is also 27% of the
  test set, so this single row carries a large share of the headline accuracy.
- **The confusions are between visually similar brands**: نيسان predicted as
  هيونداي (2 cars), رينو predicted as تويوتا (2 cars), تويوتا predicted as رينو
  and كيا (1 each), جيب predicted as بي ام دبليو (1), جيتور predicted as جيب (1).
- **بورش failed entirely**: 2 cars, predicted as بي ام دبليو and مرسيدس.

### 10.3 Price model

| Arm | Validation MAPE | Parameters |
|---|---|---|
| image + tabular | **20.76%** | 481,479 |
| tabular only | **20.10%** | 72,039 |

Metrics used:

- **MAPE** (mean absolute percentage error) — the average absolute error as a
  fraction of the true price. Scale-free, which matters when prices span
  265,000 to 18,200,000 EGP.
- **MAE** — the same error in pounds. The training script prints it; it was never
  written to disk.

> **Test MAE and test MAPE for the price model are not available.** The training
> script printed them to the terminal and saved nothing, and the 8,669 source
> photographs are absent, so they cannot be recomputed. The only price figures
> that survive are the two validation MAPE values stored inside the checkpoints.
> Validation and test metrics are kept strictly separate throughout this
> document.

### 10.4 Strengths and limitations

**Strengths**

- The brand classifier is genuinely useful at car level (80.9% on unseen cars).
- The split is honest: no car appears in two splits.
- The price model's two arms are directly comparable, and the comparison is
  evidence-based rather than asserted.

**Limitations**

- The image does **not** improve price prediction: 20.76% against 20.10% on the
  same split. The photograph did not earn its place in the price model.
- The brand classifier overfits at image level: training accuracy reaches 99.3%
  against about 62% on validation.
- The test set is 89 cars, with 24 of them Mercedes.
- The price model cannot be reproduced from this repository.

---

## 11. API Documentation

Base URL: `http://127.0.0.1:8000`

### `GET /`

Returns the interface.

- **Response:** `200`, `text/html` — `frontend/index.html`

### `GET /options`

Returns everything the form needs. Read out of the price checkpoint, not from a
file.

- **Response:** `200`, `application/json`

```json
{
  "models": { "مرسيدس": ["C180", "C200", "E200"], "كيا": ["سيراتو", "سبورتاج"] },
  "use_image": true,
  "transmission": ["مانيوال", "اتوماتيك"],
  "fuel": ["بنزين", "ديزل", "هجين"],
  "colour": ["آخر", "أبيض", "أسود"]
}
```

(`models` holds 57 brands and 244 models; the lists above are truncated for
readability.)

### `POST /detect-brand`

- **Content type:** `multipart/form-data`
- **Field:** `file` — the car photograph

Example:

```bash
curl -X POST http://127.0.0.1:8000/detect-brand -F "file=@car.jpg"
```

Real response from a verification run:

```json
{"brand": "مرسيدس", "confidence": 36.99}
```

Errors:

| Status | When |
|---|---|
| 400 | the uploaded bytes are not a readable image |
| 500 | the detected brand is absent from the price model's 57-brand vocabulary |

### `POST /predict`

- **Content type:** `multipart/form-data`
- **Fields:**

| Field | Type | Notes |
|---|---|---|
| `file` | file | the car photograph |
| `brand` | string | must exist in the 57-brand vocabulary |
| `model` | string | must belong to the chosen brand |
| `year` | int | e.g. 2019 |
| `mileage_km` | int | e.g. 90000 |
| `transmission` | string | from `/options` |
| `fuel` | string | from `/options` |
| `colour` | string | from `/options` |

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "file=@car.jpg" \
  -F "brand=شيفروليه" -F "model=أوبترا" \
  -F "year=2019" -F "mileage_km=90000" \
  -F "transmission=اتوماتيك" -F "fuel=بنزين" -F "colour=أسود"
```

Real response from a verification run:

```json
{"price": 593000.0, "error_pct": 20.8}
```

Errors:

| Status | When |
|---|---|
| 400 | unreadable image |
| 400 | brand not in the price vocabulary |
| 400 | model does not belong to the selected brand |

### About `error_pct`

`error_pct` is the price model's **stored validation MAPE**, returned unchanged on
every request. It is a property of the model as a whole, not of the individual
prediction: the same value appears whatever car is submitted. It is documented
here exactly as the code behaves, and it is listed as a limitation in section 12.

---

## 12. Limitations & Future Improvements

### 12.1 Implemented functionality

- Brand classification over 18 brands, car-level test accuracy 80.9%.
- Price regression with two comparable arms, validation MAPE 20.76% / 20.10%.
- A working local web application with a four-endpoint API.
- A complete, reproducible evaluation pipeline for the brand classifier.
- An install checker that verifies dependencies, checkpoints, images and the API.

### 12.2 Known limitations

1. **The image does not improve the price prediction.** 20.76% against 20.10% on
   identical splits and identical procedure.
2. **The price model cannot be reproduced from this repository.** Two things are
   missing, not one: the 8,669 photographs, and the label table the checkpoints
   were actually trained on. The archived splits cover only the 18 brands that
   have photographs and rebuild an 18 / 179 / 2 / 3 / 19 vocabulary with
   ym 14.4072, against the checkpoint's 57 / 244 / 2 / 5 / 19 and ym 14.3531.
   Training on the shipped table produces a different, smaller model (63,021
   parameters against the archived 72,039). Only the checkpoints are usable, and
   the reported MAPE figures come from a run whose data is absent.
3. **No test error exists for the price model.** It was printed, never saved, and
   cannot be recomputed.
4. **The brand classifier overfits** at image level (99.3% training against ~62%
   validation).
5. **The test set is small and skewed.** 89 cars, 24 of them Mercedes; four brands
   have 2 test cars.
6. **`error_pct` is a constant**, the model's validation MAPE, not a per-prediction
   error estimate.
7. **Prices are asking prices** from listings, not achieved sale prices.
8. **Vocabulary mismatch by design.** The classifier knows 18 brands, the price
   model 57. A brand in one but not the other cannot pass through
   `/detect-brand`.
9. **No authentication, no rate limiting, no deployment configuration.** It is a
   demonstration application.
10. **No declared licence** (see section 14).

### 12.3 Future work (not implemented)

- Restore the 8,669 price photographs and re-run the price pipeline with saved
  per-car predictions, so the image-versus-tabular comparison can be tested for
  significance.
- Persist test MAE and MAPE in `results/price_test_metrics.csv` (the code path
  exists; the run does not).
- Rebuild the classifier with more cars per brand, particularly the four brands
  that currently have 2 test cars.
- Replace the constant `error_pct` with a calibrated prediction interval per
  request.
- Align the two vocabularies so the classifier covers every brand the price model
  knows.
- Add a second photo angle and let the model see the car from more than one view.

---

## 13. Contributors & Responsibilities

Eight roles. Names are placeholders to be filled in by the team.

| # | Role | Name | Responsibility |
|---|---|---|---|
| 1 | Data Collection & Model Training | *to be filled* | collected listings and reviews, built the dataset, trained both models, tested and analysed them |
| 2 | Data Preprocessing | *to be filled* | cleaning, missing values, duplicates, image preparation, the preprocessing pipeline |
| 3 | CNN & EfficientNet Architecture | *to be filled* | convolution, pooling, activation, EfficientNet-B0, transfer learning |
| 4 | Price Prediction Architecture | *to be filled* | CarPriceNet, image and tabular fusion, inputs and outputs |
| 5 | Model Evaluation & Metrics | *to be filled* | accuracy, precision, recall, F1, MAE, RMSE, MAPE, confusion matrix, failure cases |
| 6 | Backend Development | *to be filled* | FastAPI, endpoints, model loading, prediction pipeline, error handling |
| 7 | Frontend Development | *to be filled* | the interface, upload, request construction, result display |
| 8 | System Integration & Testing | *to be filled* | wiring the layers together, end-to-end testing, edge cases, test documentation |

---

## 14. License & Data Usage Notes

### Code licence

**This project has no declared open-source licence.** There is no `LICENSE` file
in the repository. In the absence of a licence, default copyright applies and no
one may copy, modify or redistribute the code without the authors' permission.

### Data

- The dataset was assembled from **third-party online car listings and reviews**.
  The images, listing text and prices are not the work of the project's authors.
- Third-party listing content may carry its own usage restrictions, which this
  project cannot grant or waive. **The dataset in this repository is not offered
  for redistribution.**
- Patient-level or personal data is not involved; the records are public listings
  of vehicles offered for sale.
- `source_url` is retained per row so that any record can be traced back to its
  original listing.

### Model checkpoints

The trained checkpoints are derived from that data and are provided for academic
evaluation of this project. They are not licensed for commercial use.

---

## Documentation index

| Document | What it covers |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 20-section deep architecture: components, pipelines, models, data flow, design trade-offs |
| [`docs/PIPELINE.md`](docs/PIPELINE.md) | the end-to-end walkthrough with tensor shapes at every stage |
| [`docs/FILES.md`](docs/FILES.md) | every file, its functions, libraries, inputs and outputs |
| [`docs/DATASET.md`](docs/DATASET.md) | dataset reference and the full per-brand split table |
| [`reports/TESTS.md`](reports/TESTS.md) | what was tested, what passed, what could not be run |
| [`reports/CODE_CHANGES.md`](reports/CODE_CHANGES.md) | every code change made during cleanup, and why |
| [`reports/DELETED_FILES.md`](reports/DELETED_FILES.md) | what was deleted and what was kept instead |
