# CarVision — Architecture

A technical description of how CarVision is built, grounded in the source code in
`src/`, the checkpoints in `models/`, and the result files in `results/`. Every
number quoted here was read from those files.

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    UI["frontend/index.html<br/>HTML + CSS + JS<br/>no framework"]

    subgraph SRV["FastAPI — src/app.py"]
        EP["/options<br/>/detect-brand<br/>/predict"]
        BR["normalize_brand<br/>maps 18 brands to 57"]
    end

    CLS["EfficientNet-B0<br/>18 classes<br/>4,030,606 params"]
    REG["CarPriceNet<br/>481,479 params with image<br/>72,039 without"]
    CK[("models/*.pth<br/>loaded at import")]
    DS[("datasets/<br/>training and evaluation only")]

    UI -->|"multipart + JSON"| EP
    EP --> CLS
    CLS --> BR
    BR --> REG
    EP --> REG
    CK -.-> EP
    DS -.-> CLS
```

Three layers, one process: a static page, a FastAPI service, and two PyTorch
models loaded into memory at startup. There is no database, no queue, no external
service, and no network call at runtime.

---

## 2. Component Architecture

| Component | Module | Owns | Depends on |
|---|---|---|---|
| HTTP surface | `src/app.py` | routes, validation, JSON shape | `core.common`, `core.paths`, both checkpoints |
| Price model | `src/core/common.py` | `CarPriceNet`, `transform()`, `clean()`, `CATS`/`NUMS`/`SIZE` | `torch`, `torchvision.transforms` |
| Path layer | `src/core/paths.py` | every filesystem location, `resolve_image()` | `pathlib` |
| Price training | `src/training/train_price.py` | split, fit statistics, train loop, test evaluation | `core.common`, `core.paths` |
| Brand training | `src/training/train_brand.py` | dataset class, model construction, fine-tune schedule, checkpointing | `core.paths`, `torchvision.models` |
| Dataset builder | `src/training/prepare_brand_dataset.py` | exterior filtering, copying, split writing | `core.paths`, `legacy/datasets` |
| Brand evaluation | `src/evaluation/evaluate_brand.py` | per-image prediction, per-car aggregation, metrics | `core.paths`, checkpoint |
| Interface | `frontend/index.html` | the form, the requests, the result rendering | the API only |

`core` is the only shared layer, and it performs no I/O of its own: no file is
opened, no checkpoint is loaded, no path is created inside `common.py` or
`paths.py`.

---

## 3. Frontend Architecture

One file, 441 lines: markup, `<style>` and `<script>` together. No framework, no
bundler, no CDN, no external font or image.

| Element | Role |
|---|---|
| `#f` | the form; submit triggers `/predict` |
| file input | photo picker; `change` triggers `/detect-brand` |
| `#pv` | image preview |
| `#detection`, `#detectedBrand`, `#confidence`, `#note` | detection result strip |
| `select[name=brand]`, `select[name=model]` | brand and dependent model list |
| `input[name=year]`, `input[name=mileage_km]` | numeric fields |
| `select[name=transmission]`, `[name=fuel]`, `[name=colour]` | enum fields |
| `#status`, `#out` | progress and result panel |

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant P as index.html
    participant A as FastAPI

    U->>P: opens the page
    P->>A: GET /options
    A-->>P: models map, enum lists
    P->>P: fills dropdowns, calls updateModels()

    U->>P: chooses a photo
    P->>P: shows preview
    P->>A: POST /detect-brand (FormData: file)
    A-->>P: brand, confidence
    P->>P: setDetectionResult(), selects the brand

    U->>P: completes the form, presses Predict
    P->>A: POST /predict (FormData: file + 7 fields)
    A-->>P: price, error_pct
    P->>P: writes the result into #out
```

Why no framework: the page has one form and two requests. A framework would add a
build step and a dependency tree for no gain, and the requirement was that the
application runs offline on any machine.

---

## 4. Backend Architecture

`src/app.py`, 262 lines, FastAPI + uvicorn.

**Startup, in order:**

1. `core.paths` resolves `PROJECT_ROOT` from its own file location.
2. `torch.load(models/best_image.pth)` → `CarPriceNet(ck["sizes"], ck["use_image"])`
   → `load_state_dict` → `.eval()`.
3. `torch.load(models/best_effnet_b0.pth)` → `efficientnet_b0(weights=None)` with
   `classifier[1] = Linear(1280, 18)` → `load_state_dict` → `.to(DEVICE)` →
   `.eval()`.
4. `brand_lookup` is built once: the price model's 57 brand names, normalised,
   mapped back to themselves.

**Endpoints:**

| Route | Method | Handler | Returns |
|---|---|---|---|
| `/` | GET | `home()` | `FileResponse(frontend/index.html)` |
| `/options` | GET | `options()` | `models`, `use_image`, `transmission`, `fuel`, `colour` |
| `/detect-brand` | POST | `detect_brand(file)` | `{brand, confidence}` |
| `/predict` | POST | `predict(file, 7 fields)` | `{price, error_pct}` |

Device selection is per model: `DEVICE = "cuda" if torch.cuda.is_available() else
"cpu"`. Both models work on CPU.

---

## 5. API Request Lifecycle

One `/predict` request, traced:

```mermaid
flowchart TD
    A["POST /predict<br/>multipart"] --> B{"Image readable?"}
    B -->|no| E1["400 — الملف المرفوع ليس صورة صحيحة"]
    B -->|yes| C{"brand in price vocab?"}
    C -->|no| E2["400 — الماركة المختارة غير موجودة"]
    C -->|yes| D{"model belongs to brand?"}
    D -->|no| E3["400 — الموديل لا يتبع الماركة المختارة"]
    D -->|yes| F["encode 5 categoricals<br/>vocab[c].get(value, 0)"]
    F --> G["standardise year and mileage<br/>with checkpoint stats"]
    G --> H["transform image<br/>Resize 160, ToTensor, Normalize 0.5"]
    H --> I["CarPriceNet.forward"]
    I --> J["exp(p * ys + ym)"]
    J --> K["round to nearest 1000"]
    K --> L["200 — {price, error_pct}"]
```

Note the order: **all three validations happen before any tensor arithmetic.** A
bad request never reaches a model.

---

## 6. Data Collection Pipeline

```mermaid
flowchart TD
    A["External collector<br/>NOT in this repository"] --> B["listing pages<br/>brand, model, year, mileage,<br/>transmission, fuel, colour, price"]
    B --> C["photograph download<br/>per listing_id"]
    C --> D["image_manifest.csv<br/>one row per photo"]
    D --> E["source_url, posted_at,<br/>capture_method, sha256,<br/>image_index, n_images"]
    E --> F["datasets/price_labels/*.csv<br/>8,669 rows, 896 listings"]
    E --> G["datasets/brand_exterior_v2/<br/>3,902 images after filtering"]
```

**What is verified in this repository:** the schema of the output
(`datasets/price_labels/*.csv`), the provenance columns listed above, and the
hardcoded path to the collector in `prepare_brand_dataset.py`
(`D:\desktop\...\egypt-car-price-collector-v35-image-capture\...`).

**What is not available:** the collector's source, its configuration, and the
8,669 downloaded photographs. The pipeline above is reconstructed from its output
and its path references, not from its code.

---

## 7. Dataset Preparation Pipeline

```mermaid
flowchart TD
    A["image_manifest.csv"] --> B["CLIP interior/exterior classifier<br/>legacy/datasets/brand_data_external/*_clip_results.csv"]
    B --> C{"exterior?"}
    C -->|no| X["dropped"]
    C -->|yes| D["copy to<br/>brand_exterior_v2/&lt;split&gt;/&lt;brand&gt;/&lt;listing&gt;/&lt;n&gt;.jpg"]
    D --> E["write classes.csv<br/>18 brands, class ids"]
    D --> F["write train.csv / val.csv / test.csv<br/>image_path, relative_path, brand,<br/>listing_id, image, split"]
    F --> G["verify: 3,902 images, 893 cars,<br/>splits share zero listings"]
```

Implemented in `src/training/prepare_brand_dataset.py`. The script cannot run
from this repository because the source photographs are not included; it is kept
because it documents how the current dataset was produced.

---

## 8. CNN Architecture

The image tower inside `CarPriceNet` (`src/core/common.py`), written from
scratch, 160×160 input:

| Stage | Operation | Output shape |
|---|---|---|
| 1 | `Conv2d(3→32, 3, pad=1, bias=False)` + `BatchNorm2d` + `ReLU` + `MaxPool2d(2)` | 32 × 80 × 80 |
| 2 | same block 32→64 | 64 × 40 × 40 |
| 3 | same block 64→128 | 128 × 20 × 20 |
| 4 | same block 128→256 | 256 × 10 × 10 |
| 5 | `AdaptiveAvgPool2d(1)` → `Flatten` | 256 |
| 6 | `Linear(256→64)` + `ReLU` + `Dropout(0.4)` | 64 |

Design notes:

- **`bias=False` with BatchNorm** — the normalisation layer has its own shift, so
  the conv bias would be redundant.
- **`AdaptiveAvgPool2d(1)`** — makes the tower independent of the input's spatial
  dimensions, so the same code works at 160 or any other size.
- **Dropout 0.4, higher than the tabular tower's 0.2** — the image tower has far
  more capacity relative to the dataset size.

---

## 9. EfficientNet-B0 Architecture

Used for brand classification. **This is the only pretrained model in the
project.**

```mermaid
flowchart LR
    A["224x224x3"] --> B["Stem: Conv3x3, stride 2"]
    B --> C["MBConv stages 1-7<br/>depthwise separable conv<br/>+ squeeze-and-excite<br/>+ residual"]
    C --> D["Conv1x1 head<br/>1280 channels"]
    D --> E["AdaptiveAvgPool2d(1)"]
    E --> F["Dropout 0.2"]
    F --> G["Linear 1280 to 18<br/>replaces the 1000-class head"]
    G --> H["logits, 18 classes"]
    H --> I["softmax"]
    I --> J["brand + confidence"]
```

| Property | Value |
|---|---|
| Backbone | `torchvision.models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)` |
| Pretraining | ImageNet |
| Original head | `Linear(1280, 1000)` |
| Project head | `Linear(1280, 18)` |
| Parameters | 4,030,606 learnable (5,288,548 is the stock 1000-class model; the head here is 1280 to 18) |
| Input size | 224×224 |
| Normalisation | ImageNet: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` |

### Fine-tuning schedule

| Epochs | Backbone | Head | Learning rate |
|---|---|---|---|
| 1–2 | frozen (`requires_grad=False`) and in `eval()` mode | trainable | 1e-3 |
| 3–30 | unfrozen | trainable | 1e-4 backbone, 5e-4 head |

Optimiser AdamW, weight decay 1e-4; `ReduceLROnPlateau(mode="max", factor=0.5,
patience=2)` from epoch 3; selection by car-level validation accuracy. Best
checkpoint at epoch 19.

The backbone is held in `eval()` mode during the frozen phase on purpose: in
`train()` mode its BatchNorm running statistics keep updating even with gradients
disabled, which would let the "frozen" features drift.

At inference `src/app.py` builds the same architecture with `weights=None` — the
checkpoint supplies every tensor, so nothing is downloaded at serve time.

---

## 10. CarPriceNet Architecture

`src/core/common.py`, 41 lines, no pretrained weights anywhere.

```mermaid
flowchart TB
    subgraph Cat["Categorical tower"]
        B["brand → Embedding 57"] --> CAT
        M["model → Embedding 244"] --> CAT
        T["transmission → Embedding 2"] --> CAT
        F["fuel → Embedding 5"] --> CAT
        C["colour → Embedding 19"] --> CAT
        CAT["concat"]
    end

    subgraph Num["Numeric tower"]
        Y["year → (x - 2020.875) / 5.114"]
        K["mileage_km → (x - 82730.7) / 70729.7"]
    end

    CAT --> TAB["Linear → 256 → ReLU → Dropout 0.2<br/>→ Linear → 128 → ReLU"]
    Y --> TAB
    K --> TAB

    IMG["160x160x3"] --> CNN["4 conv blocks → 256<br/>→ AdaptiveAvgPool → Linear 64"]
    CNN --> FUSE

    TAB --> FUSE["concat → 192"]
    FUSE --> HEAD["Linear 192→64 → ReLU → Linear 64→1"]
    HEAD --> OUT["scalar p"]
    OUT --> PRICE["price = exp(p * 0.8291 + 14.3531)"]
```

| Element | Value |
|---|---|
| Embedding width | `min(32, n//2 + 1)` per field, where `n` is the table's row count |
| Vocabulary sizes | brand 57, model 244, transmission 2, fuel 5, colour 19 |
| Embedding tables | 58 / 245 / 3 / 6 / 20 rows: each vocabulary plus a reserved index 0 |
| Embedding widths | brand 30, model 32, transmission 2, fuel 4, colour 11 |
| Tabular input | 30+32+2+4+11 embeddings + 2 numeric = 81 values |
| Numeric stats | year 2020.875 ± 5.114; mileage 82,730.7 ± 70,729.7 |
| Target stats | `ym = 14.3531`, `ys = 0.8291` |
| Parameters | 481,479 with image / 72,039 without |
| Loss | `SmoothL1Loss` |
| Optimiser | `AdamW(lr=1e-3, weight_decay=1e-2)` |

The tabular arm is the same network with `use_image=False`: the CNN is not
constructed at all, and the head takes 128 inputs instead of 192.

Every value in that table is read from the checkpoint. The label table shipped in
`datasets/price_labels/` is a reconstruction covering only the 18 brands that
have photographs, and it rebuilds an 18 / 179 / 2 / 3 / 19 vocabulary with
`ym = 14.4072`, so a fresh training run here produces a smaller model (63,021
parameters) rather than this one. The table the price model was trained on is not
in the archive; see README §12.2.

---

## 11. Image Feature Extraction

Two different preprocessing paths, for two different models:

| | Brand model | Price model |
|---|---|---|
| Size | 224×224 | 160×160 |
| Train transform | `RandomResizedCrop(224, scale=(0.80, 1.0))` + `RandomHorizontalFlip` + `ColorJitter(0.15)` | `RandomResizedCrop(160, scale=(0.7, 1.0))` + `RandomHorizontalFlip` + `ColorJitter(0.2)` |
| Eval transform | `Resize(256)` → `CenterCrop(224)` | `Resize((160, 160))` |
| Normalisation | ImageNet mean/std | mean 0.5, std 0.5 |

Why different: the brand model is a pretrained ImageNet network and must receive
ImageNet-style input. The price model's CNN is trained from scratch, so it has no
inherited expectation; mean 0.5 / std 0.5 maps pixels to roughly `[-1, 1]`, which
trains well from a random initialisation.

Why 160 for price: the price signal is mostly the car's class and condition, not
fine texture. Halving the linear size quarters the compute of the CNN tower with
no measurable loss.

---

## 12. Tabular Feature Processing

**Categorical fields** become embedding indices:

```python
vocab[c] = {value: i + 1 for i, value in enumerate(sorted(unique_values))}
```

Index 0 is reserved for "unknown", so at inference `vocab[c].get(value, 0)` means
an unseen category degrades to the unknown embedding instead of raising. The
vocabularies are built from the **training split only** and then stored inside
the checkpoint, so inference cannot invent an index that was never trained.

**Numeric fields** are standardised with training-split statistics:

```python
num[c] = (value - stats[c][0]) / stats[c][1]
```

Without this, mileage (up to ~70,000) would dominate year (~2,020) in the first
linear layer.

**The target** is transformed twice: `log(price)` to compress a 265,000 to
18,200,000 range, then standardised with `ym`/`ys`. Both constants travel inside
the checkpoint, so the inverse transform at inference is exact.

---

## 13. Model Training Pipeline

```mermaid
flowchart TD
    subgraph Price["train_price.py"]
        P1["manifest CSV"] --> P2{"image file exists?"}
        P2 -->|no| P3["row dropped, counted"]
        P2 -->|yes| P4["split by listing_id<br/>RandomState(42), 80/10/10"]
        P4 --> P5["fit vocab, year/mileage stats,<br/>ym/ys on TRAIN only"]
        P5 --> P6["train up to 40 epochs<br/>AdamW, SmoothL1 on log price"]
        P6 --> P7["each epoch: val MAE and MAPE"]
        P7 --> P8{"val MAPE improved?"}
        P8 -->|yes| P9["save checkpoint"]
        P8 -->|no, 7 times| PX["early stop"]
        P9 --> P10["evaluate selected checkpoint on TEST<br/>write results/price_test_metrics.csv"]
    end

    subgraph Brand["train_brand.py"]
        B1["split CSVs"] --> B2["CarDataset<br/>validates every image path"]
        B2 --> B3["WeightedRandomSampler<br/>handles class imbalance"]
        B3 --> B4["epochs 1-2: backbone frozen,<br/>head only at 1e-3"]
        B4 --> B5["epoch 3+: full fine-tune,<br/>1e-4 features / 5e-4 head"]
        B5 --> B6["each epoch: image acc,<br/>car acc, macro F1 on val"]
        B6 --> B7{"car accuracy improved?"}
        B7 -->|yes| B8["save best_effnet_b0.pth"]
        B8 --> B9["append to training_history.csv"]
    end
```

Both loops share a principle: **the test split is touched exactly once**, by the
checkpoint already selected on validation.

---

## 14. Model Evaluation Pipeline

```mermaid
flowchart LR
    A["test.csv<br/>410 images, 89 cars"] --> B["EfficientNet-B0"]
    B --> C["per-image softmax"]
    C --> D["aggregate_by_listing<br/>mean over a car's photos"]
    D --> E["one prediction per car"]
    E --> F["accuracy, per-brand P/R/F1,<br/>18x18 confusion matrix"]
    F --> G["results/test_car_predictions.csv<br/>results/test_brand_metrics.csv<br/>results/confusion_matrix.csv"]
```

Aggregating before scoring is the key step. Scoring per image would count the
same car several times and reward the model for getting the easy angles right.

The price model has no separate evaluation script: its evaluation lives at the end
of `train_price.py`, because it needs the test split that the training run itself
created.

---

## 15. Model Loading and Inference

```python
ck = torch.load(path, map_location="cpu", weights_only=False)
net = CarPriceNet(ck["sizes"], ck["use_image"])
net.load_state_dict(ck["state"])
net.eval()
```

| Call | Why |
|---|---|
| `weights_only=False` | the checkpoints carry plain Python objects (vocab dicts, stats tuples, class lists) alongside tensors |
| `ck["sizes"]`, `ck["use_image"]` | the architecture is rebuilt from the checkpoint, never hard-coded, so a checkpoint can never be loaded into the wrong shape |
| `load_state_dict` | `strict=True` by default: a missing or extra tensor raises instead of loading partially |
| `.eval()` | switches BatchNorm to running statistics and disables dropout |
| `torch.inference_mode()` | no autograd graph, lower memory, faster |

What each checkpoint carries beyond weights:

| Checkpoint | Extra keys |
|---|---|
| `best_image.pth`, `best_tabular.pth` | `sizes, use_image, vocab, stats, ym, ys, val_mape, models` |
| `best_effnet_b0.pth` | `model_name, classes, num_classes, image_size, best_epoch, val_car_accuracy, val_car_macro_f1` |

`models` is the brand → model-list map the frontend uses to build its second
dropdown. It is training output, not configuration.

---

## 16. Data Flow Between Components

| From → To | What crosses | Format |
|---|---|---|
| browser → `/detect-brand` | the photo | `multipart/form-data`, field `file` |
| `/detect-brand` → EfficientNet | `[1, 3, 224, 224]` float tensor | in memory |
| EfficientNet → endpoint | `(brand: str, confidence: float)` | Python |
| endpoint → browser | `{"brand", "confidence"}` | JSON |
| browser → `/predict` | photo + 7 fields | `multipart/form-data` |
| `/predict` → CarPriceNet | image `[1,3,160,160]`, cat `[1,5]` int64, num `[1,2]` float32 | in memory |
| CarPriceNet → endpoint | one scalar | Python float |
| endpoint → browser | `{"price", "error_pct"}` | JSON |
| `train_brand.py` → `evaluate_brand.py` | `best_effnet_b0.pth` | file |
| `prepare_brand_dataset.py` → `train_brand.py` | split CSVs + image tree | files |

```mermaid
flowchart TD
    A["User photo + form"] --> B["/detect-brand"]
    B --> C["EfficientNet-B0"]
    C --> D["brand string"]
    D --> E["normalize_brand"]
    E --> F["price vocabulary lookup"]
    A --> G["/predict"]
    F --> G
    G --> H["categorical indices"]
    G --> I["standardised numerics"]
    G --> J["160x160 image tensor"]
    H --> K["CarPriceNet"]
    I --> K
    J --> K
    K --> L["log price"]
    L --> M["exp and rescale"]
    M --> N["price in EGP"]
    N --> O["result panel"]
```

---

## 17. Error Handling

Every failure path in `app.py`, exhaustively:

| Condition | Status | Message |
|---|---|---|
| uploaded bytes do not open as an image (`/detect-brand`) | 400 | الملف المرفوع ليس صورة صحيحة |
| uploaded bytes do not open as an image (`/predict`) | 400 | الملف المرفوع ليس صورة صحيحة |
| `brand` not in `price_ck["vocab"]["brand"]` | 400 | الماركة المختارة غير موجودة |
| `model` not in `price_ck["models"][brand]` | 400 | الموديل لا يتبع الماركة المختارة |
| classifier brand absent from the price vocabulary | 500 | الماركة {x} غير موجودة في موديل التسعير |

There is no global exception handler, no logging framework and no retry logic.
A failure anywhere else surfaces as FastAPI's default 500. That is acceptable for
a local demonstration and is listed as a limitation in the README.

Training and evaluation scripts fail loudly instead: `CarDataset` raises
`FileNotFoundError` at construction if any image is missing, and `train_price.py`
exits with `مفيش صور، راجع --root` if no image resolves.

---

## 18. Dependencies Between Modules

```
src/app.py
├── core.common        (CarPriceNet, transform, CATS, NUMS, clean)
└── core.paths         (MODELS_DIR, FRONTEND_DIR)

src/training/train_price.py
├── core.common
└── core.paths         (MODELS_DIR, RESULTS_DIR, PRICE_LABELS_DIR)

src/training/train_brand.py
└── core.paths         (MODELS_DIR, RESULTS_DIR, BRAND_DATASET_DIR, resolve_image)

src/evaluation/evaluate_brand.py
└── core.paths         (MODELS_DIR, RESULTS_DIR, BRAND_DATASET_DIR, resolve_image)

src/training/prepare_brand_dataset.py
└── core.paths         (BRAND_DATASET_DIR, LEGACY_DIR)

frontend/index.html    (no code dependency; depends on the HTTP contract only)
```

```mermaid
flowchart BT
    PATHS["core/paths.py"]
    COMMON["core/common.py"]
    APP["app.py"]
    TP["training/train_price.py"]
    TB["training/train_brand.py"]
    EV["evaluation/evaluate_brand.py"]
    PB["training/prepare_brand_dataset.py"]
    UI["frontend/index.html"]

    PATHS --> APP
    PATHS --> TP
    PATHS --> TB
    PATHS --> EV
    PATHS --> PB
    COMMON --> APP
    COMMON --> TP
    UI -.->|"HTTP only"| APP
```

No training or evaluation script imports another one. `core` is the only shared
layer, and it is a leaf: it imports nothing from the project.

---

## 19. Checkpoints and Model Artifacts

| File | Size | Contents | Produced by | Consumed by |
|---|---|---|---|---|
| `models/best_image.pth` | 1.86 MB | `state, sizes, use_image=True, vocab, stats, ym, ys, val_mape=20.7558, models` | `train_price.py` | `app.py` |
| `models/best_tabular.pth` | 295 KB | same, `use_image=False`, `val_mape=20.1026` | `train_price.py --no-image` | `app.py` (via `MODEL` env var) |
| `models/best_effnet_b0.pth` | 15.7 MB | `model_name, model_state_dict, classes, num_classes=18, image_size=224, best_epoch=19, val_car_accuracy=0.7444, val_car_macro_f1=0.6984` | `train_brand.py` | `app.py`, `evaluate_brand.py` |
| `legacy/checkpoints/best_brand.pth` | 1.63 MB | `state, classes, size, val_accuracy` — the superseded from-scratch brand model | `legacy/code/train_brand_from_scratch.py` | nothing |
| `legacy/checkpoints/best_brand_external.pth` | 1.63 MB | same, earlier split | idem | nothing |

Results, not artifacts, but produced alongside:

| File | Rows | Produced by |
|---|---|---|
| `results/training_history.csv` | 26 epochs | `train_brand.py` |
| `results/test_brand_metrics.csv` | 18 brands | `evaluate_brand.py` |
| `results/test_car_predictions.csv` | 89 cars | `evaluate_brand.py` |
| `results/confusion_matrix.csv` | 18×18 | `evaluate_brand.py` |

No checkpoint is ever overwritten silently: `train_brand.py` checks whether the
target file exists before starting, and `train_price.py` writes to a fixed name
per arm.

---

## 20. Design Decisions and Trade-offs

| Decision | Alternative rejected | Why |
|---|---|---|
| **Split by `listing_id`, not by image** | random split over rows | several photos of one car would land on both sides of the split and inflate every metric |
| **Car-level accuracy as the selection metric** | image-level accuracy | a car counts once; image accuracy rewards getting easy angles right |
| **Two separate models** instead of one multi-task network | one backbone, two heads | the price model must accept brand and model as inputs; folding both tasks into one network would couple the brand classifier's errors into the price and make the ablation impossible |
| **From-scratch CNN for price, pretrained EfficientNet for brand** | pretrained backbones for both | the price model's job is a controlled comparison of image against tabular; a pretrained backbone would confound that. The brand model has no such constraint and benefits from ImageNet features on a 3,902-image dataset |
| **Late fusion by concatenation** | attention or gating between modalities | with 893 cars, a more complex fusion layer has more parameters than the data can support. Concatenation is also what makes the ablation honest: remove the tower, keep the head |
| **Log target + Huber loss** | raw price + MSE | prices span two orders of magnitude; MSE on raw prices lets a handful of expensive cars dominate the gradient |
| **Embeddings for categoricals** | one-hot encoding | 244 models one-hot is a sparse 244-vector; an embedding learns 32 dense dimensions and lets similar models cluster |
| **Index 0 reserved for "unknown"** | raise on unseen category | a new model name at inference should degrade, not crash the request |
| **Both checkpoints loaded at import** | lazy load on first request | the first request would otherwise pay a 15.7 MB read plus two `load_state_dict` calls; the cost is paid once at startup |
| **Architecture rebuilt from the checkpoint** (`ck["sizes"]`, `ck["use_image"]`) | hard-coded shapes in `app.py` | a checkpoint can then never be loaded into the wrong model |
| **Brand name string as the join between models** | shared class index | the two vocabularies differ (18 vs 57) and are trained separately. The cost is an HTTP 500 if they diverge; the benefit is that each model keeps its own label space |
| **FastAPI** | Flask, Django | typed request bodies, automatic validation, native `async` file uploads, and a built-in `TestClient` that made the install checker possible |
| **Single-file frontend, no framework** | React/Vue | one form and two requests; a build step would add a toolchain and an offline-hostile dependency for no benefit |
| **`error_pct` returned as a constant** | removing the field, or inventing a per-prediction interval | the field is the model's stored validation MAPE. It is documented as such and listed as a limitation rather than silently changed |
| **Paths resolved in one module** | `os.path.dirname(__file__)` in each script | the original project broke when files moved and on any machine but the author's; `core/paths.py` plus `resolve_image()` fixed both |
| **Datasets and checkpoints kept out of git** | committing everything | 400 MB of binaries in version control is unmanageable and makes every clone expensive |

---

## Appendix — Verified facts and open questions

**Verified by reading the code or the artifacts**

- All parameter counts, vocabulary sizes, statistics and metric values quoted above.
- The three active checkpoints are byte-identical to the originals (sha256).
- 3,902 of 3,902 dataset images resolve; the three splits share zero listings.
- The brand evaluation reproduces the recorded confusion matrix and per-brand
  metrics exactly.
- The API returns byte-identical responses to the pre-cleanup version.

**Not verifiable from this repository**

- The collector's implementation, its configuration, and the identity of the
  listing site(s) it reads.
- The price model's test MAE and MAPE, which were printed and never saved.
- The 8,669 price photographs, which are absent.
- Any authorship or contribution claim: the project carries no commit history and
  no file headers.
