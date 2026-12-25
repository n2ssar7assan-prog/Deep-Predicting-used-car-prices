# Code changes, and why

No model architecture, weight, hyper-parameter, prediction rule or preprocessing
constant was changed. Every edit below is a path, an import, a file location, or
an additive output. The proof that behaviour is unchanged is in
`reports/TESTS.md`: the restructured app returns byte-identical responses to the
original app on the same inputs, and the brand evaluation reproduces the recorded
confusion matrix and per-brand metrics exactly.

---

## New files

### `src/core/paths.py`
One place that decides where everything lives, resolved from the file's own
location:

```python
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR, DATASETS_DIR, FRONTEND_DIR, RESULTS_DIR, LEGACY_DIR
BRAND_DATASET_DIR = DATASETS_DIR / "brand_exterior_v2"
PRICE_LABELS_DIR  = DATASETS_DIR / "price_labels"
```

and one helper:

```python
def resolve_image(row, dataset_dir):
    rel = row.get("relative_path")
    if rel:
        candidate = Path(str(rel).replace("\\", "/"))
        if not candidate.is_absolute():
            candidate = dataset_dir / candidate
        if candidate.is_file():
            return candidate
    return Path(str(row.get("image_path", "")))
```

**Why:** the original scripts computed paths from `Path(__file__).parent`, which
broke the moment a file moved into a subfolder, and they read the absolute
`image_path` column, which broke on any machine but the original one.

### `src/core/__init__.py`, `src/training/__init__.py`, `src/evaluation/__init__.py`
Empty package markers so `from core.paths import ...` works when a script inside
`src/training/` is run directly.

### `scripts/verify_install.py`
Runs the four checks described in `reports/TESTS.md`. Purely additive.

### `scripts/restore_images.py`
Restores the image tree from the original archive, decoding the `#Uxxxx` folder
names. Purely additive; not needed in normal use.

### `run_app.bat`, `run_app.sh`, `.gitignore`, `requirements.txt`
Convenience and dependency pinning. `requirements.txt` replaces the original
eight unpinned lines.

---

## Modified files

### `src/app.py` (was `car_price/car_price/app.py`)

| Line | Before | After | Why |
|---|---|---|---|
| import | `from common import *` | `from core.common import *`<br>`from core.paths import MODELS_DIR, FRONTEND_DIR` | the module moved into `src/core/` |
| 23 | `BASE_DIR = os.path.dirname(os.path.abspath(__file__))` | `BASE_DIR = str(MODELS_DIR)` | checkpoints no longer live next to the source |
| 47–50 | `os.path.join(BASE_DIR, "brand_data_exterior_v2", "checkpoints", "best_effnet_b0.pth")` | `os.path.join(BASE_DIR, "best_effnet_b0.pth")` | same reason |
| 114 | `os.path.join(BASE_DIR, "static", "index.html")` | `os.path.join(str(FRONTEND_DIR), "index.html")` | the front end moved to `frontend/` |

Nothing else changed. The two `torch.load` calls, both `load_state_dict` calls,
the transforms, the brand-name bridge, the validation rules and both response
shapes are untouched.

### `src/core/common.py` (was `common.py`)
Moved only. Not one character changed.

### `src/training/train_price.py` (was `train.py`)

| Change | Why |
|---|---|
| added `sys.path.insert(0, ...parents[1])` before `from core.common import *` | the script now lives one level deeper |
| `--csv` default: `"image_manifest.csv"` → `datasets/price_labels/manifest_reconstructed.csv` | the original manifest is not in the archive; the reconstructed table is the usable equivalent |
| `--root` default: `"."` → `datasets/price_labels` | the folder that holds `images/` |
| checkpoint path: `"best_image.pth"` → `MODELS_DIR / "best_image.pth"` (same for the tabular arm), with `MODELS_DIR.mkdir(...)` first | checkpoints now live in `models/` |
| **added** a write of `results/price_test_metrics.csv` after the test evaluation | the original printed `TEST: MAE … MAPE …` and saved nothing, so the price model had no persisted result anywhere. This is additive: it writes the same numbers it already printed, and does not affect training, selection or prediction. |

No change to the split, the model, the loss, the optimiser, the early-stopping
rule or the evaluation formula.

### `src/training/train_brand.py` (was `train_brand_effnet.py`)

| Change | Why |
|---|---|
| added `sys.path` insert and `from core.paths import ...` | new location |
| `DATA_DIR = PROJECT / "brand_data_exterior_v2"` → `BRAND_DATASET_DIR` | dataset moved |
| `OUTPUT_DIR = DATA_DIR / "checkpoints"` → `MODELS_DIR` | checkpoints belong in `models/` |
| `HISTORY_FILE = OUTPUT_DIR / "training_history.csv"` → `RESULTS_DIR / "training_history.csv"` | the training history is a result, not a model |
| **`image_path = Path(row["image_path"])` → `image_path = resolve_image(row, DATA_DIR)`** (two places) | this is the portability fix. The CSV's `image_path` holds an absolute `D:\...` path; `relative_path` holds the portable one. |
| added `mkdir` for the two output folders | they may not exist on a fresh machine |

The dataset class, the sampler, the model, the epochs, the augmentation, the
selection rule and the checkpoint contents are unchanged.

### `src/evaluation/evaluate_brand.py` (was `test_brand_effnet.py`)

| Change | Why |
|---|---|
| added `sys.path` insert and `from core.paths import ...` | new location |
| `DATA_DIR` → `BRAND_DATASET_DIR`, `CHECKPOINT` → `MODELS_DIR / "best_effnet_b0.pth"`, `OUTPUT_DIR` → `RESULTS_DIR` | new layout |
| **`Path(row["image_path"])` → `resolve_image(row, DATA_DIR)`** (two places, including inside `__getitem__`) | the portability fix |

Metrics computation, aggregation and file formats are unchanged.

### `src/training/prepare_brand_dataset.py` (was `prepare_brand_exterior_v2.py`)

| Change | Why |
|---|---|
| `PROJECT / "brand_data_external"` → `LEGACY_DIR / "datasets" / "brand_data_external"` | its input is now the archived split |
| `PROJECT / "brand_data_exterior_v2"` → `BRAND_DATASET_DIR` | output location |
| the hardcoded photo root is now `os.environ.get("COLLECTOR_IMAGES_ROOT", <original path>)` | the original path stays as the default, but the script can now be pointed somewhere else without editing it |

The script still cannot run from this package, because the photo collection it
reads is not included. That was true before the change as well.

### `frontend/index.html`
Moved only. Not one character changed.

---

## What was deliberately NOT changed

- No model architecture, layer, embedding size or parameter count.
- No checkpoint file: the three active `.pth` files are byte-identical to the
  originals (verified by sha256).
- No training hyper-parameter: epochs, batch sizes, learning rates, augmentation,
  early stopping, seed.
- No row of any dataset CSV: added, removed or reordered.
- No prediction logic: the `error_pct` field still returns the stored validation
  MAPE, exactly as before. It is documented as a fixed number in the README and
  the pipeline doc rather than silently "improved", because changing it would
  change the API's meaning.
- No author names, no contribution claims, no invented metrics.
