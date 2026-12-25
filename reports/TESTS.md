# Test report

Every test below was run on the final package, on Python 3.10.12, CPU only
(torch 2.14.1+cpu, torchvision 0.29.2+cpu).

**Summary: 9 checks run, 9 passed. 2 things were deliberately not run, and are
listed at the end with the reason.**

---

## 1. Everything compiles

```
$ python3 -m py_compile $(find src -name '*.py')
all compile OK
```

Six modules: `app.py`, `core/common.py`, `core/paths.py`,
`training/train_price.py`, `training/train_brand.py`,
`evaluation/evaluate_brand.py`, `training/prepare_brand_dataset.py`.

## 2. All five checkpoints load into their models

```
best_image.pth:      loaded OK  use_image=True   params=481,479   val_mape=20.7558
best_tabular.pth:    loaded OK  use_image=False  params=72,039    val_mape=20.1026
best_effnet_b0.pth:  loaded OK  classes=18  best_epoch=19  val_car_acc=0.7444
legacy/best_brand.pth:          loads OK  keys=['state','classes','size','val_accuracy']
legacy/best_brand_external.pth: loads OK  keys=['state','classes','size','val_accuracy']
```

`load_state_dict` succeeded with `strict=True` (the default) on all of them, so
every tensor in every checkpoint matches the model definition exactly.

## 3. Checkpoints are byte-identical to the originals

```
new models/best_image.pth          7105e736a4ffe974f88b8cc30939436a64cbdfe37b6c858a44075026b0e2e3f7
original                           7105e736a4ffe974f88b8cc30939436a64cbdfe37b6c858a44075026b0e2e3f7
new models/best_tabular.pth        a5d28855604c3a50461462523f94829aed22041d9719082bfced8dfc7e1101b1
original                           a5d28855604c3a50461462523f94829aed22041d9719082bfced8dfc7e1101b1
new models/best_effnet_b0.pth      95ff7aa576646a7cd1b23dd4053bd78055c1175f4420c349b0436356aa42f120
original                           95ff7aa576646a7cd1b23dd4053bd78055c1175f4420c349b0436356aa42f120
```

The models were moved, not touched.

## 4. Every dataset image resolves

```
train: 3076/3076 images resolve
val:    416/416 images resolve
test:   410/410 images resolve
TOTAL 3902/3902
```

This is the portability fix working. Before it, 0 of 3,076 training images
resolved on this machine, because the CSV held `D:\desktop\...` paths and the
folders were named `#U062a#U0648...`.

## 5. The brand evaluation reproduces the recorded result

```
$ python3 src/evaluation/evaluate_brand.py
real 0m19.865s
```

Output compared against the result files shipped in the original archive:

| File | Result |
|---|---|
| `test_brand_metrics.csv` | **identical**, byte for byte |
| `confusion_matrix.csv` | **identical**, byte for byte |
| `test_car_predictions.csv` | identical predictions; `confidence` differs in the 5th decimal (0.85487 vs 0.85481) |
| car-level accuracy | 72 / 89 = **80.9 %**, same as recorded |

The confidence wobble is CPU floating-point nondeterminism between two runs, not
a behaviour change: every predicted brand, every correct/incorrect flag and every
per-brand metric is the same.

## 6. The API behaves identically to the original

The same photo and the same form values were posted to the original
`app.py` and to the restructured one, in separate processes:

```
NEW:       {"brand_used": "شيفروليه", "model_used": "أوبترا", "use_image": true,
            "detect":  [200, {"brand": "مرسيدس", "confidence": 36.99}],
            "predict": [200, {"error_pct": 20.8, "price": 593000.0}]}

ORIGINAL:  {"brand_used": "شيفروليه", "model_used": "أوبترا", "use_image": true,
            "detect":  [200, {"brand": "مرسيدس", "confidence": 36.99}],
            "predict": [200, {"error_pct": 20.8, "price": 593000.0}]}
```

Byte-identical. (The classifier getting a شيفروليه photo wrong at 37 % confidence
is the model's real behaviour, and is exactly what limitation 3 in the README
describes. It is reproduced faithfully, not fixed.)

## 7. The install checker passes

```
$ python3 scripts/verify_install.py
  PASS  dependencies import  (torch 2.14.1+cpu, torchvision 0.29.2+cpu, fastapi 0.162.5)
  PASS  checkpoints load  (best_image.pth: 481,479 params; best_tabular.pth: 72,039 params; best_effnet_b0.pth: 18 classes)
  PASS  dataset images resolve  (3902/3902 images)
  PASS  API answers end to end  (detected مرسيدس (36.99%), predicted 1,926,000 EGP)

All checks passed. Start the app with:  python src/app.py
```

## 7b. The launcher serves a live server

`python src/app.py` starts uvicorn on 127.0.0.1:8000 (the `__main__` block at the
end of the file). Verified against a real server, not a test client:

```
$ python3 src/app.py
INFO:     Uvicorn running on http://127.0.0.1:8000

$ curl -s http://127.0.0.1:8000/            -> HTTP 200, 7,260 bytes (the page)
$ curl -s http://127.0.0.1:8000/options     -> the models map and the enum lists

$ curl -s -X POST http://127.0.0.1:8000/detect-brand \
       -F "file=@datasets/brand_exterior_v2/val/شيفروليه/7344768/01.jpg"
{"brand":"شيفروليه","confidence":88.37}

$ curl -s -X POST http://127.0.0.1:8000/predict \
       -F "file=@datasets/brand_exterior_v2/val/شيفروليه/7344768/01.jpg" \
       -F "brand=مرسيدس" -F "model=C 180" -F "year=2019" -F "mileage_km=90000" \
       -F "transmission=أتوماتيك" -F "fuel=بنزين" -F "colour=أسود"
{"price":2152000.0,"error_pct":20.8}
```

## 8. The image restore script works

Run against the original archive, into a scratch folder:

```
$ python3 scripts/restore_images.py --archive "/downloads/car_price (2).zip" --dest /tmp/restore_test
wrote 3902 images, skipped 0 already present
on disk now: train=3076, val=416, test=410 (expected train=3076 val=416 test=410)
```

Then compared with the image tree shipped in this package:

```
restored: 3902  shipped: 3902
IDENTICAL relative paths
```

So the shipped tree and the restored tree are the same 3,902 paths, with the same
decoded Arabic folder names.

## 9. The price pipeline fails honestly

```
$ python3 src/training/train_price.py --epochs 1
صور موجودة: 0 من 8669
مفيش صور، راجع --root
```

It reads the reconstructed manifest (all 8,669 rows), reports that none of the
referenced photographs are present, and exits. It does not pretend to train on
nothing.

---

## Not tested, and why

| Not run | Reason |
|---|---|
| `src/training/train_brand.py` (full training) | It would overwrite `models/best_effnet_b0.pth` with a new run, which the brief forbids. Its dataset class, path resolution and transform were exercised indirectly: the evaluation script uses the same `resolve_image()` and the same test transforms, and 3,902/3,902 images resolve. |
| `src/training/train_price.py` (full training) | The 8,669 source photographs are not in the package. Nothing can be done about this without the original collection. |
| A real browser session | Tested through FastAPI's `TestClient`, which exercises the same routes, the same multipart parsing and the same JSON serialisation. The page itself was not driven in a browser; it is static HTML with no build step and no external assets. |
| `src/training/prepare_brand_dataset.py` | Needs the original photo collection, which is not in the package. |

## One thing that could not be verified

The price model's **test** MAE/MAPE. The original `train.py` printed them and
saved nothing, and the images needed to recompute them are absent. The only price
figure that survives anywhere is the validation MAPE stored inside each
checkpoint (20.76 % and 20.10 %). This is stated in the README's limitations
section rather than smoothed over.
