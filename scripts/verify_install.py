#!/usr/bin/env python3
"""Check that this project can actually run on this machine.

Run from the project root:   python scripts/verify_install.py

Checks, in order:
  1. every dependency imports
  2. all three checkpoints load and match their model definitions
  3. every dataset row resolves to an image on disk
  4. the API answers /options, /detect-brand and /predict in-process

Exit code 0 only if every check passes.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

failures = []


def check(name, fn):
    try:
        detail = fn()
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""))
    except Exception as exc:
        failures.append(name)
        print(f"  FAIL  {name}  -> {type(exc).__name__}: {exc}")


def deps():
    import torch, torchvision, numpy, pandas, PIL, fastapi, uvicorn, multipart
    return f"torch {torch.__version__}, torchvision {torchvision.__version__}, fastapi {fastapi.__version__}"


def checkpoints():
    import torch, torch.nn as nn
    from torchvision import models
    from core.common import CarPriceNet
    from core.paths import MODELS_DIR
    notes = []
    for fname in ("best_image.pth", "best_tabular.pth"):
        ck = torch.load(MODELS_DIR / fname, map_location="cpu", weights_only=False)
        net = CarPriceNet(ck["sizes"], ck["use_image"])
        net.load_state_dict(ck["state"])
        net.eval()
        notes.append(f"{fname}: {sum(p.numel() for p in net.parameters()):,} params")
    ck = torch.load(MODELS_DIR / "best_effnet_b0.pth", map_location="cpu", weights_only=False)
    net = models.efficientnet_b0(weights=None)
    net.classifier[1] = nn.Linear(net.classifier[1].in_features, len(ck["classes"]))
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    notes.append(f"best_effnet_b0.pth: {len(ck['classes'])} classes")
    return "; ".join(notes)


def images():
    import csv
    from core.paths import BRAND_DATASET_DIR, resolve_image
    total = ok = 0
    for split in ("train", "val", "test"):
        path = BRAND_DATASET_DIR / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        with open(path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                total += 1
                if resolve_image(row, BRAND_DATASET_DIR).is_file():
                    ok += 1
    if ok != total:
        raise RuntimeError(f"{total - ok} of {total} images missing")
    return f"{ok}/{total} images"


def api():
    from fastapi.testclient import TestClient
    import app as appmod
    from core.paths import BRAND_DATASET_DIR
    client = TestClient(appmod.app)

    if client.get("/").status_code != 200:
        raise RuntimeError("GET / did not return 200")
    opts = client.get("/options").json()
    if not opts.get("models"):
        raise RuntimeError("GET /options returned no brands")

    sample = next((BRAND_DATASET_DIR / "test").rglob("*.jpg"))
    with open(sample, "rb") as fh:
        r = client.post("/detect-brand", files={"file": ("a.jpg", fh, "image/jpeg")})
    if r.status_code != 200:
        raise RuntimeError(f"/detect-brand {r.status_code}: {r.text}")
    detected = r.json()

    brand = sorted(opts["models"])[0]
    model = opts["models"][brand][0]
    payload = {"brand": brand, "model": model, "year": 2019, "mileage_km": 90000,
               "transmission": opts["transmission"][1], "fuel": opts["fuel"][1],
               "colour": opts["colour"][4]}
    with open(sample, "rb") as fh:
        r = client.post("/predict", files={"file": ("a.jpg", fh, "image/jpeg")}, data=payload)
    if r.status_code != 200:
        raise RuntimeError(f"/predict {r.status_code}: {r.text}")
    price = r.json()
    return f"detected {detected['brand']} ({detected['confidence']}%), predicted {price['price']:,.0f} EGP"


print("CarVision install check")
print(f"project root: {ROOT}\n")
check("dependencies import", deps)
check("checkpoints load", checkpoints)
check("dataset images resolve", images)
check("API answers end to end", api)
print()
if failures:
    print(f"FAILED: {len(failures)} check(s): {', '.join(failures)}")
    sys.exit(1)
print("All checks passed. Start the app with:  python src/app.py")
