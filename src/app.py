
import io
import os
import math
import unicodedata

import torch
import torch.nn as nn

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from torchvision import models, transforms

from core.common import *
from core.paths import MODELS_DIR, FRONTEND_DIR


# =====================================================
# PRICE MODEL - ORIGINAL MODEL
# =====================================================

BASE_DIR = str(MODELS_DIR)

price_path = os.getenv(
    "MODEL",
    os.path.join(BASE_DIR, "best_image.pth")
)

price_ck = torch.load(price_path, map_location="cpu")

price_net = CarPriceNet(
    price_ck["sizes"],
    price_ck["use_image"]
)

price_net.load_state_dict(price_ck["state"])
price_net.eval()


# =====================================================
# BRAND MODEL - EFFICIENTNET B0
# =====================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

brand_checkpoint = os.path.join(
    BASE_DIR,
    "best_effnet_b0.pth"
)

brand_ck = torch.load(
    brand_checkpoint,
    map_location=DEVICE,
    weights_only=False
)

brand_classes = brand_ck["classes"]

brand_net = models.efficientnet_b0(weights=None)

brand_net.classifier[1] = nn.Linear(
    brand_net.classifier[1].in_features,
    len(brand_classes)
)

brand_net.load_state_dict(brand_ck["model_state_dict"])
brand_net.to(DEVICE)
brand_net.eval()


brand_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================================
# MATCH BRAND NAMES WITH PRICE MODEL VOCAB
# =====================================================

def normalize_brand(value):
    value = clean(value)

    return "".join(
        ch for ch in value
        if unicodedata.category(ch) != "Cf"
    ).strip()


price_brands = price_ck["vocab"]["brand"]

brand_lookup = {
    normalize_brand(name): name
    for name in price_brands.keys()
}


# =====================================================
# FASTAPI
# =====================================================

app = FastAPI()


@app.get("/")
def home():
    return FileResponse(
        os.path.join(str(FRONTEND_DIR), "index.html")
    )


@app.get("/options")
def options():
    return {
        "models": price_ck["models"],
        "use_image": price_ck["use_image"],
        **{
            c: list(price_ck["vocab"][c])
            for c in ["transmission", "fuel", "colour"]
        }
    }


# =====================================================
# AUTOMATIC BRAND DETECTION
# =====================================================

@app.post("/detect-brand")
async def detect_brand(file: UploadFile = File(...)):

    try:
        image_bytes = await file.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="الملف المرفوع ليس صورة صحيحة"
        )

    tensor = brand_transform(img).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        output = brand_net(tensor)

        probabilities = torch.softmax(
            output.float(),
            dim=1
        )[0]

        confidence, index = torch.max(
            probabilities,
            dim=0
        )

    detected_brand = brand_classes[index.item()]

    # Match detected brand to the exact price-model vocabulary key
    matched_brand = brand_lookup.get(
        normalize_brand(detected_brand)
    )

    if matched_brand is None:
        raise HTTPException(
            status_code=500,
            detail=f"الماركة {detected_brand} غير موجودة في موديل التسعير"
        )

    return {
        "brand": matched_brand,
        "confidence": round(confidence.item() * 100, 2)
    }


# =====================================================
# PRICE PREDICTION
# =====================================================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    brand: str = Form(...),
    model: str = Form(...),
    year: int = Form(...),
    mileage_km: int = Form(...),
    transmission: str = Form(...),
    fuel: str = Form(...),
    colour: str = Form(...)
):

    try:
        img = Image.open(
            io.BytesIO(await file.read())
        ).convert("RGB")

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="الملف المرفوع ليس صورة صحيحة"
        )

    # Validate selected brand
    if brand not in price_ck["vocab"]["brand"]:
        raise HTTPException(
            status_code=400,
            detail="الماركة المختارة غير موجودة"
        )

    # Validate model belongs to selected brand
    available_models = price_ck["models"].get(brand, [])

    if model not in available_models:
        raise HTTPException(
            status_code=400,
            detail="الموديل لا يتبع الماركة المختارة"
        )

    v = dict(
        brand=brand,
        model=model,
        transmission=transmission,
        fuel=fuel,
        colour=colour,
        year=year,
        mileage_km=mileage_km
    )

    cat = torch.tensor([[
        price_ck["vocab"][c].get(v[c], 0)
        for c in CATS
    ]])

    num = torch.tensor([[
        (
            v[c] - price_ck["stats"][c][0]
        ) / price_ck["stats"][c][1]
        for c in NUMS
    ]], dtype=torch.float32)

    with torch.inference_mode():

        p = price_net(
            transform()(img).unsqueeze(0),
            cat,
            num
        ).item()

    predicted_price = math.exp(
        p * price_ck["ys"] + price_ck["ym"]
    )

    return {
        "price": round(predicted_price, -3),
        "error_pct": round(price_ck["val_mape"], 1)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
