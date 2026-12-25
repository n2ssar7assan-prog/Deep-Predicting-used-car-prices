import io, math, os, torch
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from common import *

path = os.getenv("MODEL", "best_image.pth")
ck = torch.load(path, map_location="cpu")
net = CarPriceNet(ck["sizes"], ck["use_image"])
net.load_state_dict(ck["state"]); net.eval()
app = FastAPI()

@app.get("/")
def home(): return FileResponse("static/index.html")

@app.get("/options")
def options():
    return {"models": ck["models"], "use_image": ck["use_image"],
            **{c: list(ck["vocab"][c]) for c in ["transmission", "fuel", "colour"]}}

@app.post("/predict")
async def predict(file: UploadFile = File(...), brand: str = Form(...), model: str = Form(...),
                  year: int = Form(...), mileage_km: int = Form(...), transmission: str = Form(...),
                  fuel: str = Form(...), colour: str = Form(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "الملف مش صورة")
    v = dict(brand=brand, model=model, transmission=transmission, fuel=fuel,
             colour=colour, year=year, mileage_km=mileage_km)
    cat = torch.tensor([[ck["vocab"][c].get(v[c], 0) for c in CATS]])
    num = torch.tensor([[(v[c] - ck["stats"][c][0]) / ck["stats"][c][1] for c in NUMS]], dtype=torch.float32)
    with torch.no_grad():
        p = net(transform()(img).unsqueeze(0), cat, num).item()
    return {"price": round(math.exp(p*ck["ys"] + ck["ym"]), -3), "error_pct": round(ck["val_mape"], 1)}
