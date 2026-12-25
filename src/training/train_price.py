import argparse, sys, numpy as np, pandas as pd, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from core.common import *
from core.paths import MODELS_DIR, RESULTS_DIR, PROJECT_ROOT, PRICE_LABELS_DIR

class Cars(Dataset):
    def __init__(self, df, root, train, use_image):
        self.df, self.root, self.use_image = df.reset_index(drop=True), root, use_image
        self.tf = transform(train)
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = torch.zeros(1)
        if self.use_image:
            p = self.root / r.image_path.replace("\\", "/")
            img = self.tf(Image.open(p).convert("RGB"))
        return (img, torch.tensor([r[c+"_id"] for c in CATS]),
                torch.tensor([r[c+"_n"] for c in NUMS], dtype=torch.float32),
                torch.tensor(r.y, dtype=torch.float32), r.listing_id)

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--csv", default=str(PRICE_LABELS_DIR / "manifest_reconstructed.csv"))
    a.add_argument("--root", default=str(PRICE_LABELS_DIR), help="the folder that contains images/")
    a.add_argument("--epochs", type=int, default=40)
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--no-image", action="store_true")
    a = a.parse_args()
    torch.manual_seed(42)
    use_image, root = not a.no_image, Path(a.root)
    df = pd.read_csv(a.csv, encoding="utf-8-sig")
    for c in CATS: df[c] = df[c].map(clean)
    if use_image:
        ok = df.image_path.map(lambda p: (root / p.replace("\\", "/")).is_file())
        print(f"صور موجودة: {ok.sum()} من {len(df)}")
        df = df[ok].copy()
        if df.empty: raise SystemExit("مفيش صور، راجع --root")

    # التقسيم بالإعلان عشان صور نفس العربية ماتتوزعش على train و test
    ids = np.random.RandomState(42).permutation(df.listing_id.unique())
    n = len(ids)
    parts = [ids[:int(.8*n)], ids[int(.8*n):int(.9*n)], ids[int(.9*n):]]
    tr = df[df.listing_id.isin(parts[0])]
    one = tr.drop_duplicates("listing_id")

    vocab = {c: {v: i+1 for i, v in enumerate(sorted(one[c].unique()))} for c in CATS}  # 0 = غير معروف
    stats = {c: (float(one[c].mean()), float(one[c].std())) for c in NUMS}
    y = np.log(one.price_egp)
    ym, ys = float(y.mean()), float(y.std())
    for c in CATS: df[c+"_id"] = df[c].map(vocab[c]).fillna(0).astype(int)
    for c in NUMS: df[c+"_n"] = (df[c] - stats[c][0]) / stats[c][1]
    df["y"] = (np.log(df.price_egp) - ym) / ys

    loaders = [DataLoader(Cars(df[df.listing_id.isin(p)], root, k == 0, use_image),
                          a.batch, shuffle=k == 0, num_workers=4) for k, p in enumerate(parts)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sizes = [len(vocab[c]) + 1 for c in CATS]
    net = CarPriceNet(sizes, use_image).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = torch.nn.SmoothL1Loss()

    def evaluate(loader):
        net.eval(); rows = []
        with torch.no_grad():
            for img, cat, num, t, lid in loader:
                p = net(img.to(dev), cat.to(dev), num.to(dev)).cpu()
                rows += zip(lid.tolist(), p.tolist(), t.tolist())
        r = pd.DataFrame(rows, columns=["id", "p", "t"]).groupby("id").mean()
        p, t = np.exp(r.p*ys + ym), np.exp(r.t*ys + ym)
        return float(np.mean(abs(p-t))), float(np.mean(abs(p-t)/t)*100)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name = MODELS_DIR / ("best_image.pth" if use_image else "best_tabular.pth")
    best, wait = 1e9, 0
    for ep in range(a.epochs):
        net.train(); total = 0
        for img, cat, num, t, _ in loaders[0]:
            cat = cat.to(dev)
            drop = torch.rand(cat.shape, device=dev) < 0.03   # يتعلم يتعامل مع قيمة غير معروفة
            cat = cat.masked_fill(drop, 0)
            loss = loss_fn(net(img.to(dev), cat, num.to(dev)), t.to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(t)
        mae, mape = evaluate(loaders[1]); sch.step(mape)
        print(f"epoch {ep+1}: loss {total/len(loaders[0].dataset):.4f} | val MAE {mae:,.0f} EGP | MAPE {mape:.1f}%")
        if mape < best:
            best, wait = mape, 0
            torch.save({"state": net.state_dict(), "sizes": sizes, "use_image": use_image,
                        "vocab": vocab, "stats": stats, "ym": ym, "ys": ys, "val_mape": mape,
                        "models": {b: sorted(g.model.unique()) for b, g in one.groupby("brand")}}, name)
        else:
            wait += 1
            if wait >= 7: break

    net.load_state_dict(torch.load(name, map_location=dev)["state"])
    mae, mape = evaluate(loaders[2])
    print(f"TEST: MAE {mae:,.0f} EGP | MAPE {mape:.1f}%  -> {name}")
    import csv as _csv
    with open(RESULTS_DIR / "price_test_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh)
        w.writerow(["arm", "checkpoint", "epochs_run", "test_mae_egp", "test_mape_pct", "val_mape_pct"])
        w.writerow(["image+tabular" if use_image else "tabular_only", name.name, ep + 1,
                    round(mae, 1), round(mape, 2), round(best, 2)])
    print("metrics ->", RESULTS_DIR / "price_test_metrics.csv")

if __name__ == "__main__":
    main()
