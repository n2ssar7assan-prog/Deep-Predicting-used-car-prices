import torch, torch.nn as nn
from torchvision import transforms as T

CATS = ["brand", "model", "transmission", "fuel", "colour"]
NUMS = ["year", "mileage_km"]
SIZE = 160

def clean(s):
    return str(s).replace("\u200e", "").replace("\u200f", "").strip()

def transform(train=False):
    aug = [T.RandomResizedCrop(SIZE, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
           T.ColorJitter(0.2, 0.2)] if train else [T.Resize((SIZE, SIZE))]
    return T.Compose(aug + [T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

class CarPriceNet(nn.Module):
    """CNN للصورة + embeddings للبيانات، كله from scratch"""
    def __init__(self, sizes, use_image=True):
        super().__init__()
        self.use_image = use_image
        self.emb = nn.ModuleList(nn.Embedding(n, min(32, n // 2 + 1)) for n in sizes)
        tab = sum(e.embedding_dim for e in self.emb) + len(NUMS)
        self.tab = nn.Sequential(nn.Linear(tab, 256), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(256, 128), nn.ReLU())
        if use_image:
            self.cnn = nn.Sequential(block(3, 32), block(32, 64), block(64, 128),
                                     block(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                     nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.4))
        self.head = nn.Sequential(nn.Linear(128 + (64 if use_image else 0), 64),
                                  nn.ReLU(), nn.Linear(64, 1))

    def forward(self, img, cat, num):
        x = torch.cat([e(cat[:, i]) for i, e in enumerate(self.emb)] + [num], 1)
        x = self.tab(x)
        if self.use_image:
            x = torch.cat([x, self.cnn(img)], 1)
        return self.head(x).squeeze(1)
