"""
03_train_efficientnet_b4.py
--------------------------
EfficientNet-B4 modelini Ships Dataset üzerinde transfer öğrenme ile eğitir.

Gereksinimler:
  pip install timm torch torchvision

Önceki adım: 01_prepare_data.py (EfficientNet klasör yapısını oluşturur)
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import torchvision.transforms as T
from tqdm.auto import tqdm

try:
    import timm
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm"])
    import timm

sys.path.insert(0, str(Path(__file__).parent))
from utils.metrics import compute_effnet_metrics, get_per_class_report
from utils.visualization import plot_learning_curves

# ── Dizin Ayarları ────────────────────────────────────────────────────────────

WORK_DIR   = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
EFFNET_DIR = WORK_DIR / "effnet_data"
FIG_DIR    = WORK_DIR / "figürler"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 10
IMG_SIZE    = 380   # EfficientNet-B4 optimal girdi boyutu
EPOCHS      = 50
BATCH_SIZE  = 32
LR          = 1e-4
WD          = 1e-4
DROPOUT     = 0.3

print(f"Cihaz: {DEVICE}")

# ── 1. Transform ve DataLoader ────────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transform = T.Compose([
    T.Resize((IMG_SIZE + 20, IMG_SIZE + 20)),
    T.RandomCrop(IMG_SIZE),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=15),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

train_ds = ImageFolder(str(EFFNET_DIR / "train"), transform=train_transform)
val_ds   = ImageFolder(str(EFFNET_DIR / "val"),   transform=val_transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)

print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

# ── 2. Model Tanımı ───────────────────────────────────────────────────────────

class EfficientNetB4Ship(nn.Module):
    """
    EfficientNet-B4 transfer öğrenme modeli.

    - Omurga: ImageNet ön eğitimli EfficientNet-B4
    - İnce ayar: Son 4 blok açık, geri kalan dondurulmuş
    - Baş: FC(1792→512) → BN → ReLU → Dropout → FC(512→10)
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=True,
            num_classes=0,   # sınıflandırıcı başı kaldır
            global_pool=""   # havuzlama manuel
        )

        # Son %25 parametreyi aç, geri kalanı dondur
        all_params = list(self.backbone.named_parameters())
        freeze_until = int(len(all_params) * 0.75)
        for i, (_, param) in enumerate(all_params):
            param.requires_grad = (i >= freeze_until)

        n_feat = self.backbone.num_features  # 1792 (B4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_feat, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats  = self.backbone.forward_features(x)
        pooled = self.pool(feats)
        return self.head(pooled)


model = EfficientNetB4Ship(num_classes=NUM_CLASSES, dropout=DROPOUT).to(DEVICE)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Eğitilebilir: {trainable:,} / Toplam: {total:,} parametre")

# ── 3. Kayıp Fonksiyonu ve Optimizasyon ───────────────────────────────────────

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR, weight_decay=WD
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

# ── 4. Eğitim Döngüsü ────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  EfficientNet-B4 – Eğitim Başlıyor")
print("=" * 55)

best_val_acc = 0.0
BEST_PTH     = WORK_DIR / "best_efficientnet_b4.pth"
history      = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

for epoch in range(1, EPOCHS + 1):

    # ─── Eğitim ───
    model.train()
    run_loss, correct, n_total = 0.0, 0, 0
    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]",
                              leave=False):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        run_loss += loss.item() * imgs.size(0)
        _, pred   = out.max(1)
        correct  += pred.eq(labels).sum().item()
        n_total  += imgs.size(0)

    train_loss = run_loss / n_total
    train_acc  = correct  / n_total

    # ─── Doğrulama ───
    model.eval()
    v_loss, v_correct, v_total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            out  = model(imgs)
            loss = criterion(out, labels)
            v_loss   += loss.item() * imgs.size(0)
            _, pred   = out.max(1)
            v_correct += pred.eq(labels).sum().item()
            v_total   += imgs.size(0)

    val_loss = v_loss / v_total
    val_acc  = v_correct / v_total
    scheduler.step()

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    flag = ""
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), BEST_PTH)
        flag = " ← en iyi model kaydedildi"

    print(f"  Epoch {epoch:3d} | "
          f"Train: loss={train_loss:.4f} acc={train_acc:.4f} | "
          f"Val: loss={val_loss:.4f} acc={val_acc:.4f}{flag}")

print(f"\nEğitim tamamlandı. En iyi Val Acc: {best_val_acc:.4f}")

# ── 5. Öğrenme Eğrileri ───────────────────────────────────────────────────────

plot_learning_curves(history, out_path=FIG_DIR / "efficientnet_b4_learning_curves.png")

# ── 6. Sonuç Kaydetme ─────────────────────────────────────────────────────────

effnet_train_summary = {
    "best_val_acc": round(best_val_acc, 4),
    "best_model_path": str(BEST_PTH),
    "history_epochs": len(history["train_loss"])
}

json_path = WORK_DIR / "effnet_train_summary.json"
with open(json_path, "w") as f:
    json.dump(effnet_train_summary, f, indent=2)
print(f"Eğitim özeti kaydedildi: {json_path}")
print("\nSonraki adım → 04_evaluate.py")
