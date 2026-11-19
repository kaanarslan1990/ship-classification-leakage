"""
04_evaluate.py
--------------------
Loads the test-set results of both models, compares them and
draws the confusion matrix and comparison plots.

Previous steps:
  02_train_yolov11s.py    → yolo_results.json, best.pt
  03_train_efficientnet_b4.py → best_efficientnet_b4.pth
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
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

import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from utils.metrics import (
    compute_effnet_metrics, print_metrics_table,
    save_results, get_per_class_report
)
from utils.visualization import plot_confusion_matrix, plot_model_comparison

# ── Paths ────────────────────────────────────────────────────────────

WORK_DIR   = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
EFFNET_DIR = WORK_DIR / "effnet_data"
FIG_DIR    = WORK_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 10
IMG_SIZE    = 380

# ── 1. Load YOLO results ────────────────────────────────────────────────

print("=" * 55)
print("  STEP 1: Loading the YOLOv11 results")
print("=" * 55)

yolo_json = WORK_DIR / "yolo_results.json"
with open(yolo_json) as f:
    yolo_summary = json.load(f)
print(json.dumps(yolo_summary, indent=2, ensure_ascii=False))

# ── 2. EfficientNet test evaluation ─────────────────────────────────────

print("\n" + "=" * 55)
print("  STEP 2: EfficientNet-B4 test-set evaluation")
print("=" * 55)

# The model is redefined here because this script runs on its own
class EfficientNetB4Ship(nn.Module):
    def __init__(self, num_classes=10, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4", pretrained=False,
            num_classes=0, global_pool=""
        )
        n_feat = self.backbone.num_features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_feat, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.head(self.pool(self.backbone.forward_features(x)))


effnet_model = EfficientNetB4Ship(num_classes=NUM_CLASSES).to(DEVICE)
effnet_model.load_state_dict(
    torch.load(WORK_DIR / "best_efficientnet_b4.pth", map_location=DEVICE)
)
effnet_model.eval()

# Test DataLoader
test_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
test_ds     = ImageFolder(str(EFFNET_DIR / "test"), transform=test_transform)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False,
                         num_workers=2, pin_memory=True)
print(f"Test set: {len(test_ds)} images")

all_preds, all_labels = [], []
import time
infer_time = 0.0
with torch.no_grad():
    for imgs, labels in tqdm(test_loader, desc="Test inference"):
        imgs = imgs.to(DEVICE)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = effnet_model(imgs)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        infer_time += time.perf_counter() - t0
        _, pred = out.max(1)
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(labels.numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)

effnet_ms_per_image = infer_time / len(test_ds) * 1000
print(f"\nEfficientNet inference time: {effnet_ms_per_image:.2f} ms/images")

effnet_metrics = compute_effnet_metrics(all_labels, all_preds)

print(f"\n{'─'*40}")
for k, v in effnet_metrics.items():
    print(f"  {k:<12}: {v:.4f}")
print(f"{'─'*40}")

print("\nPer-class report:")
print(get_per_class_report(all_labels, all_preds))

# ── 3. Confusion matrix ─────────────────────────────────────────────────────

plot_confusion_matrix(
    all_labels, all_preds,
    out_path=FIG_DIR / "efficientnet_b4_confusion_matrix.png",
    title="EfficientNet-B4 confusion matrix (test)"
)

# ── 4. Comparison table ──────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  STEP 3: Model comparison")
print("=" * 55)

yolo_for_table = {
    "precision": yolo_summary.get("precision", 0),
    "recall":    yolo_summary.get("recall", 0),
    "f1":        yolo_summary.get("f1", 0),
    "mAP@0.5":   yolo_summary.get("mAP@0.5", 0),
    "accuracy":  "--"
}

effnet_for_table = {
    **effnet_metrics,
    "mAP@0.5": "--"
}

print_metrics_table(yolo_for_table, effnet_for_table)

# ── 5. Comparison plot ──────────────────────────────────────────────────

plot_model_comparison(
    yolo_for_table, effnet_for_table,
    out_path=FIG_DIR / "model_karsilastirma.png"
)

# ── 6. Save all results ───────────────────────────────────────────────────

# Per-class P/R for the per-class table of the paper
from sklearn.metrics import precision_score, recall_score
from utils.metrics import CLASS_NAMES
prec_pc = precision_score(all_labels, all_preds, average=None, zero_division=0)
rec_pc  = recall_score(all_labels, all_preds, average=None, zero_division=0)
effnet_per_class = {
    CLASS_NAMES[i]: {"precision": round(float(p), 4), "recall": round(float(r), 4)}
    for i, (p, r) in enumerate(zip(prec_pc, rec_pc))
}

final_results = {
    "YOLOv11s":          yolo_summary,
    "EfficientNet-B4":   {**effnet_metrics,
                          "inference_ms_per_image": round(effnet_ms_per_image, 2),
                          "per_class": effnet_per_class,
                          "model": "EfficientNet-B4"}
}

save_results(final_results, WORK_DIR / "all_results.json")

print("\n" + "=" * 55)
print("  EVALUATION DONE")
print("=" * 55)
print(f"  Figures:      {FIG_DIR}")
print(f"  Results:      {WORK_DIR / 'all_results.json'}")
