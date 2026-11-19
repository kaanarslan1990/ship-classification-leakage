"""
02_train_yolov11s.py
--------------------
Trains YOLOv11s on the Ships Image Dataset and evaluates it on the test set.

Gereksinimler:
  pip install ultralytics

Previous step: 01_prepare_data.py (builds the YOLO folder layout)
"""

import json
import os
import sys
from pathlib import Path

import torch

# Ultralytics
try:
    from ultralytics import YOLO
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])
    from ultralytics import YOLO

# ── Paths ────────────────────────────────────────────────────────────

WORK_DIR  = Path(os.environ.get("WORK_DIR", "/kaggle/working"))
YOLO_DIR  = WORK_DIR / "yolo_data"
YAML_PATH = YOLO_DIR / "ships.yaml"
OUT_DIR   = WORK_DIR / "yolo_runs"
FIG_DIR   = WORK_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else "cpu"
print(f"Cihaz: {DEVICE}")

# ── 1. Load model ──────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  YOLOv11s – loading COCO-pretrained weights")
print("=" * 55)

model = YOLO("yolo11s.pt")   # otomatik indirir

# ── 2. Training ─────────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  YOLOv11s – training")
print("=" * 55)

results = model.train(
    data     = str(YAML_PATH),
    epochs   = 100,
    imgsz    = 640,
    batch    = 16,
    device   = DEVICE,
    project  = str(OUT_DIR),
    name     = "yolo11s_ships",
    exist_ok = True,
    # Augmentation
    fliplr   = 0.5,    # horizontal flip
    flipud   = 0.1,    # vertical flip
    mosaic   = 1.0,    # mozaik
    hsv_h    = 0.015,  # renk tonu
    hsv_s    = 0.7,
    hsv_v    = 0.4,
    # Note: Ultralytics applies Gaussian blur automatically (p=0.01) when
    # albumentations is installed; 'blur' is not a valid train() argument.
    # Optimizasyon
    optimizer     = "SGD",
    lr0           = 0.01,
    lrf           = 0.01,
    weight_decay  = 0.0005,
    warmup_epochs = 3,
    patience      = 15,        # erken durdurma
    save_period   = 10,
    verbose       = True
)

BEST_PT = OUT_DIR / "yolo11s_ships" / "weights" / "best.pt"
print(f"\nEn iyi model: {BEST_PT}")

# ── 3. Test evaluation ───────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  YOLOv11s – test-set evaluation")
print("=" * 55)

best_model  = YOLO(str(BEST_PT))
val_metrics = best_model.val(
    data    = str(YAML_PATH),
    split   = "test",
    imgsz   = 640,
    batch   = 16,
    device  = DEVICE,
    verbose = True
)

map50    = float(val_metrics.box.map50)
map5095  = float(val_metrics.box.map)
prec     = float(val_metrics.box.mp)
rec      = float(val_metrics.box.mr)
f1       = 2 * prec * rec / (prec + rec + 1e-8)

# Inference time (ms/image) for the computational-cost table of the paper
inference_ms = float(val_metrics.speed.get("inference", 0.0))

# Per-class P/R for the per-class table of the paper
per_class = {}
for i, ci in enumerate(val_metrics.box.ap_class_index):
    cls_name = val_metrics.names[int(ci)]
    per_class[cls_name] = {
        "precision": round(float(val_metrics.box.p[i]), 4),
        "recall":    round(float(val_metrics.box.r[i]), 4),
    }
print("\nPer-class results:")
for name, m in per_class.items():
    print(f"  {name:<18} P={m['precision']:.4f}  R={m['recall']:.4f}")

print(f"\n{'─'*40}")
print(f"  mAP@0.5      : {map50:.4f}")
print(f"  mAP@0.5:0.95 : {map5095:.4f}")
print(f"  Precision    : {prec:.4f}")
print(f"  Recall       : {rec:.4f}")
print(f"  F1 Skoru     : {f1:.4f}")
print(f"{'─'*40}")

# ── 4. Save results ─────────────────────────────────────────────────────────

yolo_summary = {
    "model": "YOLOv11s",
    "mAP@0.5":     round(map50, 4),
    "mAP@0.5:0.95": round(map5095, 4),
    "precision":   round(prec, 4),
    "recall":      round(rec, 4),
    "f1":          round(f1, 4),
    "inference_ms_per_image": round(inference_ms, 2),
    "per_class":   per_class,
    "best_weights": str(BEST_PT)
}

json_path = WORK_DIR / "yolo_results.json"
with open(json_path, "w") as f:
    json.dump(yolo_summary, f, indent=2)
print(f"\nYOLO results saved: {json_path}")
print("\nNext step → 03_train_efficientnet_b4.py")
