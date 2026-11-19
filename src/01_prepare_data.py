"""
01_prepare_data.py
--------------------
Loads the Ships Image Dataset, runs an exploratory analysis and
builds separate folder layouts for YOLOv11 and EfficientNet-B4.

To run on Kaggle:
  Dataset: vinayakshanawad/ships-dataset
  Accelerator: GPU T4 (or None: this script needs no GPU)
"""

import os
import sys
from pathlib import Path

# Yerel utils paketini yola ekle
sys.path.insert(0, str(Path(__file__).parent))

from utils.dataset import (
    collect_image_label_pairs,
    get_class_counts,
    stratified_split,
    build_yolo_splits,
    build_effnet_splits,
    CLASS_NAMES,
)
from utils.visualization import plot_class_distribution

# ── Paths ────────────────────────────────────────────────────────────

# Kaggle defaults; locally set DATA_ROOT / WORK_DIR as environment variables
DATA_ROOT  = Path(os.environ.get("DATA_ROOT", "/kaggle/input/ships-dataset"))
WORK_DIR   = Path(os.environ.get("WORK_DIR", "/kaggle/working"))

YOLO_DIR   = WORK_DIR / "yolo_data"
EFFNET_DIR = WORK_DIR / "effnet_data"
FIG_DIR    = WORK_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Veri Toplama ───────────────────────────────────────────────────────────

print("=" * 55)
print("  STEP 1: Collecting image / label pairs")
print("=" * 55)

image_paths, label_paths = collect_image_label_pairs(DATA_ROOT)
print(f"Total pairs: {len(image_paths)}")

# ── 2. Class distribution ────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  STEP 2: Class distribution")
print("=" * 55)

class_counts = get_class_counts(label_paths)
for i, name in enumerate(CLASS_NAMES):
    print(f"  {i:2d}. {name:<22}: {class_counts[i]:5d} images")

plot_class_distribution(
    class_counts,
    out_path=FIG_DIR / "sinif_dagilimi.png"
)

# ── 3. Stratified split ───────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  STEP 3: Stratified train / val / test split")
print("=" * 55)

splits = stratified_split(
    image_paths, label_paths,
    train_ratio=0.80, val_ratio=0.10, seed=42
)

# ── 4. YOLO folder layout ─────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  STEP 4: Building the YOLOv11 folder layout")
print("=" * 55)

yaml_path = build_yolo_splits(splits, YOLO_DIR)
print(f"YOLO YAML: {yaml_path}")

# ── 5. EfficientNet folder layout ─────────────────────────────────────────────

print("\n" + "=" * 55)
print("  STEP 5: Building the EfficientNet-B4 folder layout")
print("=" * 55)

build_effnet_splits(splits, EFFNET_DIR)

# ── Summary ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  DATA PREPARATION DONE")
print("=" * 55)
print(f"  YOLO veri:      {YOLO_DIR}")
print(f"  EfficientNet:   {EFFNET_DIR}")
print(f"  Figures:        {FIG_DIR}")
print("\nNext step → 02_train_yolov11s.py")
