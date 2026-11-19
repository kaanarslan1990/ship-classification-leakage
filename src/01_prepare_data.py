"""
01_prepare_data.py
--------------------
Ships Image Dataset'i yükler, keşif analizi yapar ve
YOLOv11 ile EfficientNet-B4 için ayrı klasör yapıları oluşturur.

Kaggle'da çalıştırmak için:
  Dataset: vinayakshanawad/ships-dataset
  Accelerator: GPU T4 (veya None — bu script GPU gerektirmez)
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

# ── Dizin Ayarları ────────────────────────────────────────────────────────────

# Kaggle varsayılanları; yerelde DATA_ROOT / WORK_DIR ortam değişkenleriyle (bkz. QUICKSTART.md)
DATA_ROOT  = Path(os.environ.get("DATA_ROOT", "/kaggle/input/ships-dataset"))
WORK_DIR   = Path(os.environ.get("WORK_DIR", "/kaggle/working"))

YOLO_DIR   = WORK_DIR / "yolo_data"
EFFNET_DIR = WORK_DIR / "effnet_data"
FIG_DIR    = WORK_DIR / "figürler"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. Veri Toplama ───────────────────────────────────────────────────────────

print("=" * 55)
print("  ADIM 1: Görüntü / Etiket Çiftleri Toplanıyor")
print("=" * 55)

image_paths, label_paths = collect_image_label_pairs(DATA_ROOT)
print(f"Toplam çift: {len(image_paths)}")

# ── 2. Sınıf Dağılımı Analizi ────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  ADIM 2: Sınıf Dağılımı Analizi")
print("=" * 55)

class_counts = get_class_counts(label_paths)
for i, name in enumerate(CLASS_NAMES):
    print(f"  {i:2d}. {name:<22}: {class_counts[i]:5d} örnek")

plot_class_distribution(
    class_counts,
    out_path=FIG_DIR / "sinif_dagilimi.png"
)

# ── 3. Stratifiye Bölme ───────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  ADIM 3: Stratifiye Train / Val / Test Bölmesi")
print("=" * 55)

splits = stratified_split(
    image_paths, label_paths,
    train_ratio=0.80, val_ratio=0.10, seed=42
)

# ── 4. YOLO Klasör Yapısı ─────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  ADIM 4: YOLOv11 Klasör Yapısı Oluşturuluyor")
print("=" * 55)

yaml_path = build_yolo_splits(splits, YOLO_DIR)
print(f"YOLO YAML: {yaml_path}")

# ── 5. EfficientNet Klasör Yapısı ─────────────────────────────────────────────

print("\n" + "=" * 55)
print("  ADIM 5: EfficientNet-B4 Klasör Yapısı Oluşturuluyor")
print("=" * 55)

build_effnet_splits(splits, EFFNET_DIR)

# ── Özet ──────────────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("  VERİ HAZIRLAMA TAMAMLANDI")
print("=" * 55)
print(f"  YOLO veri:      {YOLO_DIR}")
print(f"  EfficientNet:   {EFFNET_DIR}")
print(f"  Figürler:       {FIG_DIR}")
print("\nSonraki adım → 02_train_yolov11s.py")
