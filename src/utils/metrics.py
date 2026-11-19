"""
metrics.py
----------
Değerlendirme metriklerini hesaplayan yardımcı fonksiyonlar.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

CLASS_NAMES = [
    "Aircraft Carrier", "Bulkers", "Car Carrier",
    "Container Ship",   "Cruise", "DDG",
    "Recreational",     "Sailboat", "Submarine", "Tug"
]


def compute_effnet_metrics(
    all_labels: np.ndarray,
    all_preds:  np.ndarray,
    average:    str = "macro"
) -> Dict[str, float]:
    """
    EfficientNet çıktıları için temel metrikleri hesaplar.
    Döner: {accuracy, precision, recall, f1}
    """
    return {
        "accuracy":  round(float(accuracy_score(all_labels, all_preds)), 4),
        "precision": round(float(precision_score(all_labels, all_preds,
                                                  average=average, zero_division=0)), 4),
        "recall":    round(float(recall_score(all_labels, all_preds,
                                               average=average, zero_division=0)), 4),
        "f1":        round(float(f1_score(all_labels, all_preds,
                                           average=average, zero_division=0)), 4),
    }


def print_metrics_table(
    yolo_results:   Optional[Dict] = None,
    effnet_results: Optional[Dict] = None
) -> None:
    """İki modelin metriklerini yan yana biçimlendirilmiş yazdırır."""
    header = f"{'Metrik':<20} {'YOLOv11s':>12} {'EfficientNet-B4':>16}"
    print("\n" + "=" * 50)
    print(header)
    print("-" * 50)

    metrics = ["precision", "recall", "f1", "accuracy", "mAP@0.5"]
    for m in metrics:
        y_val = yolo_results.get(m, "--")   if yolo_results   else "--"
        e_val = effnet_results.get(m, "--") if effnet_results else "--"
        y_str = f"{y_val:.4f}" if isinstance(y_val, float) else str(y_val)
        e_str = f"{e_val:.4f}" if isinstance(e_val, float) else str(e_val)
        print(f"  {m:<18} {y_str:>12} {e_str:>16}")

    print("=" * 50)


def save_results(
    results: Dict,
    out_path: Path
) -> None:
    """Sonuçları JSON dosyasına kaydeder."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Sonuçlar kaydedildi: {out_path}")


def get_per_class_report(
    all_labels: np.ndarray,
    all_preds:  np.ndarray
) -> str:
    """Sınıf bazlı sınıflandırma raporu döner."""
    return classification_report(
        all_labels, all_preds,
        target_names=CLASS_NAMES,
        zero_division=0
    )
