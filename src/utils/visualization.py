"""
visualization.py
----------------
Grafik ve görselleştirme yardımcı fonksiyonları.
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix

CLASS_NAMES = [
    "Aircraft Carrier", "Bulkers", "Car Carrier",
    "Container Ship",   "Cruise", "DDG",
    "Recreational",     "Sailboat", "Submarine", "Tug"
]
SHORT_NAMES = ["AC", "BLK", "CC", "CS", "CRU", "DDG", "REC", "SB", "SUB", "TUG"]


def plot_class_distribution(
    class_counts: Dict[int, int],
    out_path: Optional[Path] = None,
    title: str = "Ships Dataset – Sınıf Dağılımı"
) -> None:
    """Sınıf dağılımı çubuk grafiği oluşturur."""
    df = pd.DataFrame({
        "Sınıf": CLASS_NAMES,
        "Örnek Sayısı": [class_counts.get(i, 0) for i in range(len(CLASS_NAMES))]
    })
    plt.figure(figsize=(12, 5))
    ax = sns.barplot(data=df, x="Sınıf", y="Örnek Sayısı", palette="viridis")
    ax.bar_label(ax.containers[0], fmt="%d", padding=3)
    plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        print(f"Sınıf dağılımı kaydedildi: {out_path}")
    plt.show()


def plot_learning_curves(
    history: Dict[str, List[float]],
    out_path: Optional[Path] = None,
    title: str = "EfficientNet-B4 Öğrenme Eğrileri"
) -> None:
    """Eğitim ve doğrulama kaybı / doğruluğu eğrilerini çizer."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history["train_loss"], label="Eğitim", linewidth=2)
    axes[0].plot(epochs, history["val_loss"],   label="Doğrulama", linewidth=2)
    axes[0].set_title("Kayıp (Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Eğitim",   linewidth=2)
    axes[1].plot(epochs, history["val_acc"],   label="Doğrulama", linewidth=2)
    axes[1].set_title("Doğruluk (Accuracy)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        print(f"Öğrenme eğrileri kaydedildi: {out_path}")
    plt.show()


def plot_confusion_matrix(
    all_labels: np.ndarray,
    all_preds:  np.ndarray,
    out_path:   Optional[Path] = None,
    title:      str = "EfficientNet-B4 Karışıklık Matrisi"
) -> None:
    """Normalleştirilmiş ve sayı değerli karışıklık matrisini çizer."""
    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Sayı değerli
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=SHORT_NAMES, yticklabels=SHORT_NAMES, ax=axes[0])
    axes[0].set_title(f"{title}\n(Sayı)")
    axes[0].set_ylabel("Gerçek Sınıf")
    axes[0].set_xlabel("Tahmin Edilen Sınıf")

    # Normalleştirilmiş
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens",
                xticklabels=SHORT_NAMES, yticklabels=SHORT_NAMES, ax=axes[1])
    axes[1].set_title(f"{title}\n(Normalleştirilmiş)")
    axes[1].set_ylabel("Gerçek Sınıf")
    axes[1].set_xlabel("Tahmin Edilen Sınıf")

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        print(f"Karışıklık matrisi kaydedildi: {out_path}")
    plt.show()


def plot_model_comparison(
    yolo_metrics:   Dict,
    effnet_metrics: Dict,
    out_path:       Optional[Path] = None
) -> None:
    """İki modelin metriklerini yan yana çubuk grafik olarak gösterir."""
    metrics = ["precision", "recall", "f1"]
    labels  = ["Hassasiyet", "Geri Çağırma", "F1 Skoru"]

    y_vals = [yolo_metrics.get(m, 0)   for m in metrics]
    e_vals = [effnet_metrics.get(m, 0) for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, y_vals, width, label="YOLOv11s",       color="#2196F3", alpha=0.9)
    bars2 = ax.bar(x + width/2, e_vals, width, label="EfficientNet-B4", color="#4CAF50", alpha=0.9)

    ax.set_xlabel("Metrik", fontsize=12)
    ax.set_ylabel("Değer",  fontsize=12)
    ax.set_title("YOLOv11s vs EfficientNet-B4 – Performans Karşılaştırması", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=11)
    ax.bar_label(bars1, fmt="%.3f", padding=3)
    ax.bar_label(bars2, fmt="%.3f", padding=3)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150)
        print(f"Karşılaştırma grafiği kaydedildi: {out_path}")
    plt.show()
