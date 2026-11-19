"""Regenerate the paper figures from the result files in results/.

All numbers come from the JSON files copied from the Kaggle runs; nothing is
re-computed from images. Output: paper/latex/figures/*.pdf

    python src/05_make_paper_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "latex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dc"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SHORT = ["AC", "BLK", "CC", "CS", "CRU", "DDG", "REC", "SB", "SUB", "TUG"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def load(p):
    return json.load(open(RES / p))


def yolo_to_true_pred(counts):
    """Ultralytics matrix (rows = predicted, cols = true, +background) -> rows = true over 10 classes
    plus a final 'missed' column (true object predicted as background)."""
    m = np.array(counts)
    t = m[:10, :10].T                      # rows = true, cols = predicted
    missed = m[10, :10][:, None]           # predicted background for a true object
    return np.hstack([t, missed])


def draw_cm(ax, counts, title, extra_col=None):
    counts = np.asarray(counts, float)
    norm = counts / counts.sum(1, keepdims=True)
    ax.imshow(norm, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            if counts[i, j] > 0:
                ax.text(j, i, f"{int(counts[i, j])}", ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.55 else INK)
    cols = SHORT + ([extra_col] if extra_col else [])
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90)
    ax.set_yticks(range(10))
    ax.set_yticklabels([f"{s} ({int(counts[i].sum())})" for i, s in enumerate(SHORT)])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (n)")
    ax.set_title(title, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def fig_confusion(eff_cm, yolo_counts, tag, eff_title, yolo_title):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1))
    draw_cm(axes[0], eff_cm, eff_title)
    draw_cm(axes[1], yolo_to_true_pred(yolo_counts), yolo_title, extra_col="miss")
    plt.tight_layout(w_pad=2.0)
    fig.savefig(OUT / f"fig_cm_{tag}.pdf")
    plt.close(fig)


def fig_effnet_curves(hist_a, hist_b):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.3))
    ep = np.arange(1, len(hist_a["train_loss"]) + 1)
    for ax, key, ttl in [(axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")]:
        ax.plot(ep, hist_a[f"train_{key}"], color=BLUE, lw=1.4, label="train (original split)")
        ax.plot(ep, hist_a[f"val_{key}"], color=BLUE, lw=1.4, ls="--", label="val (original split)")
        ax.plot(ep, hist_b[f"train_{key}"], color=ORANGE, lw=1.4, label="train (group split)")
        ax.plot(ep, hist_b[f"val_{key}"], color=ORANGE, lw=1.4, ls="--", label="val (group split)")
        ax.set_title(ttl, color=INK)
        ax.set_xlabel("Epoch")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[1].set_ylim(0.95, 1.001)
    axes[0].legend(frameon=False, ncol=1)
    plt.tight_layout(w_pad=2.0)
    fig.savefig(OUT / "fig_effnet_curves.pdf")
    plt.close(fig)


def fig_near_dup(audit):
    thr = [0, 2, 4, 6, 8, 10, 12]
    n = audit["test_n"]
    vals = [audit[f"test_vs_train_hamming<={t}"] for t in thr]
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    bars = ax.bar([str(t) for t in thr], [100 * v / n for v in vals], color=BLUE, width=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{v}", ha="center", fontsize=6.5, color=INK)
    ax.set_xlabel("Threshold $d$ (dHash Hamming distance, 256 bits)")
    ax.set_ylabel("Test images with a\ntraining image within $d$ (%)")
    ax.set_ylim(0, 65)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig_near_duplicate_cumulative.pdf")
    plt.close(fig)


def fig_split_drop(comm, gy, ge, base, main):
    models = ["YOLOv5su", "YOLOv8s", "YOLOv11s", "EfficientNet-B4"]
    orig = [comm["results"][m]["image_level_acc"] for m in models]
    seeds = load("phase1/group_split_seed_results.json")["_summary_3_seeds"]
    keys = ["YOLOv5su image_level_acc", "YOLOv8s image_level_acc", "YOLOv11s image_level_acc", "EfficientNet-B4 accuracy"]
    grp = [seeds[k]["mean"] for k in keys]
    grp_sd = [seeds[k]["std"] for k in keys]
    # dumbbell (dot) plot: the axis does not start at zero, so bars would exaggerate the gap
    y = np.arange(len(models))[::-1]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for yi, a, b, sd in zip(y, orig, grp, grp_sd):
        ax.plot([100 * b, 100 * a], [yi, yi], color=GRID, lw=2.5, zorder=1)
        ax.text(100 * a + 0.12, yi, f"{100 * a:.1f}", va="center", ha="left", fontsize=6.5, color=INK)
        ax.text(100 * b - 0.12 - 100 * sd, yi, f"{100 * b:.1f}", va="center", ha="right", fontsize=6.5, color=INK)
    ax.scatter([100 * v for v in orig], y, s=36, color=BLUE, zorder=2, label="original random split (856)")
    ax.errorbar([100 * v for v in grp], y, xerr=[100 * v for v in grp_sd], fmt="none", ecolor=ORANGE, elinewidth=1.2, capsize=2.5, zorder=2)
    ax.scatter([100 * v for v in grp], y, s=36, color=ORANGE, zorder=3, label="group-aware split (796), mean of 3 seeds $\\pm$1 sd")
    ves = load("phase1/vessel_split_results.json")["_summary_image_level_acc"]
    vmean = [ves[m]["mean"] for m in ["YOLOv5su", "YOLOv8s", "YOLOv11s", "EfficientNet-B4"]]
    ax.scatter([100 * v for v in vmean], y - 0.22, s=30, marker="D", color=AQUA, zorder=3, label="vessel-disjoint split (735), mean of 1-2 seeds")
    for yi, v in zip(y, vmean):
        ax.text(100 * v, yi - 0.48, f"{100 * v:.1f}", va="center", ha="center", fontsize=6, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.set_xlim(93.6, 100.8)
    ax.set_ylim(-0.75, 3.35)
    ax.set_xlabel("Image-level accuracy on the test set (%)")
    ax.legend(frameon=False, loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.42))
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "fig_split_comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    orig = load("original_split_details.json")
    ge = load("phase1/group_split_effnet_results.json")
    gy = load("phase1/group_split_yolo_results.json")
    fig_confusion(orig["efficientnet_b4"]["confusion_matrix"], orig["yolov11s_test_confusion_counts"], "original",
                  "EfficientNet-B4, original split (856)", "YOLOv11s, original split (856)")
    fig_confusion(ge["confusion_matrix"], gy["YOLOv11s_test_confusion_counts"], "group",
                  "EfficientNet-B4, group split (796)", "YOLOv11s, group split (796)")
    fig_effnet_curves(orig["efficientnet_b4"]["history"], ge["history"])
    fig_near_dup(load("phase1/near_duplicate_audit.json"))
    fig_split_drop(load("phase1/commensurable_metrics.json"), gy, ge,
                   load("baseline_yolov5su_yolov8s_results.json"), load("main_results.json"))
    print(sorted(p.name for p in OUT.glob("*.pdf")))
