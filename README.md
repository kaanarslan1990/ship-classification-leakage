# Data Leakage in Ship Classification: A Comparison of YOLO and EfficientNet-B4

**Oğuz Kaan Arslan, Rıdvan Yayla** · Department of Computer Engineering, Bilecik Şeyh Edebali University, Türkiye

[![Demo](https://img.shields.io/badge/demo-GitHub%20Pages-0b2545)](https://kaanarslan1990.github.io/ship-classification-leakage/)
[![Kaggle](https://img.shields.io/badge/notebooks-Kaggle-20beff)](https://www.kaggle.com/khanlion/code)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Status](https://img.shields.io/badge/paper-under%20review-orange)

Code, notebooks, raw results and an in-browser demo for a controlled comparison of single-stage YOLO detectors and
an EfficientNet-B4 classifier for optical ship-type recognition, and for a leakage audit of the public
[Ships Image Dataset](https://www.kaggle.com/datasets/vinayakshanawad/ships-dataset).

**▶ Try it:** [kaanarslan1990.github.io/ship-classification-leakage](https://kaanarslan1990.github.io/ship-classification-leakage/)
— both models run in the browser with ONNX Runtime Web; images are not uploaded.

![Class examples](figures/class_examples.png)

## Why

Navies, coast guards and vessel traffic services rely on the Automatic Identification System (AIS) to know what is
moving on their waters. AIS can be switched off or spoofed, so maritime domain awareness still depends on
recognising a ship from its image. Published accuracies for this task rest largely on small public datasets that
have rarely been checked for overlap between training and test images.

## What we did

```mermaid
flowchart LR
    A[Ships Image Dataset<br/>8,476 images · 10 classes] --> B[Leakage audit<br/>dHash + file-name groups<br/>2,908 groups]
    B --> C1[Random split<br/>as commonly used]
    B --> C2[Group-aware split<br/>no copies across partitions]
    B --> C3[Vessel-disjoint split<br/>no named ship across partitions]
    B --> C4[Grouped 5-fold CV]
    C1 & C2 & C3 & C4 --> D[Same recipe, several seeds<br/>YOLOv11s · YOLOv5su · YOLOv8s · YOLO26s<br/>EfficientNet-B4]
    D --> E[Image-level accuracy · mAP<br/>per-class errors · inference cost]
    D --> F[Zero-shot transfer<br/>GoDL · Boat Types · SeaShips]
    D --> G[Detector → classifier cascade<br/>on SeaShips surveillance frames]
```

The detector–classifier cascade evaluated in the paper and offered in the demo:

```mermaid
flowchart LR
    I[Camera frame] --> Y[YOLOv11s<br/>boxes + type]
    Y -->|crop each box<br/>+8 % margin| K[EfficientNet-B4<br/>type of each crop]
    Y --> O1[Detector label]
    K --> O2[Cascade label]
    O1 & O2 --> H[Operator<br/>decision support]
```

## Main findings

| | Result |
|---|---|
| Leakage | **35.9 %** of the test images of the random split have an identical copy in the training set (52.1 % within 8 bits of a 256-bit dHash). |
| Random split | Every model exceeds **99.6 %** image-level accuracy — the benchmark looks saturated. |
| Duplicate-free splits | Accuracy drops to **96.1–96.5 %** (group-aware, 3 seeds) and **97.3–98.5 %** (vessel-disjoint); most errors are recreational craft vs tugs. |
| Ranking | The ~2-point gap between the two leak-free splits exceeds every gap between architectures; grouped 5-fold CV: EfficientNet-B4 97.7 ± 0.7 %, YOLOv11s 96.7 ± 0.9 % (paired *t*(4)=2.59, *p*=0.06). |
| Transfer | Without fine-tuning, EfficientNet-B4 reaches only **37–78 %** on three external datasets. |
| Cascade | Adds nothing in distribution (both models fail on the same images). On SeaShips frames with type labels, a single detector is more accurate (**97.3 % vs 96.2 %**) and 2.7× faster. |

![Near-duplicates](figures/near_duplicates.png)

<p align="center">
  <img src="figures/fig_split_comparison.png" width="45%" alt="Accuracy by split">
  <img src="figures/fig_cm_group.png" width="53%" alt="Confusion matrices, group-aware split">
</p>

### Results by split

**Random split** (stratified 80/10/10, seed 42, 856 test images)

| Model | mAP@0.5 | Image-level acc. | Latency b1 / b16 (T4, FP32) | Size |
|---|---|---|---|---|
| YOLOv5su | 0.994 | 99.65 % | 9.2 / 7.7 ms | 36.5 MB |
| YOLOv8s | 0.994 | 99.77 % | 10.1 / 9.8 ms | 44.6 MB |
| YOLOv11s | 0.995 | 99.77 % | 10.4 / 9.0 ms | 37.7 MB |
| EfficientNet-B4 | — | 99.65 % | 14.8 / 10.6 ms | 73.9 MB |

**Group-aware split** (6,831 / 849 / 796; mean ± sd over three seeds)

| Model | mAP@0.5 | Image-level acc. |
|---|---|---|
| YOLOv5su | 0.958 ± 0.016 | 96.2 ± 0.4 % |
| YOLOv8s | 0.954 ± 0.012 | 96.1 ± 0.6 % |
| YOLOv11s | 0.954 ± 0.009 | 96.1 ± 1.0 % |
| YOLO26s | 0.961 ± 0.013 | 96.5 ± 0.7 % |
| EfficientNet-B4 | — | 96.5 ± 0.2 % |

All numbers are in [`results/`](results/) as JSON files copied from the Kaggle runs.

## Repository layout

```
docs/          GitHub Pages site: project page + in-browser demo (ONNX Runtime Web)
  models/      YOLOv11s and EfficientNet-B4 (group-aware split) as ONNX, float16 weights
  examples/    example photos from Wikimedia Commons (see CREDITS.md)
space/         the same demo as a Hugging Face Space (Gradio + ONNX Runtime)
notebooks/     Kaggle notebooks of every experiment (build_*.py generate the matching .ipynb)
src/           stand-alone pipeline: data preparation, training, evaluation, figures, tables
results/       raw results (JSON); phase1 = leakage audit and leak-free splits, phase2 = transfer
figures/       figures of the paper
```

### Notebooks

| Experiment | Notebook here | Kaggle notebook (with logs and outputs) |
|---|---|---|
| YOLOv11s, random split | `train_yolov11s.ipynb` | `ship-yolov11s-training` |
| EfficientNet-B4, random split | `train_efficientnet_b4.ipynb` | `ship-efficientnet-b4-training` |
| Ablation (13 runs) | `ablation_study.ipynb` | `ship-ablation-study` |
| YOLOv5su / YOLOv8s baselines | — | `ship-yolov5-yolov8-baselines` |
| Near-duplicate audit | — | `ship-phase1-leakage-audit` |
| Group-aware split, seed 1 | — | `ship-group-split-training` |
| Group-aware split, seeds 2–3 | `group_split_seeds.ipynb` | `ship-group-split-seeds-1-2` |
| Vessel-disjoint split | `vessel_split.ipynb` | `ship-vessel-disjoint-split` |
| Grouped 5-fold CV + YOLO26s | `grouped_cv.ipynb` | `ship-grouped-cv` |
| Mixed-label groups | `multi_vessel_count.ipynb` | `ship-multi-vessel-count` |
| Manual label audit of the test set (226 images) | `src/label_audit/` | — (local; result in `results/phase1/label_audit_test.json`) |
| Full label audit of all 8,476 images | `src/label_audit_full/` | — (local; `results/phase1/label_clean_manifest.json`, `label_clean_drop_list.json`) |
| Retraining on cleaned labels (3 seeds) | `clean_label_retrain.ipynb` | `ship-clean-label-retrain` |
| Noisy-label baseline, seeds 1–2 | `noisy_label_baseline.ipynb` | `ship-noisy-label-baseline` |
| Zero-shot transfer | — | `ship-cross-dataset-zero-shot` |
| Cascade | `hybrid_cascade.ipynb` | `ship-hybrid-cascade` |
| SeaShips: diagnosis, fine-tuning, baselines | `seaships_*.ipynb` | `ship-seaships-*` |
| ONNX export for the demo | `onnx_export.ipynb` | `ship-onnx-export` |

## Reproduce

```bash
pip install -r requirements.txt
# Kaggle (recommended): open a notebook above, attach the Ships Image Dataset, run all (GPU T4).
# Locally: see src/ — 01_prepare_data.py → 02_train_yolov11s.py / 03_train_efficientnet_b4.py → 04_evaluate.py
python src/05_make_paper_figures.py   # redraws the figures from results/
```

Every split is rebuilt deterministically from the dataset and checked against the published sizes.

## Demo

- **Browser (GitHub Pages):** `docs/` — static page; ONNX Runtime Web runs the models client-side.
  Run locally with `python -m http.server -d docs 8000`.
- **Hugging Face Space:** `space/` — Gradio app on ONNX Runtime; see `space/README.md`.

The demo models were trained on the group-aware split; their ONNX export was checked against PyTorch on the 796
group-aware test images (EfficientNet-B4: identical predictions, 96.5 %; YOLOv11s: 96.9 % in PyTorch; see
[`docs/models/README.md`](docs/models/README.md)). They saw single-ship photographs only; on wide
surveillance frames the detector tends to draw a frame-filling box, and ships of other types are forced into one
of the ten classes.

## Responsible use

The work uses only public images of ships and no personal data. Ship-type recognition has civil (traffic
management, search and rescue, environmental enforcement) and military (maritime surveillance) uses. The models
are decision-support tools that require human confirmation; we do not endorse their use for autonomous
engagement decisions.

## Citation

```bibtex
@article{arslan2026leakage,
  title  = {Data Leakage in Ship Classification: A Comparison of YOLO and EfficientNet-B4},
  author = {Arslan, O{\u{g}}uz Kaan and Yayla, R{\i}dvan},
  year   = {2026},
  note   = {Manuscript under review}
}
```

Dataset: V. Shanawad, *Ships Image Dataset*, Kaggle, 2022 (CC BY 4.0), a re-upload of version 13 of the
["Ships" project on Roboflow Universe](https://universe.roboflow.com/usna-dcxiv/ships-4od7b) (USNA, CC BY 4.0;
images from shipspotting.com). The split lists and label-audit files here are our modifications of that release. Code: MIT licence. Example photos: see
[`docs/examples/CREDITS.md`](docs/examples/CREDITS.md).
