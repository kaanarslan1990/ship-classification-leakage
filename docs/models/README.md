# Demo models

ONNX exports of the YOLOv11s and EfficientNet-B4 models trained on the group-aware (duplicate-free) split
(first seed, Kaggle notebook `gemi-faz1-grup-split-egitim`). Weights are stored as float16 and cast to float32
at load time; inputs and outputs are float32. Produced and checked against PyTorch on the 796 group-split
test images by `notebooks/onnx_export.ipynb` (Kaggle: `ship-onnx-export`).

| File | Input | Output |
|---|---|---|
| `yolov11s_group_fp16w.onnx` | `images` 1×3×640×640, RGB 0–1, letterboxed (pad 114) | 1×14×8400 (cx, cy, w, h, 10 class scores) |
| `efficientnet_b4_group_fp16w.onnx` | `input` 1×3×380×380, ImageNet-normalised RGB | `logits` 1×10 |

Class order: Aircraft Carrier, Bulkers, Car Carrier, Container Ship, Cruise, DDG, Recreational, Sailboat,
Submarine, Tug.
