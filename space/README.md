---
title: Ship Classification (leak-free split)
emoji: 🚢
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
license: mit
short_description: YOLOv11s and EfficientNet-B4 trained on a duplicate-free split
---

# Hugging Face Space

Gradio version of the in-browser demo. It runs the same ONNX models as the GitHub Pages demo with
ONNX Runtime on CPU, so the Space needs no PyTorch.

## Create the Space

1. On huggingface.co: **New Space** → SDK *Gradio* → hardware *CPU basic* (free).
2. Upload `app.py`, `requirements.txt` and this `README.md` from this folder.
3. Optional: upload `docs/models/*.onnx` into a `models/` folder and `docs/examples/*.jpg` into an
   `examples/` folder. Without them the app downloads the models once from the GitHub Pages site
   (`MODEL_BASE_URL`), which works only after the repository is public.

Run locally: `pip install -r requirements.txt && python app.py`.
