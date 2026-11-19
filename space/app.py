"""
Hugging Face Space: YOLOv11s and EfficientNet-B4 trained on the group-aware (duplicate-free)
split of the Ships Image Dataset, served with ONNX Runtime (no PyTorch needed).

The ONNX files are the same as those of the GitHub Pages demo (docs/models/). They are read
from ./models/ or, if missing, downloaded once from MODEL_BASE_URL.
"""

import os
import urllib.request
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import onnxruntime as ort
from PIL import Image

CLASSES = ["Aircraft Carrier", "Bulkers", "Car Carrier", "Container Ship", "Cruise",
           "DDG", "Recreational", "Sailboat", "Submarine", "Tug"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
YOLO_SIZE, EFF_SIZE, IOU_T, MAX_SIDE, CROP_MARGIN = 640, 380, 0.7, 2048, 0.08
HERE = Path(__file__).parent
MODEL_DIR = HERE / "models"
MODEL_BASE_URL = os.environ.get(
    "MODEL_BASE_URL", "https://kaanarslan1990.github.io/ship-classification-leakage/models/")
FILES = {"yolo": "yolov11s_group_fp16w.onnx", "effnet": "efficientnet_b4_group_fp16w.onnx"}


def _session(key):
    path = MODEL_DIR / FILES[key]
    if not path.exists():
        MODEL_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(MODEL_BASE_URL + FILES[key], path)
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


YOLO, EFFNET = _session("yolo"), _session("effnet")


def letterbox(img):
    """Ultralytics-style letterbox (OpenCV linear resize, grey padding)."""
    a = np.asarray(img)
    h, w = a.shape[:2]
    r = min(YOLO_SIZE / w, YOLO_SIZE / h)
    nw, nh = round(w * r), round(h * r)
    if (nw, nh) != (w, h):
        a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_LINEAR)
    px, py = round((YOLO_SIZE - nw) / 2 - 0.1), round((YOLO_SIZE - nh) / 2 - 0.1)
    canvas = np.full((YOLO_SIZE, YOLO_SIZE, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = a
    return (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None], r, px, py


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def run_yolo(img, conf):
    x, r, px, py = letterbox(img)
    p = YOLO.run(None, {YOLO.get_inputs()[0].name: x})[0][0]  # (4 + nc, 8400)
    scores, classes = p[4:].max(0), p[4:].argmax(0)
    keep = np.where(scores >= conf)[0]
    keep = keep[np.argsort(-scores[keep])]
    w, h = img.size
    boxes = []
    for i in keep:
        cx, cy, bw, bh = p[:4, i]
        b = [(cx - bw / 2 - px) / r, (cy - bh / 2 - py) / r, (cx + bw / 2 - px) / r, (cy + bh / 2 - py) / r]
        b = [min(max(b[0], 0), w), min(max(b[1], 0), h), min(max(b[2], 0), w), min(max(b[3], 0), h)]
        if all(k["cls"] != int(classes[i]) or iou(b, k["box"]) <= IOU_T for k in boxes):
            boxes.append({"box": b, "cls": int(classes[i]), "conf": float(scores[i])})
    return boxes


def run_effnet(img):
    a = np.asarray(img.resize((EFF_SIZE, EFF_SIZE), Image.BILINEAR), np.float32) / 255.0
    logits = EFFNET.run(None, {EFFNET.get_inputs()[0].name: ((a - MEAN) / STD).transpose(2, 0, 1)[None]})[0][0]
    e = np.exp(logits - logits.max())
    return e / e.sum()


def crop(img, b):
    dx, dy = (b[2] - b[0]) * CROP_MARGIN, (b[3] - b[1]) * CROP_MARGIN
    return img.crop((max(0, b[0] - dx), max(0, b[1] - dy), min(img.width, b[2] + dx), min(img.height, b[3] + dy)))


MODES = {"YOLOv11s + EfficientNet-B4": "both", "YOLOv11s only": "yolo",
         "EfficientNet-B4 only": "effnet", "Cascade: YOLOv11s box → EfficientNet-B4 crop": "cascade"}


def predict(image, mode_label, conf):
    if image is None:
        raise gr.Error("Upload an image first.")
    img = image.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    mode = MODES[mode_label]
    boxes, probs, notes = [], None, []
    if mode in ("yolo", "both"):
        det = run_yolo(img, conf)
        boxes = [((*map(int, d["box"]),), f"{CLASSES[d['cls']]} {d['conf']:.0%}") for d in det]
        if not det:
            notes.append("No ship above the confidence threshold.")
    if mode in ("effnet", "both"):
        probs = {c: float(p) for c, p in zip(CLASSES, run_effnet(img))}
    if mode == "cascade":
        for k, d in enumerate(run_yolo(img, conf)[:5]):
            p = run_effnet(crop(img, d["box"]))
            top = int(p.argmax())
            boxes.append(((*map(int, d["box"]),), f"{CLASSES[top]} {p[top]:.0%}"))
            notes.append(f"Box {k + 1}: YOLOv11s {CLASSES[d['cls']]} ({d['conf']:.0%}) → "
                         f"EfficientNet-B4 {CLASSES[top]} ({p[top]:.0%})")
            if k == 0:
                probs = {c: float(v) for c, v in zip(CLASSES, p)}
        if not boxes:
            notes.append("The detector found no ship above the threshold.")
    return (img, boxes), probs, "\n".join(notes)


EXAMPLES = sorted(str(p) for p in (HERE / "examples").glob("*.jpg"))

with gr.Blocks(title="Data Leakage in Ship Classification") as demo:
    gr.Markdown(
        "# Ship-type recognition: YOLOv11s and EfficientNet-B4\n"
        "Models trained on the **group-aware (duplicate-free) split** of the Ships Image Dataset. "
        "Outputs are decision support for a human operator, not an identification. "
        "[Paper code and results](https://github.com/kaanarslan1990/ship-classification-leakage)")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="pil", label="Ship photo")
            mode = gr.Radio(list(MODES), value="YOLOv11s + EfficientNet-B4", label="Mode")
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Detector confidence")
            btn = gr.Button("Run", variant="primary")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=inp)
        with gr.Column(scale=2):
            out_img = gr.AnnotatedImage(label="Detections")
            out_probs = gr.Label(num_top_classes=5, label="EfficientNet-B4")
            out_txt = gr.Textbox(label="Details", lines=4)
    btn.click(predict, [inp, mode, conf], [out_img, out_probs, out_txt])

if __name__ == "__main__":
    demo.launch()
