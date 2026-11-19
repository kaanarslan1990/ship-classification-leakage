"""Build notebooks/vessel_split.ipynb (Kaggle: gemi-vessel-disjoint-split).

Vessel-disjoint split: the duplicate groups of gemi-faz1-grup-split-egitim are
additionally merged by vessel name (file stem without its trailing photo number,
e.g. "uss-carney-ddg64-3" -> "uss-carney-ddg64"), so that no ship appears in more
than one partition. All four models are re-trained with the unchanged recipes. Results are written after every run, so a session that hits
the Kaggle time limit keeps what finished. Run order: YOLOv11s and
EfficientNet-B4 first, then YOLOv8s and YOLOv5su while the time budget allows.

    python notebooks/build_vessel_split.py
"""
import json
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("# Vessel-disjoint split: no ship identity shared between train, val and test\n"
   "Groups = union(file stem, identical dHash, vessel name). YOLOv11s, EfficientNet-B4, YOLOv8s, YOLOv5su (seed 0 / 42), then second seeds while time allows. Identical recipes.")

code("%pip install -q ultralytics timm")

code(r'''import time
T_START = time.time()
BUDGET_H = 11.0   # Kaggle GPU sessions stop at 12 h
import random, shutil, json, re, collections, os, glob
from pathlib import Path
import numpy as np
from PIL import Image
import glob as _g
DATA_ROOT = Path(sorted(_g.glob("/kaggle/input/**/ships-dataset", recursive=True))[0]); print("DATA_ROOT:", DATA_ROOT)
WORK_DIR = Path("/kaggle/working")
CLASS_NAMES = ["Aircraft Carrier","Bulkers","Car Carrier","Container Ship","Cruise","DDG","Recreational","Sailboat","Submarine","Tug"]; NUM_CLASSES = 10

# ---- group-aware split: identical to gemi-faz1-grup-split-egitim ----
def _find_label(img_p):
    lbl = img_p.with_suffix(".txt")
    if lbl.exists(): return lbl
    parts = list(img_p.parts)
    if "images" in parts:
        idx = len(parts)-1-parts[::-1].index("images"); cand = Path(*parts[:idx], "labels", *parts[idx+1:]).with_suffix(".txt")
        if cand.exists(): return cand
    return None
pairs = []
for ext in (".jpg",".jpeg",".png"):
    for p in sorted(DATA_ROOT.rglob(f"*{ext}")):
        l = _find_label(p)
        if l is not None: pairs.append((p, l))
print("pairs:", len(pairs))
def cls_of(l):
    lines = [x for x in open(l) if x.strip()]; return int(lines[0].split()[0]) if lines else -1
def dhash(path, size=16):
    im = Image.open(path).convert('L').resize((size+1, size), Image.LANCZOS); a = np.asarray(im, dtype=np.int16)
    return np.packbits((a[:,1:] > a[:,:-1]).ravel()).tobytes()
def vessel_key(name):
    s = stem_key(name); s = re.sub(r'[-_ ]?\(?\d{1,2}\)?$', '', s); return s.rstrip('-_ ')
def stem_key(name):
    s = name.rsplit('.', 1)[0]; s = re.sub(r'\.rf\.[0-9a-f]{32}$', '', s); s = re.sub(r'_(jpg|jpeg|png)$', '', s, flags=re.I); return s.lower()
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)
hashes = {}
for i, (p, l) in enumerate(pairs):
    h = dhash(p); hashes[i] = h; union(('i', i), ('s', stem_key(p.name))); union(('i', i), ('h', h)); union(('i', i), ('v', vessel_key(p.name)))
groups = collections.defaultdict(list)
for i in range(len(pairs)): groups[find(('i', i))].append(i)
glist = list(groups.values())
def gclass(g):
    c = collections.Counter(cls_of(pairs[i][1]) for i in g); return c.most_common(1)[0][0]
random.seed(42)
buckets = collections.defaultdict(list)
for g in glist: buckets[gclass(g)].append(g)
splits = {"train": [], "val": [], "test": []}
for c, gs in buckets.items():
    random.shuffle(gs); n = sum(len(g) for g in gs); tr_target, va_target = 0.80*n, 0.10*n
    acc = 0
    for g in gs:
        tgt = "train" if acc < tr_target else ("val" if acc < tr_target+va_target else "test")
        splits[tgt].extend(pairs[i] for i in g); acc += len(g)
for k in splits: random.shuffle(splits[k])
sizes = {k: len(v) for k, v in splits.items()}; print("groups:", len(glist), sizes)
where = {}
for k, v in splits.items():
    for p, _ in v: where[p.name] = k
vk = collections.defaultdict(set)
for i, (p, _) in enumerate(pairs): vk[vessel_key(p.name)].add(where[p.name])
cross = sum(1 for v in vk.values() if len(v) > 1); print("vessel names spanning partitions:", cross); assert cross == 0
name2idx = {pairs[i][0].name: i for i in range(len(pairs))}
train_h = set(hashes[name2idx[p.name]] for p, _ in splits["train"])
print("test images with exact-hash twin in train:", sum(1 for p, _ in splits["test"] if hashes[name2idx[p.name]] in train_h))
per_class = {k: dict(collections.Counter(CLASS_NAMES[cls_of(l)] for _, l in v)) for k, v in splits.items()}; print(per_class)
json.dump({"protocol": "vessel-disjoint stratified 80/10/10, seed 42; group = union(file stem, identical dHash, vessel name)", "n_groups": len(glist),
           "n_vessel_names": len(vk), "sizes": sizes, "per_class": per_class, "lists": {k: sorted(p.name for p, _ in v) for k, v in splits.items()}},
          open(WORK_DIR / "split_lists_vessel_seed42.json", "w"), indent=1)
YOLO_DIR = WORK_DIR / "yolo_data"
for split_name, prs in splits.items():
    (YOLO_DIR/split_name/"images").mkdir(parents=True, exist_ok=True); (YOLO_DIR/split_name/"labels").mkdir(parents=True, exist_ok=True)
    for img_p, lbl_p in prs: shutil.copy(img_p, YOLO_DIR/split_name/"images"/img_p.name); shutil.copy(lbl_p, YOLO_DIR/split_name/"labels"/lbl_p.name)
YAML_PATH = YOLO_DIR / "ships.yaml"
YAML_PATH.write_text(f"path: {YOLO_DIR}\ntrain: train/images\nval: val/images\ntest: test/images\n\nnc: {NUM_CLASSES}\nnames: {CLASS_NAMES}\n")
EFFNET_DIR = WORK_DIR / "effnet_data"
for split_name, prs in splits.items():
    for img_p, lbl_p in prs:
        lines = [l.strip() for l in open(lbl_p) if l.strip()]
        if not lines: continue
        d = EFFNET_DIR / split_name / CLASS_NAMES[int(lines[0].split()[0])].replace(" ", "_"); d.mkdir(parents=True, exist_ok=True); shutil.copy(img_p, d / img_p.name)
RES_PATH = WORK_DIR / "vessel_split_results.json"
RESULTS = json.load(open(RES_PATH)) if RES_PATH.exists() else {}
def save():
    json.dump(RESULTS, open(RES_PATH, "w"), indent=2)
def hours(): return (time.time() - T_START) / 3600
print(f"setup done in {hours():.2f} h")''')

code(r'''import torch, pandas as pd
from ultralytics import YOLO
from sklearn.metrics import f1_score
OUT_DIR = WORK_DIR / "vessel_runs"
tp = splits["test"]; GT = [int(open(l).readline().split()[0]) for _, l in tp]; PATHS = [str(p) for p, _ in tp]

def run_yolo(label, weights, seed):
    key = f"{label}_seed{seed}"
    if key in RESULTS: print("skip", key); return
    name = f"{label.lower()}_seed{seed}"; t0 = time.time(); m = YOLO(weights)
    m.train(data=str(YAML_PATH), epochs=100, imgsz=640, batch=16, device=0, project=str(OUT_DIR), name=name, exist_ok=True, seed=seed, deterministic=True,
            fliplr=0.5, flipud=0.1, mosaic=1.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, optimizer="SGD", lr0=0.01, lrf=0.01, weight_decay=0.0005,
            warmup_epochs=3, patience=15, save_period=-1, verbose=False, plots=False)
    best = YOLO(str(OUT_DIR / name / "weights" / "best.pt"))
    vm = best.val(data=str(YAML_PATH), split="test", imgsz=640, batch=16, device=0, verbose=False, plots=False)
    preds = []
    for i in range(0, len(PATHS), 32):
        for r in best.predict(PATHS[i:i+32], imgsz=640, conf=0.25, verbose=False, device=0):
            preds.append(int(r.boxes.cls[r.boxes.conf.argmax()]) if len(r.boxes) else -1)
    rc = pd.read_csv(OUT_DIR / name / "results.csv"); rc.columns = [c.strip() for c in rc.columns]
    RESULTS[key] = {"model": label, "seed": seed, "mAP@0.5": round(float(vm.box.map50), 4), "mAP@0.5:0.95": round(float(vm.box.map), 4),
        "precision": round(float(vm.box.mp), 4), "recall": round(float(vm.box.mr), 4),
        "image_level_acc": round(sum(p == g for p, g in zip(preds, GT)) / len(GT), 4),
        "image_level_macro_f1": round(float(f1_score(GT, preds, labels=list(range(10)), average="macro", zero_division=0)), 4),
        "no_det_rate": round(sum(p == -1 for p in preds) / len(preds), 4),
        "recall_per_class": {vm.names[int(ci)]: round(float(vm.box.r[i]), 4) for i, ci in enumerate(vm.box.ap_class_index)},
        "epochs_run": int(rc["epoch"].max()) + 1, "best_epoch": int(rc.iloc[rc["metrics/mAP50(B)"].idxmax()]["epoch"]) + 1,
        "train_minutes": round((time.time() - t0) / 60, 1)}
    save(); print(key, {k: v for k, v in RESULTS[key].items() if k != "recall_per_class"}, f"elapsed {hours():.2f} h")
    for f in glob.glob(str(OUT_DIR / name / "weights" / "*.pt")): os.remove(f)''')

code(r'''import torch.nn as nn, torch.optim as optim, timm
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
IMG_SIZE, BATCH_SIZE, EPOCHS, LR, WD, DROPOUT = 380, 32, 50, 1e-4, 1e-4, 0.3
MEAN, STD = [0.485,0.456,0.406], [0.229,0.224,0.225]
train_tf = T.Compose([T.Resize((IMG_SIZE+20, IMG_SIZE+20)), T.RandomCrop(IMG_SIZE), T.RandomHorizontalFlip(0.5), T.RandomRotation(15), T.ColorJitter(0.2,0.2,0.1), T.ToTensor(), T.Normalize(MEAN, STD)])
val_tf = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
class EfficientNetB4Ship(nn.Module):
    def __init__(self, num_classes=10, dropout=0.3):
        super().__init__(); self.backbone = timm.create_model("efficientnet_b4", pretrained=True, num_classes=0, global_pool="")
        allp = list(self.backbone.named_parameters()); fu = int(len(allp)*0.75)
        for i, (_, p) in enumerate(allp): p.requires_grad = (i >= fu)
        n = self.backbone.num_features; self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n,512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(512,num_classes))
    def forward(self, x): return self.head(self.pool(self.backbone.forward_features(x)))

def run_effnet(seed):
    key = f"EfficientNet-B4_seed{seed}"
    if key in RESULTS: print("skip", key); return
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    tr = ImageFolder(str(EFFNET_DIR/'train'), transform=train_tf); va = ImageFolder(str(EFFNET_DIR/'val'), transform=val_tf); te = ImageFolder(str(EFFNET_DIR/'test'), transform=val_tf)
    trl = DataLoader(tr, BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True); val = DataLoader(va, BATCH_SIZE, num_workers=2); tel = DataLoader(te, BATCH_SIZE, num_workers=2)
    model = EfficientNetB4Ship(dropout=DROPOUT).cuda()
    opt = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WD)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6); crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_acc, best_state, t0 = 0, None, time.time()
    for ep in range(EPOCHS):
        model.train()
        for x, y in trl:
            x, y = x.cuda(), y.cuda(); opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
        sch.step(); model.eval(); vc = vn = 0
        with torch.no_grad():
            for x, y in val:
                vc += (model(x.cuda()).argmax(1).cpu() == y).sum().item(); vn += len(y)
        if vc/vn > best_acc: best_acc = vc/vn; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == EPOCHS-1: print(f"seed {seed} ep {ep+1}: val {vc/vn:.4f}")
    model.load_state_dict(best_state); model.eval(); P, G = [], []
    with torch.no_grad():
        for x, y in tel: P += model(x.cuda()).argmax(1).cpu().tolist(); G += y.tolist()
    names = [c.replace("_", " ") for c in te.classes]
    RESULTS[key] = {"model": "EfficientNet-B4", "seed": seed, "accuracy": round(accuracy_score(G, P), 4),
        "precision_macro": round(precision_score(G, P, average="macro", zero_division=0), 4), "recall_macro": round(recall_score(G, P, average="macro", zero_division=0), 4),
        "f1_macro": round(f1_score(G, P, average="macro", zero_division=0), 4), "best_val_acc": round(best_acc, 4),
        "recall_per_class": {names[i]: round(float(r), 4) for i, r in enumerate(recall_score(G, P, average=None, zero_division=0))},
        "confusion_matrix": confusion_matrix(G, P).tolist(), "train_minutes": round((time.time()-t0)/60, 1)}
    save(); print(key, {k: v for k, v in RESULTS[key].items() if k not in ("recall_per_class", "confusion_matrix")}, f"elapsed {hours():.2f} h")''')

code(r'''# expected minutes per run from gemi-faz1-grup-split-egitim, x1.3 safety margin
PLAN = [("yolo", "YOLOv11s", "yolo11s.pt", 0, 75), ("eff", None, None, 42, 98),
        ("yolo", "YOLOv8s", "yolov8s.pt", 0, 52), ("yolo", "YOLOv5su", "yolov5su.pt", 0, 58),
        ("yolo", "YOLOv11s", "yolo11s.pt", 1, 75), ("eff", None, None, 1, 98)]
for kind, label, weights, seed, minutes in PLAN:
    if hours() + 1.3 * minutes / 60 > BUDGET_H:
        print(f"stop: {hours():.2f} h used, next run ({label or 'EfficientNet-B4'} seed {seed}) would not fit"); break
    if kind == "yolo": run_yolo(label, weights, seed)
    else: run_effnet(seed)
print(f"finished at {hours():.2f} h; runs:", sorted(RESULTS))''')

code(r'''summary = {}
for m in ["YOLOv11s", "YOLOv8s", "YOLOv5su", "EfficientNet-B4"]:
    runs = [v for k, v in RESULTS.items() if not k.startswith("_") and v["model"] == m]
    met = "accuracy" if m == "EfficientNet-B4" else "image_level_acc"
    vals = [r[met] for r in runs]
    if vals: summary[m] = {"n_seeds": len(vals), "values": vals, "mean": round(float(np.mean(vals)), 4)}
RESULTS["_summary"] = summary; save()
print(json.dumps(summary, indent=1))
shutil.rmtree(EFFNET_DIR, ignore_errors=True); shutil.rmtree(YOLO_DIR, ignore_errors=True)
print("done")''')

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("vessel_split.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
