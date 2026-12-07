"""Build notebooks/clean_label_retrain.ipynb and notebooks/noisy_label_baseline.ipynb.

Retrains YOLOv11s and EfficientNet-B4 on the group-aware split (seed 42) after the
full manual label audit (results/phase1/label_clean_manifest.json): the 379 images
judged mislabelled or unidentifiable are removed from train, val and test; the
split membership of every other image is unchanged. Recipes are identical to
gemi-faz1-grup-split-egitim / v2-group-split-seeds-1-2.

clean  : YOLOv11s seeds 0,1,2 and EfficientNet-B4 seeds 42,1,2 on cleaned labels,
         plus per-image test predictions of the original seed-0 checkpoints
         (kernel source khanlion/gemi-faz1-grup-split-egitim).
noisy  : YOLOv11s and EfficientNet-B4 seeds 1,2 on the original labels, only to get
         per-image predictions on the cleaned test set (the seed 1/2 weights of
         v2-group-split-seeds-1-2 were not kept).
Every model is scored on the full test set (796, original labels) and on the
cleaned test set (756). Results are saved after every run.

    python notebooks/build_clean_label_retrain.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DROP = json.load(open(HERE.parent / "results/phase1/label_clean_drop_list.json"))


def build(mode):
    cells = []
    md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
    md(f"# Label-cleaned retraining ({mode})\n"
       "Group-aware split (seed 42). Images judged mislabelled or unidentifiable in the full manual audit "
       "are removed (train/val for training, test for the cleaned score). Recipes identical to the paper runs.")
    code("%pip install -q ultralytics timm")
    code(f"MODE = {mode!r}\nDROP = set({json.dumps(DROP)})\nprint(MODE, len(DROP))")
    code(r'''import time
T_START = time.time()
BUDGET_H = 11.3
import random, shutil, json, re, collections, os, glob
from pathlib import Path
import numpy as np
from PIL import Image
DATA_ROOT = Path(sorted(glob.glob("/kaggle/input/**/ships-dataset", recursive=True))[0]); print("DATA_ROOT:", DATA_ROOT)
WORK_DIR = Path("/kaggle/working")
CLASS_NAMES = ["Aircraft Carrier","Bulkers","Car Carrier","Container Ship","Cruise","DDG","Recreational","Sailboat","Submarine","Tug"]; NUM_CLASSES = 10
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
def cls_of(l):
    lines = [x for x in open(l) if x.strip()]; return int(lines[0].split()[0]) if lines else -1
def dhash(path, size=16):
    im = Image.open(path).convert('L').resize((size+1, size), Image.LANCZOS); a = np.asarray(im, dtype=np.int16)
    return np.packbits((a[:,1:] > a[:,:-1]).ravel()).tobytes()
def stem_key(name):
    s = name.rsplit('.', 1)[0]; s = re.sub(r'\.rf\.[0-9a-f]{32}$', '', s); s = re.sub(r'_(jpg|jpeg|png)$', '', s, flags=re.I); return s.lower()
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[find(a)] = find(b)
for i, (p, l) in enumerate(pairs):
    union(('i', i), ('s', stem_key(p.name))); union(('i', i), ('h', dhash(p)))
groups = collections.defaultdict(list)
for i in range(len(pairs)): groups[find(('i', i))].append(i)
glist = list(groups.values())
def gclass(g): return collections.Counter(cls_of(pairs[i][1]) for i in g).most_common(1)[0][0]
random.seed(42)
buckets = collections.defaultdict(list)
for g in glist: buckets[gclass(g)].append(g)
splits = {"train": [], "val": [], "test": []}
for c, gs in buckets.items():
    random.shuffle(gs); n = sum(len(g) for g in gs); tr_target, va_target = 0.80*n, 0.10*n; acc = 0
    for g in gs:
        tgt = "train" if acc < tr_target else ("val" if acc < tr_target+va_target else "test")
        splits[tgt].extend(pairs[i] for i in g); acc += len(g)
for k in splits: random.shuffle(splits[k])
sizes = {k: len(v) for k, v in splits.items()}; print("groups:", len(glist), sizes)
assert len(glist) == 2908 and sizes == {"train": 6831, "val": 849, "test": 796}, "group split differs"
assert DROP <= {p.name for p, _ in pairs}
TEST_ALL = splits["test"]
TEST_CLEAN_NAMES = {p.name for p, _ in TEST_ALL if p.name not in DROP}
if MODE == "clean":
    train_splits = {k: [pl for pl in v if pl[0].name not in DROP] for k, v in splits.items() if k != "test"}
else:
    train_splits = {k: v for k, v in splits.items() if k != "test"}
print("training sizes:", {k: len(v) for k, v in train_splits.items()}, "| test all", len(TEST_ALL), "clean", len(TEST_CLEAN_NAMES))
assert len(TEST_CLEAN_NAMES) == 756
YOLO_DIR = WORK_DIR / "yolo_data"
for split_name, prs in list(train_splits.items()) + [("test", TEST_ALL)]:
    (YOLO_DIR/split_name/"images").mkdir(parents=True, exist_ok=True); (YOLO_DIR/split_name/"labels").mkdir(parents=True, exist_ok=True)
    for img_p, lbl_p in prs: shutil.copy(img_p, YOLO_DIR/split_name/"images"/img_p.name); shutil.copy(lbl_p, YOLO_DIR/split_name/"labels"/lbl_p.name)
YAML_PATH = YOLO_DIR / "ships.yaml"
YAML_PATH.write_text(f"path: {YOLO_DIR}\ntrain: train/images\nval: val/images\ntest: test/images\n\nnc: {NUM_CLASSES}\nnames: {CLASS_NAMES}\n")
EFFNET_DIR = WORK_DIR / "effnet_data"
for split_name, prs in list(train_splits.items()) + [("test", TEST_ALL)]:
    for img_p, lbl_p in prs:
        d = EFFNET_DIR / split_name / CLASS_NAMES[cls_of(lbl_p)].replace(" ", "_"); d.mkdir(parents=True, exist_ok=True); shutil.copy(img_p, d / img_p.name)
RES_PATH = WORK_DIR / f"{MODE}_label_results.json"
RESULTS = json.load(open(RES_PATH)) if RES_PATH.exists() else {}
def save(): json.dump(RESULTS, open(RES_PATH, "w"), indent=1)
def hours(): return (time.time() - T_START) / 3600
GT = {p.name: cls_of(l) for p, l in TEST_ALL}
from sklearn.metrics import f1_score, recall_score
def score(preds):
    """preds: name -> class id (-1 = no detection). Scores on the full and the cleaned test set."""
    out = {}
    for tag, names in (("test_all", list(GT)), ("test_clean", sorted(TEST_CLEAN_NAMES))):
        g = [GT[n] for n in names]; p = [preds[n] for n in names]
        out[tag] = {"n": len(names), "acc": round(sum(a == b for a, b in zip(g, p)) / len(g), 4),
                    "macro_f1": round(float(f1_score(g, p, labels=list(range(10)), average="macro", zero_division=0)), 4),
                    "recall_per_class": {CLASS_NAMES[i]: round(float(r), 4) for i, r in enumerate(recall_score(g, p, labels=list(range(10)), average=None, zero_division=0))}}
    return out
print(f"setup done in {hours():.2f} h")''')
    code(r'''import torch, pandas as pd
from ultralytics import YOLO
OUT_DIR = WORK_DIR / "runs"
TEST_PATHS = [str(p) for p, _ in TEST_ALL]
def yolo_preds(model):
    preds = {}
    for i in range(0, len(TEST_PATHS), 32):
        for path, r in zip(TEST_PATHS[i:i+32], model.predict(TEST_PATHS[i:i+32], imgsz=640, conf=0.25, verbose=False, device=0)):
            preds[Path(path).name] = int(r.boxes.cls[r.boxes.conf.argmax()]) if len(r.boxes) else -1
    return preds
def run_yolo(seed):
    key = f"YOLOv11s_{MODE}_seed{seed}"
    if key in RESULTS: print("skip", key); return
    name = f"yolov11s_{MODE}_seed{seed}"; t0 = time.time(); m = YOLO("yolo11s.pt")
    m.train(data=str(YAML_PATH), epochs=100, imgsz=640, batch=16, device=0, project=str(OUT_DIR), name=name, exist_ok=True, seed=seed, deterministic=True,
            fliplr=0.5, flipud=0.1, mosaic=1.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, optimizer="SGD", lr0=0.01, lrf=0.01, weight_decay=0.0005,
            warmup_epochs=3, patience=15, save_period=-1, verbose=False, plots=False)
    best = YOLO(str(OUT_DIR / name / "weights" / "best.pt"))
    preds = yolo_preds(best)
    rc = pd.read_csv(OUT_DIR / name / "results.csv"); rc.columns = [c.strip() for c in rc.columns]
    RESULTS[key] = {"model": "YOLOv11s", "labels": MODE, "seed": seed, **score(preds), "preds": preds,
                    "epochs_run": int(rc["epoch"].max()) + 1, "best_epoch": int(rc.iloc[rc["metrics/mAP50(B)"].idxmax()]["epoch"]) + 1,
                    "train_minutes": round((time.time() - t0) / 60, 1)}
    save(); print(key, RESULTS[key]["test_all"]["acc"], RESULTS[key]["test_clean"]["acc"], f"elapsed {hours():.2f} h")
    keep = WORK_DIR / "weights"; keep.mkdir(exist_ok=True); shutil.copy(OUT_DIR / name / "weights" / "best.pt", keep / f"{name}.pt")
    for f in glob.glob(str(OUT_DIR / name / "weights" / "*.pt")): os.remove(f)''')
    code(r'''import torch.nn as nn, torch.optim as optim, timm
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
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
def eff_preds(model):
    te = ImageFolder(str(EFFNET_DIR/'test'), transform=val_tf)
    cls_map = [CLASS_NAMES.index(c.replace("_", " ")) for c in te.classes]
    names = [Path(s).name for s, _ in te.samples]; P = []
    model.eval()
    with torch.no_grad():
        for x, _ in DataLoader(te, BATCH_SIZE, num_workers=2): P += model(x.cuda()).argmax(1).cpu().tolist()
    return {n: cls_map[p] for n, p in zip(names, P)}
def run_effnet(seed):
    key = f"EfficientNet-B4_{MODE}_seed{seed}"
    if key in RESULTS: print("skip", key); return
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    tr = ImageFolder(str(EFFNET_DIR/'train'), transform=train_tf); va = ImageFolder(str(EFFNET_DIR/'val'), transform=val_tf)
    assert tr.classes == va.classes and len(tr.classes) == 10
    trl = DataLoader(tr, BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True); val = DataLoader(va, BATCH_SIZE, num_workers=2)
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
            for x, y in val: vc += (model(x.cuda()).argmax(1).cpu() == y).sum().item(); vn += len(y)
        if vc/vn > best_acc: best_acc = vc/vn; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == EPOCHS-1: print(f"seed {seed} ep {ep+1}: val {vc/vn:.4f}")
    model.load_state_dict(best_state); preds = eff_preds(model)
    RESULTS[key] = {"model": "EfficientNet-B4", "labels": MODE, "seed": seed, **score(preds), "preds": preds,
                    "best_val_acc": round(best_acc, 4), "train_minutes": round((time.time()-t0)/60, 1)}
    save(); print(key, RESULTS[key]["test_all"]["acc"], RESULTS[key]["test_clean"]["acc"], f"elapsed {hours():.2f} h")
    keep = WORK_DIR / "weights"; keep.mkdir(exist_ok=True); torch.save(best_state, keep / f"efficientnet_b4_{MODE}_seed{seed}.pth")''')
    if mode == "clean":
        code(r'''# original seed-0 checkpoints (trained on the uncleaned labels) scored on both test sets
src = sorted(glob.glob("/kaggle/input/**/yolo_runs/yolov11s_group/weights/best.pt", recursive=True))
eff_src = sorted(glob.glob("/kaggle/input/**/best_efficientnet_b4_group.pth", recursive=True))
print(src, eff_src)
if src and "YOLOv11s_noisy_seed0" not in RESULTS:
    RESULTS["YOLOv11s_noisy_seed0"] = {"model": "YOLOv11s", "labels": "noisy", "seed": 0, "source": "gemi-faz1-grup-split-egitim", **score(p := yolo_preds(YOLO(src[0]))), "preds": p}; save()
if eff_src and "EfficientNet-B4_noisy_seed42" not in RESULTS:
    m = EfficientNetB4Ship().cuda(); m.load_state_dict(torch.load(eff_src[0], map_location="cuda"))
    RESULTS["EfficientNet-B4_noisy_seed42"] = {"model": "EfficientNet-B4", "labels": "noisy", "seed": 42, "source": "gemi-faz1-grup-split-egitim", **score(p := eff_preds(m)), "preds": p}; save()
for k in ("YOLOv11s_noisy_seed0", "EfficientNet-B4_noisy_seed42"):
    if k in RESULTS: print(k, RESULTS[k]["test_all"]["acc"], RESULTS[k]["test_clean"]["acc"])''')
        plan = '[("yolo", 0, 60), ("eff", 42, 105), ("yolo", 1, 60), ("eff", 1, 105), ("yolo", 2, 60), ("eff", 2, 105)]'
    else:
        plan = '[("yolo", 1, 60), ("eff", 1, 105), ("yolo", 2, 60), ("eff", 2, 105)]'
    code(f"PLAN = {plan}\n" + r'''for kind, seed, minutes in PLAN:
    if hours() + 1.2 * minutes / 60 > BUDGET_H:
        print(f"stop: {hours():.2f} h used, next run ({kind} seed {seed}) would not fit"); break
    run_yolo(seed) if kind == "yolo" else run_effnet(seed)
print(f"finished at {hours():.2f} h; runs:", sorted(RESULTS))''')
    code(r'''summary = {}
for m in ("YOLOv11s", "EfficientNet-B4"):
    for lab in ("noisy", "clean"):
        runs = [v for k, v in RESULTS.items() if not k.startswith("_") and v["model"] == m and v["labels"] == lab]
        for t in ("test_all", "test_clean"):
            vals = [r[t]["acc"] for r in runs]
            if vals: summary[f"{m} {lab}-trained {t} acc"] = {"seeds": [r["seed"] for r in runs], "values": vals, "mean": round(float(np.mean(vals)), 4),
                                                             "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None}
RESULTS["_summary"] = summary; save(); print(json.dumps(summary, indent=1))
shutil.rmtree(EFFNET_DIR, ignore_errors=True); shutil.rmtree(YOLO_DIR, ignore_errors=True); shutil.rmtree(OUT_DIR, ignore_errors=True)
print("done")''')
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / f"{mode}_label_{'retrain' if mode == 'clean' else 'baseline'}.ipynb"
    json.dump(nb, open(out, "w"), indent=1); print("wrote", out)


build("clean")
build("noisy")
