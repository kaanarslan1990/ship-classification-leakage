"""Build notebooks/hybrid_cascade.ipynb (Kaggle: ship-hybrid-cascade).

Two training-free hybrid experiments with the seed-0 group-split checkpoints of
ship-group-split-training (yolo_runs/yolov11s_group/weights/best.pt,
best_efficientnet_b4_group.pth). Seeds 1/2 (ship-group-split-seeds-1-2) and the
vessel-disjoint runs deleted their weights, so only seed 0 can be evaluated.

E0  complementarity / fusion on the group-aware split (val 849, test 796):
    agreement table, oracle, McNemar, score fusion (w on val), confidence gating
    (tau on val), per-class recall and macro-F1.
E2a SeaShips cascade: class-agnostic YOLOv11s boxes (plain and SAHI 320/512,
    overlap 0.2) matched to GT at IoU >= 0.5, predicted crop (+8% margin) ->
    EfficientNet-B4. Same 2,500-label sample and class mapping as ship-cross-dataset-zero-shot.

Inputs: Ships Image Dataset, Seaships7k, notebook output ship-group-split-training.

    python notebooks/build_hybrid_cascade.py
"""
import json
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("# Training-free hybrid / cascade experiments (E0 fusion, E2a SeaShips cascade)\n"
   "Seed-0 group-split checkpoints from `ship-group-split-training`; no training. "
   "Results are written to `hybrid_cascade_results.json` after every block.")

code("%pip install -q ultralytics timm sahi")

code(r'''import time, random, json, re, collections, os, glob, math
T_START = time.time()
from pathlib import Path
import numpy as np, yaml, torch, torch.nn as nn, timm
from PIL import Image
import torchvision.transforms as T
from ultralytics import YOLO
from sklearn.metrics import f1_score, recall_score
from scipy.stats import binomtest, chi2
DEV = "cuda" if torch.cuda.is_available() else "cpu"
W = Path("/kaggle/working")
def find(pat): return sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True))
CLASS_NAMES = ["Aircraft Carrier","Bulkers","Car Carrier","Container Ship","Cruise","DDG","Recreational","Sailboat","Submarine","Tug"]; NC = 10
RES_PATH = W / "hybrid_cascade_results.json"
RESULTS = {"_meta": {"checkpoints": "ship-group-split-training seed 0 (YOLO) / 42 (EfficientNet); seeds 1-2 and vessel-split weights were not kept",
                     "image_level_acc": "YOLO: class of the highest-confidence box at conf 0.25, no box = wrong; EfficientNet: argmax softmax, 380 px resize"}}
def save(): json.dump(RESULTS, open(RES_PATH, "w"), indent=2)
def wilson(k, n, z=1.96):
    if n == 0: return [float("nan")] * 2
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [round(c - h, 4), round(c + h, 4)]

class EfficientNetB4Ship(nn.Module):
    def __init__(self, num_classes=10, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b4", pretrained=False, num_classes=0, global_pool="")
        n = self.backbone.num_features; self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n,512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(512,num_classes))
    def forward(self, x): return self.head(self.pool(self.backbone.forward_features(x)))
EFF_PTH = find("best_efficientnet_b4_group.pth")[0]
YOLO_PT = [p for p in find("best.pt") if "yolov11s_group" in p][0]
print("EFF", EFF_PTH, "\nYOLO", YOLO_PT)
eff = EfficientNetB4Ship().to(DEV); eff.load_state_dict(torch.load(EFF_PTH, map_location=DEV)); eff.eval()
yolo = YOLO(YOLO_PT)
tf = T.Compose([T.Resize((380, 380)), T.ToTensor(), T.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])])

@torch.no_grad()
def eff_softmax(pils, bs=32):
    out = []
    for i in range(0, len(pils), bs):
        x = torch.stack([tf(p.convert("RGB")) for p in pils[i:i+bs]]).to(DEV)
        out.append(torch.softmax(eff(x), 1).cpu().numpy())
    return np.concatenate(out)

def yolo_boxes(paths, conf, bs=32, imgsz=640):
    """per image: list of (cls, conf, xyxyn), class-aware NMS as in training/evaluation."""
    res = []
    for i in range(0, len(paths), bs):
        for r in yolo.predict(paths[i:i+bs], imgsz=imgsz, conf=conf, verbose=False, device=0 if DEV == "cuda" else "cpu"):
            res.append([(int(c), float(cf), b.tolist()) for c, cf, b in zip(r.boxes.cls.cpu(), r.boxes.conf.cpu(), r.boxes.xyxyn.cpu())])
    return res
print(f"setup {time.time()-T_START:.0f} s")''')

md("## Group-aware split (identical to ship-group-split-training)")

code(r'''DATA_ROOT = Path(sorted(glob.glob("/kaggle/input/**/ships-dataset", recursive=True))[0]); print("DATA_ROOT:", DATA_ROOT)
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
def ufind(x):
    parent.setdefault(x, x)
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(a, b): parent[ufind(a)] = ufind(b)
for i, (p, l) in enumerate(pairs):
    h = dhash(p); union(('i', i), ('s', stem_key(p.name))); union(('i', i), ('h', h))
groups = collections.defaultdict(list)
for i in range(len(pairs)): groups[ufind(('i', i))].append(i)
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
assert len(glist) == 2908 and sizes == {"train": 6831, "val": 849, "test": 796}, "group split differs from ship-group-split-training"
# cross-check against the saved per-image lists, when present
sl = find("split_lists_group_seed42.json")
try:
    L = json.load(open(sl[0])).get("lists", {}) if sl else {}
    for k in ("val", "test"):
        if k in L:
            saved = set(map(lambda x: Path(x if isinstance(x, str) else x[0]).name, L[k])); ours = set(p.name for p, _ in splits[k])
            print(f"{k}: saved list {len(saved)}, ours {len(ours)}, overlap {len(saved & ours)}")
except Exception as e: print("split-list cross-check skipped:", repr(e)[:120])
print(f"split {time.time()-T_START:.0f} s")''')

md("## E0 — complementarity and fusion (YOLOv11s vs EfficientNet-B4)")

code(r'''def collect(split):
    prs = splits[split]; paths = [str(p) for p, _ in prs]
    gt = np.array([int(open(l).readline().split()[0]) for _, l in prs])
    b25 = yolo_boxes(paths, conf=0.25); b001 = yolo_boxes(paths, conf=0.001)
    ytop = np.array([max(b, key=lambda d: d[1])[0] if b else -1 for b in b25])
    yconf = np.array([max(d[1] for d in b) if b else 0.0 for b in b25])
    yscore = np.zeros((len(paths), NC))          # per-class max box confidence at conf >= 0.001
    for i, b in enumerate(b001):
        for c, cf, _ in b: yscore[i, c] = max(yscore[i, c], cf)
    pe = eff_softmax([Image.open(p) for p in paths])
    return dict(paths=paths, gt=gt, ytop=ytop, yconf=yconf, yscore=yscore, pe=pe)
D = {s: collect(s) for s in ("val", "test")}
np.savez_compressed(W / "e0_predictions.npz", **{f"{s}_{k}": (np.array(v) if k != "paths" else np.array([Path(x).name for x in v])) for s in D for k, v in D[s].items()})
print(f"E0 inference {time.time()-T_START:.0f} s")''')

code(r'''def metrics(gt, pred):
    ok = pred == gt
    return {"acc": round(float(ok.mean()), 4), "n_correct": int(ok.sum()), "n": int(len(gt)), "wilson95": wilson(int(ok.sum()), len(gt)),
            "macro_f1": round(float(f1_score(gt, pred, labels=list(range(NC)), average="macro", zero_division=0)), 4),
            "recall_per_class": {CLASS_NAMES[c]: round(float((pred[gt == c] == c).mean()), 4) for c in range(NC) if (gt == c).any()}}
def mcnemar(a_ok, b_ok):
    b = int((a_ok & ~b_ok).sum()); c = int((~a_ok & b_ok).sum())
    p_exact = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return {"only_first_correct": b, "only_second_correct": c, "p_exact_binomial": round(p_exact, 4), "chi2_cc": round(stat, 3), "p_chi2_cc": round(float(chi2.sf(stat, 1)), 4)}
def ynorm(s):
    t = s.sum(1, keepdims=True); return np.where(t > 0, s / np.maximum(t, 1e-12), 1.0 / NC)
def fuse(d, w): return (w * ynorm(d["yscore"]) + (1 - w) * d["pe"]).argmax(1)
def gate(d, tau): return np.where((d["ytop"] >= 0) & (d["yconf"] >= tau), d["ytop"], d["pe"].argmax(1))
def pick(fn, grid, d):
    # max val accuracy; ties -> higher val macro-F1, then the parameter closest to the grid middle
    mid = (grid[0] + grid[-1]) / 2
    sc = [((fn(d, g) == d["gt"]).mean(), f1_score(d["gt"], fn(d, g), average="macro", zero_division=0), -abs(g - mid), g) for g in grid]
    best = max(sc); return float(best[3]), round(float(best[0]), 4)

E0 = {}
for s in ("val", "test"):
    d = D[s]; y_ok = d["ytop"] == d["gt"]; e_ok = d["pe"].argmax(1) == d["gt"]
    E0[s] = {"YOLOv11s": metrics(d["gt"], d["ytop"]), "EfficientNet-B4": metrics(d["gt"], d["pe"].argmax(1)),
             "yolo_no_box": int((d["ytop"] < 0).sum()),
             "agreement": {"both_correct": int((y_ok & e_ok).sum()), "only_yolo_correct": int((y_ok & ~e_ok).sum()),
                           "only_effnet_correct": int((~y_ok & e_ok).sum()), "both_wrong": int((~y_ok & ~e_ok).sum())},
             "oracle_acc": round(float((y_ok | e_ok).mean()), 4), "oracle_wilson95": wilson(int((y_ok | e_ok).sum()), len(y_ok)),
             "mcnemar_yolo_vs_effnet": mcnemar(y_ok, e_ok)}
WGRID = [round(x, 2) for x in np.arange(0, 1.0001, 0.05)]; TGRID = [round(x, 2) for x in np.arange(0, 1.0001, 0.01)]
w, w_val = pick(fuse, WGRID, D["val"]); tau, t_val = pick(gate, TGRID, D["val"])
dt = D["test"]; y_ok = dt["ytop"] == dt["gt"]; e_ok = dt["pe"].argmax(1) == dt["gt"]
pf, pg = fuse(dt, w), gate(dt, tau)
E0["fusion"] = {"rule": "argmax(w * YOLO per-class max box conf (conf>=0.001, L1-normalised; uniform if no box) + (1-w) * EfficientNet softmax)",
                "w_grid": "0..1 step 0.05", "w_selected_on_val": w, "val_acc_at_w": w_val, "test": metrics(dt["gt"], pf),
                "mcnemar_vs_yolo": mcnemar(pf == dt["gt"], y_ok), "mcnemar_vs_effnet": mcnemar(pf == dt["gt"], e_ok),
                "test_acc_over_w_grid_for_reference_only": {str(g): round(float((fuse(dt, g) == dt["gt"]).mean()), 4) for g in WGRID}}
E0["gating"] = {"rule": "YOLO top-box class if its conf >= tau, else EfficientNet argmax (no box -> EfficientNet)",
                "tau_grid": "0..1 step 0.01", "tau_selected_on_val": tau, "val_acc_at_tau": t_val, "test": metrics(dt["gt"], pg),
                "test_share_routed_to_yolo": round(float(((dt["ytop"] >= 0) & (dt["yconf"] >= tau)).mean()), 4),
                "mcnemar_vs_yolo": mcnemar(pg == dt["gt"], y_ok), "mcnemar_vs_effnet": mcnemar(pg == dt["gt"], e_ok)}
E0["note"] = "val also selected the checkpoints (best val mAP / best val acc), so val accuracy is optimistic and leaves few disagreements to tune on"
RESULTS["E0_group_split_seed0"] = E0; save()
print(json.dumps({k: (v if k in ("fusion", "gating") else {kk: vv for kk, vv in v.items() if kk != "recall_per_class"}) for k, v in E0.items() if k != "note"}, indent=1)[:6000])''')

md("## E2a — SeaShips cascade: YOLOv11s boxes (class ignored) → EfficientNet-B4 on the predicted crop")

code(r'''def norm(s): return str(s).lower().replace('-',' ').replace('_',' ').strip()
random.seed(0)   # same sample as ship-cross-dataset-zero-shot (no other random calls precede it there)
dy = [y for y in find('data.yaml') if 'seaships' in y.lower()][0]; names = yaml.safe_load(open(dy))['names']
if isinstance(names, dict): names = [names[k] for k in sorted(names)]
smap = {'bulk cargo carrier':'Bulk','ore carrier':'Bulk','general cargo ship':'Bulk','container ship':'Container','passenger ship':'Passenger','fishing boat':'Fishing'}
root = os.path.dirname(dy); labels = sorted(glob.glob(root+'/**/labels/*.txt', recursive=True)); random.shuffle(labels); labels = labels[:2500]
items = []   # (img_path, coarse_gt, xyxyn)
for lb in labels:
    im = glob.glob(os.path.join(os.path.dirname(os.path.dirname(lb)), 'images', os.path.splitext(os.path.basename(lb))[0]+'.*'))
    if not im: continue
    for line in open(lb):
        t = line.split()
        if len(t) < 5: continue
        c = smap.get(norm(names[int(t[0])]))
        if c is None: continue
        cx, cy, w_, h_ = map(float, t[1:5]); items.append((im[0], c, [cx-w_/2, cy-h_/2, cx+w_/2, cy+h_/2]))
SHARED = ['Bulk', 'Container', 'Passenger']; O2C = {'Bulkers':'Bulk', 'Container Ship':'Container', 'Cruise':'Passenger'}
uniq = sorted(set(p for p, _, _ in items)); SIZE = {p: Image.open(p).size for p in uniq}
print('SeaShips objects', len(items), collections.Counter(i[1] for i in items), 'images', len(uniq), 'sizes', collections.Counter(SIZE.values()).most_common(3))
def area_px(p, b): Wd, Hd = SIZE[p]; return (b[2]-b[0]) * Wd * (b[3]-b[1]) * Hd
def size_bin(a): return 'small' if a < 32**2 else ('medium' if a < 96**2 else 'large')
BIN = [size_bin(area_px(p, b)) for p, _, b in items]
def crop(p, b, m=0.08):
    im = Image.open(p).convert('RGB'); Wd, Hd = im.size
    return im.crop((max(0,(b[0]-m*(b[2]-b[0]))*Wd), max(0,(b[1]-m*(b[3]-b[1]))*Hd), min(Wd,(b[2]+m*(b[2]-b[0]))*Wd), min(Hd,(b[3]+m*(b[3]-b[1]))*Hd)))
def to_coarse(probs): return [O2C.get(CLASS_NAMES[i], 'OOT') for i in probs.argmax(1)]
# reference: EfficientNet on the GT crop (paper: acc 0.3663 over 2,490 shared-class objects)
gt_crop_pred = to_coarse(eff_softmax([crop(p, b) for p, _, b in items]))
idx = [i for i, it in enumerate(items) if it[1] in SHARED]
gt_crop_acc = float(np.mean([gt_crop_pred[i] == items[i][1] for i in idx]))
print(f'GT-crop EfficientNet acc {gt_crop_acc:.4f} on {len(idx)} objects (paper 0.3663 / 2490)')
E2 = {"sample": {"n_label_files": len(labels), "n_images": len(uniq), "n_objects": len(items), "n_shared_objects": len(idx),
                 "per_class": dict(collections.Counter(i[1] for i in items)), "size_bins_shared": dict(collections.Counter(BIN[i] for i in idx)),
                 "mapping": "Bulkers->Bulk (bulk cargo carrier, ore carrier, general cargo ship); Container Ship->Container; Cruise->Passenger; fishing boat excluded"},
      "gt_crop_effnet": {"acc": round(gt_crop_acc, 4), "wilson95": wilson(sum(gt_crop_pred[i] == items[i][1] for i in idx), len(idx)),
                         "acc_by_size": {s: round(float(np.mean([gt_crop_pred[i] == items[i][1] for i in idx if BIN[i] == s])), 4) for s in ('small','medium','large') if any(BIN[i] == s for i in idx)}}}
RESULTS["E2a_seaships_cascade"] = E2; save()''')

code(r'''from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from torchvision.ops import nms, box_iou

def agnostic(boxes_xyxy_px, scores, iou=0.5):
    if len(scores) == 0: return np.zeros((0, 4)), np.zeros(0)
    b = torch.tensor(boxes_xyxy_px, dtype=torch.float32); s = torch.tensor(scores, dtype=torch.float32)
    k = nms(b, s, iou).numpy(); return b.numpy()[k], s.numpy()[k]

def plain_boxes(conf):
    out = {}
    for p, dets in zip(uniq, yolo_boxes(uniq, conf=conf)):
        Wd, Hd = SIZE[p]
        bx = [[d[2][0]*Wd, d[2][1]*Hd, d[2][2]*Wd, d[2][3]*Hd] for d in dets]; sc = [d[1] for d in dets]
        out[p] = agnostic(bx, sc)      # class ignored: class-agnostic NMS over the class-aware detections
    return out

def sahi_boxes(slice_px, conf=0.05):
    dm = None
    for mt in ('ultralytics', 'yolov8'):
        try: dm = AutoDetectionModel.from_pretrained(model_type=mt, model_path=YOLO_PT, confidence_threshold=conf, image_size=640, device='cuda:0' if DEV == 'cuda' else 'cpu'); break
        except Exception as e: print('sahi model_type', mt, 'failed:', repr(e)[:120])
    out = {}; t0 = time.time()
    for k, p in enumerate(uniq):
        r = get_sliced_prediction(p, dm, slice_height=slice_px, slice_width=slice_px, overlap_height_ratio=0.2, overlap_width_ratio=0.2,
                                  perform_standard_pred=True, postprocess_type='NMS', postprocess_match_metric='IOU',
                                  postprocess_match_threshold=0.5, postprocess_class_agnostic=True, verbose=0)
        bx = [o.bbox.to_xyxy() for o in r.object_prediction_list]; sc = [o.score.value for o in r.object_prediction_list]
        out[p] = (np.array(bx).reshape(-1, 4), np.array(sc))
        if k % 500 == 0: print(f'  sahi {slice_px}: {k}/{len(uniq)} images, {time.time()-t0:.0f} s', flush=True)
    return out

def match(boxes_by_img, min_conf):
    """one-to-one greedy IoU matching per image (IoU >= 0.5); returns matched predicted box (px) or None per GT object."""
    res = [None] * len(items); by_img = collections.defaultdict(list)
    for i, (p, _, _) in enumerate(items): by_img[p].append(i)
    any_hit = [False] * len(items)
    for p, ids in by_img.items():
        bx, sc = boxes_by_img[p]; keep = sc >= min_conf; bx = bx[keep]
        if len(bx) == 0: continue
        Wd, Hd = SIZE[p]; g = torch.tensor([[items[i][2][0]*Wd, items[i][2][1]*Hd, items[i][2][2]*Wd, items[i][2][3]*Hd] for i in ids], dtype=torch.float32)
        M = box_iou(g, torch.tensor(bx, dtype=torch.float32)).numpy()
        for a, i in enumerate(ids): any_hit[i] = bool((M[a] >= 0.5).any())
        used_g, used_p = set(), set()
        for a, b in sorted(((a, b) for a in range(M.shape[0]) for b in range(M.shape[1]) if M[a, b] >= 0.5), key=lambda ab: -M[ab]):
            if a in used_g or b in used_p: continue
            used_g.add(a); used_p.add(b); res[ids[a]] = bx[b]
    return res, any_hit

def score_config(name, boxes_by_img, min_conf):
    m, any_hit = match(boxes_by_img, min_conf)
    hit = [i for i in idx if m[i] is not None]
    crops = []
    for i in hit:
        p = items[i][0]; Wd, Hd = SIZE[p]; b = m[i]; crops.append(crop(p, [b[0]/Wd, b[1]/Hd, b[2]/Wd, b[3]/Hd]))
    pred = dict(zip(hit, to_coarse(eff_softmax(crops)))) if crops else {}
    ok = {i: pred.get(i) == items[i][1] for i in idx}
    n_pred = int(sum(int((boxes_by_img[p][1] >= min_conf).sum()) for p in uniq))
    def by(sel):
        s = [i for i in idx if sel(i)]; h = [i for i in s if m[i] is not None]
        return {"n": len(s), "object_recall": round(len(h)/len(s), 4) if s else None,
                "effnet_acc_on_pred_crop": round(float(np.mean([ok[i] for i in h])), 4) if h else None,
                "end_to_end_acc": round(float(np.mean([ok[i] for i in s])), 4) if s else None}
    out = {"min_conf": min_conf, "n_pred_boxes": n_pred, **by(lambda i: True),
           "object_recall_wilson95": wilson(len(hit), len(idx)), "end_to_end_wilson95": wilson(sum(ok.values()), len(idx)),
           "object_recall_any_match_not_one_to_one": round(float(np.mean([any_hit[i] for i in idx])), 4),
           "gt_crop_acc_on_same_matched_objects": round(float(np.mean([gt_crop_pred[i] == items[i][1] for i in hit])), 4) if hit else None,
           "by_size": {s: by(lambda i, s=s: BIN[i] == s) for s in ('small', 'medium', 'large')},
           "by_class": {c: by(lambda i, c=c: items[i][1] == c) for c in SHARED}}
    print(name, {k: v for k, v in out.items() if k not in ('by_size', 'by_class')}, flush=True)
    E2["configs"][name] = out; save()

E2["configs"] = {}
E2["protocol"] = ("YOLOv11s group-split best.pt, 640 px; class ignored (class-agnostic NMS IoU 0.5); GT matched one-to-one greedily at IoU >= 0.5; "
                  "matched predicted box cropped with 8% margin -> EfficientNet-B4; end-to-end: missed object = wrong; COCO bins on GT box area in px")
pb = plain_boxes(0.05)
for c in (0.25, 0.05): score_config(f"plain_conf{c}", pb, c)
for sp in (512, 320):
    sb = sahi_boxes(sp, conf=0.05)
    for c in (0.25, 0.05): score_config(f"sahi{sp}_overlap0.2_conf{c}", sb, c)
    print(f'elapsed {time.time()-T_START:.0f} s')
RESULTS["_meta"]["runtime_min"] = round((time.time()-T_START)/60, 1); save()
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ('by_size', 'by_class')} for k, v in E2["configs"].items()}, indent=1))''')

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("hybrid_cascade.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
