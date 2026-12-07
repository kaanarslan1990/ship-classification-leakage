"""Build notebooks/seaships_finetune.ipynb (Kaggle: ship-seaships-finetune).

E2b: the seed-0 group-split YOLOv11s (ship-group-split-training) fine-tuned on
SeaShips as a single class "ship"; EfficientNet-B4 stays zero-shot. Evaluated on
the same 2,500-label SeaShips sample as E2a / ship-cross-dataset-zero-shot.

Split: the 2,500 test label files are fixed first (random.seed(0) shuffle, as in
E2a); every image in a duplicate group (exact 16x16 dHash or Roboflow stem, the
group-split rule of the paper) that touches a test file is dropped; the remaining
groups are split 90/10 into train/val. Near-duplicate frames (dHash Hamming
distance) between test and train/val are reported, and the cascade is also
scored on the test objects whose image has no train/val neighbour within 10 bits.

Detector: object recall (IoU >= 0.5, one-to-one), class-agnostic AP@0.5 (COCO
101-point) on all objects; cascade: predicted crop (+8% margin) -> EfficientNet-B4,
accuracy and macro-F1 over the shared classes (missed object = wrong), COCO size
bins, EfficientNet on predicted vs GT crop, FP32 batch-1 latency on the T4. The
zero-shot detector is re-scored in the same run for comparison.

Inputs: Seaships7k, notebook output ship-group-split-training.

    python notebooks/build_seaships_finetune.py
"""
import json
from pathlib import Path

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("# E2b — YOLOv11s fine-tuned on SeaShips (single class) → zero-shot EfficientNet-B4\n"
   "Seed-0 group-split checkpoints from `ship-group-split-training`. "
   "Results are written to `seaships_finetune_results.json` after every block.")

code("%pip install -q ultralytics timm")

code(r'''import time, random, json, re, collections, os, glob, math, shutil
T_START = time.time()
from pathlib import Path
import numpy as np, yaml, torch, torch.nn as nn, timm, pandas as pd
from PIL import Image
import torchvision.transforms as T
from torchvision.ops import nms, box_iou
from ultralytics import YOLO
from sklearn.metrics import f1_score
DEV = "cuda" if torch.cuda.is_available() else "cpu"
W = Path("/kaggle/working")
def find(pat): return sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True))
CLASS_NAMES = ["Aircraft Carrier","Bulkers","Car Carrier","Container Ship","Cruise","DDG","Recreational","Sailboat","Submarine","Tug"]
RES_PATH = W / "seaships_finetune_results.json"
RESULTS = {"_meta": {"checkpoints": "ship-group-split-training seed 0 (YOLO start point) / 42 (EfficientNet, zero-shot)",
                     "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu"}}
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
tf = T.Compose([T.Resize((380, 380)), T.ToTensor(), T.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])])

@torch.no_grad()
def eff_softmax(pils, bs=32):
    out = []
    for i in range(0, len(pils), bs):
        x = torch.stack([tf(p.convert("RGB")) for p in pils[i:i+bs]]).to(DEV)
        out.append(torch.softmax(eff(x), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASS_NAMES)))
print(f"setup {time.time()-T_START:.0f} s")''')

md("## SeaShips sample (identical to E2a) and the duplicate-group-aware train/val split")

code(r'''def norm(s): return str(s).lower().replace('-',' ').replace('_',' ').strip()
random.seed(0)   # same sample as ship-cross-dataset-zero-shot and E2a
dy = [y for y in find('data.yaml') if 'seaships' in y.lower()][0]; names = yaml.safe_load(open(dy))['names']
if isinstance(names, dict): names = [names[k] for k in sorted(names)]
smap = {'bulk cargo carrier':'Bulk','ore carrier':'Bulk','general cargo ship':'Bulk','container ship':'Container','passenger ship':'Passenger','fishing boat':'Fishing'}
root = os.path.dirname(dy); ALL = sorted(glob.glob(root+'/**/labels/*.txt', recursive=True))
labels = list(ALL); random.shuffle(labels); TEST = labels[:2500]
assert len(ALL) == 6979, len(ALL)
def img_of(lb):
    im = glob.glob(os.path.join(os.path.dirname(os.path.dirname(lb)), 'images', os.path.splitext(os.path.basename(lb))[0]+'.*'))
    return im[0] if im else None
IMG = {lb: img_of(lb) for lb in ALL}; ALL = [lb for lb in ALL if IMG[lb]]
items = []   # (img_path, coarse_gt, xyxyn) over the test sample
for lb in TEST:
    if not IMG.get(lb): continue
    for line in open(lb):
        t = line.split()
        if len(t) < 5: continue
        c = smap.get(norm(names[int(t[0])]))
        if c is None: continue
        cx, cy, w_, h_ = map(float, t[1:5]); items.append((IMG[lb], c, [cx-w_/2, cy-h_/2, cx+w_/2, cy+h_/2]))
SHARED = ['Bulk', 'Container', 'Passenger']; O2C = {'Bulkers':'Bulk', 'Container Ship':'Container', 'Cruise':'Passenger'}
idx = [i for i, it in enumerate(items) if it[1] in SHARED]
print('test objects', len(items), 'shared', len(idx), collections.Counter(i[1] for i in items))
assert len(idx) == 2483, "SeaShips sample differs from E2a (2,483 shared objects)"

# duplicate groups over all 6,979 files: exact 16x16 dHash or Roboflow stem (paper's group-split rule)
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
HASH = {}
for lb in ALL:
    HASH[lb] = dhash(IMG[lb]); union(('l', lb), ('s', stem_key(os.path.basename(IMG[lb])))); union(('l', lb), ('h', HASH[lb]))
groups = collections.defaultdict(list)
for lb in ALL: groups[ufind(('l', lb))].append(lb)
TESTSET = set(TEST)
test_groups = [g for g in groups.values() if any(lb in TESTSET for lb in g)]
pool_groups = [g for g in groups.values() if not any(lb in TESTSET for lb in g)]
dropped = sum(len(g) for g in test_groups) - sum(lb in TESTSET for g in test_groups for lb in g)
rng = random.Random(0); rng.shuffle(pool_groups); n_pool = sum(len(g) for g in pool_groups)
TRAIN, VAL, acc = [], [], 0
for g in pool_groups:
    (TRAIN if acc < 0.9 * n_pool else VAL).extend(g); acc += len(g)
assert not (set(TRAIN) | set(VAL)) & TESTSET
# near-duplicate check: min dHash Hamming distance from each test image to train+val
def bits(lbs): return np.unpackbits(np.frombuffer(b''.join(HASH[lb] for lb in lbs), np.uint8).reshape(len(lbs), -1), axis=1).astype(np.float32) * 2 - 1
Bt, Bp = torch.tensor(bits(TEST)).to(DEV), torch.tensor(bits(TRAIN + VAL)).to(DEV)
nb = Bt.shape[1]
minham = torch.cat([((nb - Bt[i:i+512] @ Bp.T) / 2).min(1).values for i in range(0, len(TEST), 512)]).cpu().numpy()
MINHAM = {IMG[lb]: float(h) for lb, h in zip(TEST, minham)}
SPLIT = {"rule": "test = the 2,500-label E2a sample; duplicate groups (exact 16x16 dHash or Roboflow stem, union-find over all 6,979 files) touching a test file are dropped; remaining groups shuffled (random.Random(0)) and split 90/10 train/val by image count",
         "n_files_total": len(ALL), "n_groups": len(groups), "test": len(TEST), "train": len(TRAIN), "val": len(VAL),
         "dropped_group_mates_of_test": dropped,
         "source_dirs": {k: dict(collections.Counter(lb.split('/')[-3] for lb in v)) for k, v in (("train", TRAIN), ("val", VAL), ("test", TEST))},
         "test_min_dhash_hamming_to_trainval": {"pct10_25_50_75_90": [round(float(x), 1) for x in np.percentile(minham, [10,25,50,75,90])],
                                                 **{f"share_le_{t}": round(float((minham <= t).mean()), 4) for t in (2, 5, 10, 20)}, "bits": int(nb)}}
RESULTS["split"] = SPLIT; save(); print(json.dumps(SPLIT, indent=1))''')

code(r'''DS = W / 'seaships_ship1'
def write(split, lbs):
    (DS/split/'images').mkdir(parents=True, exist_ok=True); (DS/split/'labels').mkdir(parents=True, exist_ok=True)
    for lb in lbs:
        im = IMG[lb]; stem = lb.split('/')[-3] + '__' + Path(im).stem
        shutil.copy(im, DS/split/'images'/(stem + Path(im).suffix))
        lines = ['0 ' + ' '.join(t.split()[1:5]) for t in open(lb) if len(t.split()) >= 5]   # every class (incl. fishing boat) -> ship
        (DS/split/'labels'/(stem + '.txt')).write_text('\n'.join(lines) + ('\n' if lines else ''))
for s, v in (("train", TRAIN), ("val", VAL), ("test", TEST)): write(s, v)
DY = W / 'seaships_ship1.yaml'
yaml.safe_dump({'path': str(DS), 'train': 'train/images', 'val': 'val/images', 'test': 'test/images', 'names': {0: 'ship'}}, open(DY, 'w'))
print(open(DY).read(), f"dataset {time.time()-T_START:.0f} s")''')

md("## Fine-tune YOLOv11s (single class, 640 px, ≤50 epochs, early stopping)")

code(r'''T_TR = time.time()
model = YOLO(YOLO_PT)
TRAIN_ARGS = dict(data=str(DY), epochs=50, patience=10, imgsz=640, batch=16, device=0, seed=0, deterministic=True, workers=4,
                  single_cls=True, project=str(W/'runs'), name='e2b', exist_ok=True, plots=False, verbose=False)
model.train(**TRAIN_ARGS)
FT_PT = W/'runs'/'e2b'/'weights'/'best.pt'; shutil.copy(FT_PT, W/'yolov11s_seaships_ship1_best.pt')
RESULTS["E2b_training"] = {"train_minutes": round((time.time()-T_TR)/60, 1)}
try:
    rc = pd.read_csv(W/'runs'/'e2b'/'results.csv'); rc.columns = [c.strip() for c in rc.columns]
    bi = int(rc['metrics/mAP50(B)'].idxmax())
    RESULTS["E2b_training"] = {"args": {k: v for k, v in TRAIN_ARGS.items() if k not in ('data', 'project', 'name', 'exist_ok', 'plots', 'verbose')},
                               "start_checkpoint": "yolov11s_group seed-0 best.pt (10 classes; detection head class branch re-initialised for nc=1)",
                               "epochs_run": int(len(rc)), "best_epoch_by_val_mAP50": int(rc.loc[bi, 'epoch']),
                               "val_at_best": {"mAP50": round(float(rc.loc[bi, 'metrics/mAP50(B)']), 4), "mAP50_95": round(float(rc.loc[bi, 'metrics/mAP50-95(B)']), 4),
                                               "precision": round(float(rc.loc[bi, 'metrics/precision(B)']), 4), "recall": round(float(rc.loc[bi, 'metrics/recall(B)']), 4)},
                               "train_minutes": round((time.time()-T_TR)/60, 1)}
except Exception as e: print('results.csv parse failed:', repr(e)[:200])
save(); print(json.dumps(RESULTS["E2b_training"], indent=1))''')

md("## Detector and cascade on the SeaShips test sample (fine-tuned vs zero-shot detector)")

code(r'''uniq = sorted(set(IMG[lb] for lb in TEST)); SIZE = {p: Image.open(p).size for p in uniq}
GT_ALL = collections.defaultdict(list)   # every labelled object (incl. fishing boat) for AP / box precision
for lb in TEST:
    Wd, Hd = SIZE[IMG[lb]]
    for line in open(lb):
        t = line.split()
        if len(t) >= 5:
            cx, cy, w_, h_ = map(float, t[1:5]); GT_ALL[IMG[lb]].append([(cx-w_/2)*Wd, (cy-h_/2)*Hd, (cx+w_/2)*Wd, (cy+h_/2)*Hd])
def area_px(p, b): Wd, Hd = SIZE[p]; return (b[2]-b[0]) * Wd * (b[3]-b[1]) * Hd
def size_bin(a): return 'small' if a < 32**2 else ('medium' if a < 96**2 else 'large')
BIN = [size_bin(area_px(p, b)) for p, _, b in items]
STRICT = [MINHAM[p] > 10 for p, _, _ in items]
def crop(p, b, m=0.08, im=None):
    im = im if im is not None else Image.open(p).convert('RGB'); Wd, Hd = im.size
    return im.crop((max(0,(b[0]-m*(b[2]-b[0]))*Wd), max(0,(b[1]-m*(b[3]-b[1]))*Hd), min(Wd,(b[2]+m*(b[2]-b[0]))*Wd), min(Hd,(b[3]+m*(b[3]-b[1]))*Hd)))
def to_coarse(probs): return [O2C.get(CLASS_NAMES[i], 'OOT') for i in probs.argmax(1)]
gt_crop_pred = to_coarse(eff_softmax([crop(p, b) for p, _, b in items]))
gt_crop_ok = [gt_crop_pred[i] == items[i][1] for i in idx]
GT_CROP = {"acc": round(float(np.mean(gt_crop_ok)), 4), "wilson95": wilson(sum(gt_crop_ok), len(idx)),
           "macro_f1": round(float(f1_score([items[i][1] for i in idx], [gt_crop_pred[i] for i in idx], labels=SHARED, average='macro', zero_division=0)), 4),
           "acc_by_size": {s: round(float(np.mean([gt_crop_pred[i] == items[i][1] for i in idx if BIN[i] == s])), 4) for s in ('small','medium','large') if any(BIN[i] == s for i in idx)}}
print('GT crop', GT_CROP, '(E2a 0.3677)')

def agnostic(bx, sc, iou=0.5):
    if len(sc) == 0: return np.zeros((0, 4)), np.zeros(0)
    b = torch.tensor(bx, dtype=torch.float32); s = torch.tensor(sc, dtype=torch.float32)
    k = nms(b, s, iou).numpy(); return b.numpy()[k], s.numpy()[k]
def boxes(m, conf=0.001, bs=32):
    """class-aware predict, then class-agnostic NMS IoU 0.5 (E2a protocol); px xyxy per image."""
    out = {}
    for i in range(0, len(uniq), bs):
        for p, r in zip(uniq[i:i+bs], m.predict(uniq[i:i+bs], imgsz=640, conf=conf, max_det=300, verbose=False, device=0 if DEV == 'cuda' else 'cpu')):
            out[p] = agnostic(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
    return out

def ap50(bb):
    """class-agnostic AP@0.5 over all labelled objects, COCO 101-point interpolation."""
    dets = sorted(((s, p, k) for p in uniq for k, s in enumerate(bb[p][1])), key=lambda x: -x[0])
    used = {p: np.zeros(len(GT_ALL[p]), bool) for p in uniq}
    ious = {p: (box_iou(torch.tensor(bb[p][0], dtype=torch.float32), torch.tensor(GT_ALL[p], dtype=torch.float32)).numpy() if len(bb[p][0]) and GT_ALL[p] else None) for p in uniq}
    tp = np.zeros(len(dets))
    for j, (s, p, k) in enumerate(dets):
        M = ious[p]
        if M is None: continue
        cand = np.where(~used[p] & (M[k] >= 0.5))[0]
        if len(cand): g = cand[M[k][cand].argmax()]; used[p][g] = True; tp[j] = 1
    n_gt = sum(len(v) for v in GT_ALL.values()); ctp = np.cumsum(tp); rec = ctp / n_gt; prec = ctp / np.arange(1, len(dets)+1)
    prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    ap = np.mean([prec[rec >= t].max() if (rec >= t).any() else 0.0 for t in np.linspace(0, 1, 101)])
    return round(float(ap), 4), n_gt

def match(bb, min_conf):
    res = [None] * len(items); by_img = collections.defaultdict(list)
    for i, (p, _, _) in enumerate(items): by_img[p].append(i)
    best_iou = np.zeros(len(items))
    for p, ids in by_img.items():
        bx, sc = bb[p]; bx = bx[sc >= min_conf]
        if len(bx) == 0: continue
        Wd, Hd = SIZE[p]; g = torch.tensor([[items[i][2][0]*Wd, items[i][2][1]*Hd, items[i][2][2]*Wd, items[i][2][3]*Hd] for i in ids], dtype=torch.float32)
        M = box_iou(g, torch.tensor(bx, dtype=torch.float32)).numpy(); best_iou[ids] = M.max(1)
        used_g, used_p = set(), set()
        for a, b in sorted(((a, b) for a in range(M.shape[0]) for b in range(M.shape[1]) if M[a, b] >= 0.5), key=lambda ab: -M[ab]):
            if a in used_g or b in used_p: continue
            used_g.add(a); used_p.add(b); res[ids[a]] = bx[b]
    return res, best_iou

def box_precision(bb, min_conf):
    tp = n = 0
    for p in uniq:
        bx = bb[p][0][bb[p][1] >= min_conf]; n += len(bx)
        if len(bx) and GT_ALL[p]: tp += int((box_iou(torch.tensor(bx, dtype=torch.float32), torch.tensor(GT_ALL[p], dtype=torch.float32)).numpy().max(1) >= 0.5).sum())
    return n, (round(tp / n, 4) if n else None)

def score(bb, min_conf):
    m, best_iou = match(bb, min_conf)
    hit = [i for i in idx if m[i] is not None]
    crops = []
    for i in hit:
        p = items[i][0]; Wd, Hd = SIZE[p]; b = m[i]; crops.append(crop(p, [b[0]/Wd, b[1]/Hd, b[2]/Wd, b[3]/Hd]))
    pred = dict(zip(hit, to_coarse(eff_softmax(crops))))
    ok = {i: pred.get(i) == items[i][1] for i in idx}
    def by(sel):
        s = [i for i in idx if sel(i)]; h = [i for i in s if m[i] is not None]
        return {"n": len(s), "object_recall": round(len(h)/len(s), 4) if s else None,
                "effnet_acc_on_pred_crop": round(float(np.mean([ok[i] for i in h])), 4) if h else None,
                "effnet_acc_on_gt_crop_same_objects": round(float(np.mean([gt_crop_pred[i] == items[i][1] for i in h])), 4) if h else None,
                "end_to_end_acc": round(float(np.mean([ok[i] for i in s])), 4) if s else None,
                "end_to_end_wilson95": wilson(sum(ok[i] for i in s), len(s)) if s else None}
    all_hit = sum(m[i] is not None for i in range(len(items)))
    n_pred, prec = box_precision(bb, min_conf)
    return {"min_conf": min_conf, "n_pred_boxes": n_pred, "box_precision_iou0.5_any_object": prec, **by(lambda i: True),
            "object_recall_wilson95": wilson(len(hit), len(idx)),
            "end_to_end_macro_f1": round(float(f1_score([items[i][1] for i in idx], [pred.get(i, 'MISS') for i in idx], labels=SHARED, average='macro', zero_division=0)), 4),
            "object_recall_all_classes_incl_fishing": round(all_hit / len(items), 4),
            "best_iou_pct10_25_50_75_90_shared": [round(float(x), 4) for x in np.percentile(best_iou[idx], [10, 25, 50, 75, 90])],
            "by_size": {s: by(lambda i, s=s: BIN[i] == s) for s in ('small', 'medium', 'large')},
            "by_class": {c: by(lambda i, c=c: items[i][1] == c) for c in SHARED},
            "no_near_duplicate_in_trainval_hamming_gt10": by(lambda i: STRICT[i])}

E2B = {"protocol": ("640 px; class-aware predict then class-agnostic NMS IoU 0.5; GT matched one-to-one greedily at IoU >= 0.5; matched predicted box cropped with 8% margin "
                    "-> EfficientNet-B4 (zero-shot) -> Bulkers->Bulk, Container Ship->Container, Cruise->Passenger, other classes wrong; end-to-end over the 2,483 shared-class "
                    "objects, missed object = wrong; macro-F1 over Bulk/Container/Passenger; AP@0.5 class-agnostic over all labelled objects incl. fishing boat; COCO bins on GT px area"),
       "gt_crop_effnet": GT_CROP, "detectors": {}}
RESULTS["E2b_seaships_cascade"] = E2B
for name, pt in (("finetuned_ship1", str(FT_PT)), ("zero_shot_rerun", YOLO_PT)):
    m = YOLO(pt); bb = boxes(m); ap, n_gt = ap50(bb)
    E2B["detectors"][name] = {"weights": Path(pt).parent.parent.name + "/weights/best.pt", "ap50_all_objects": ap, "n_gt_all_objects": n_gt,
                              "configs": {f"conf{c}": score(bb, c) for c in (0.25, 0.05, 0.5)}}
    save(); d = E2B["detectors"][name]
    print(name, 'AP50', ap, {k: {kk: v[kk] for kk in ('object_recall', 'end_to_end_acc', 'end_to_end_macro_f1', 'effnet_acc_on_pred_crop', 'effnet_acc_on_gt_crop_same_objects')} for k, v in d["configs"].items()}, flush=True)
try:   # ultralytics validator as a cross-check of the AP
    v = YOLO(str(FT_PT)).val(data=str(DY), split='test', imgsz=640, batch=16, device=0, plots=False, verbose=False)
    E2B["detectors"]["finetuned_ship1"]["ultralytics_val_test"] = {"mAP50": round(float(v.box.map50), 4), "mAP50_95": round(float(v.box.map), 4),
                                                                    "precision": round(float(v.box.mp), 4), "recall": round(float(v.box.mr), 4)}
except Exception as e: print('ultralytics val skipped:', repr(e)[:200])
save(); print(f"eval {time.time()-T_START:.0f} s")''')

md("## End-to-end latency (FP32, batch 1, T4)")

code(r'''@torch.no_grad()
def cascade_once(m, p):
    sync = torch.cuda.synchronize if DEV == 'cuda' else (lambda: None)
    t0 = time.perf_counter(); im = Image.open(p).convert('RGB')
    t1 = time.perf_counter(); r = m.predict(im, imgsz=640, conf=0.25, half=False, verbose=False, device=0 if DEV == 'cuda' else 'cpu')[0]
    bx, sc = agnostic(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()); sync()
    t2 = time.perf_counter(); Wd, Hd = im.size
    crops = [crop(p, [b[0]/Wd, b[1]/Hd, b[2]/Wd, b[3]/Hd], im=im) for b in bx]
    if crops: eff(torch.stack([tf(c) for c in crops]).to(DEV)).argmax(1).cpu()
    sync(); t3 = time.perf_counter()
    return (t1-t0)*1e3, (t2-t1)*1e3, (t3-t2)*1e3, len(crops)
m = YOLO(str(FT_PT)); lat_imgs = uniq[:320]
for p in lat_imgs[:20]: cascade_once(m, p)   # warm-up
L = np.array([cascade_once(m, p) for p in lat_imgs[20:]])
tot = L[:, :3].sum(1)
q = lambda a: {"mean": round(float(a.mean()), 2), "median": round(float(np.median(a)), 2), "p90": round(float(np.percentile(a, 90)), 2)}
E2B["latency_ms"] = {"setup": "FP32, batch 1 (one image; its crops in one EfficientNet batch), conf 0.25, 300 timed images after 20 warm-up, CUDA-synchronised",
                     "device": RESULTS["_meta"]["gpu"], "decode": q(L[:, 0]), "detector_incl_pre_post": q(L[:, 1]), "crop_and_classifier": q(L[:, 2]),
                     "end_to_end": q(tot), "end_to_end_excl_decode": q(L[:, 1] + L[:, 2]), "crops_per_image_mean": round(float(L[:, 3].mean()), 2)}
RESULTS["_meta"]["runtime_min"] = round((time.time()-T_START)/60, 1); save()
print(json.dumps(E2B["latency_ms"], indent=1))''')

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("seaships_finetune.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out)
