"""Build notebooks/seaships_baseline.ipynb (Kaggle: ship-seaships-baseline) and
notebooks/seaships_e2c.ipynb (Kaggle: ship-seaships-cascade-vs-detector).

Both use the E2b SeaShips split (test = the 2,500-label E2a sample, duplicate
groups disjoint; train 4,030 / val 447), re-derived with the same code and checked
against the E2b dataset copy. Label-efficiency subsets: 10% and 25% of the train
images (random.Random(1), nested), shared by both notebooks.

baseline_B: YOLOv11s fine-tuned directly on the six SeaShips types (ore carrier,
bulk cargo carrier, general cargo ship, container ship, fishing boat, passenger
ship), from COCO (yolo11s.pt) and from the seed-0 group-split checkpoint; 640 px,
<=50 epochs, patience 10. The start with the higher val mAP50-95 on 100% is also
trained on 25% and 10%.

E2c: EfficientNet-B4 from the Ships group-split checkpoint (seed 42), new 6-class
output layer, fine-tuned on SeaShips GT crops (+8% margin), best epoch by val
macro-F1; cascade = E2b ship-only YOLOv11s -> this EfficientNet. Also on 25%/10%
of the train images (detector unchanged: it needs boxes only).

Evaluation (same for both): conf 0.25, class-agnostic NMS IoU 0.5, GT matched
one-to-one at IoU >= 0.5, missed object = wrong; per-object accuracy and macro-F1
over the six types (Wilson 95%), per-class recall, COCO size bins, clean subset
(test image's min dHash Hamming to train+val > 10), class-aware mAP@0.5 and
mAP@0.5:0.95 (COCO 101-point), FP32 batch-1 latency. Per-object predictions go to
per_object_*.json for the McNemar test (computed after both runs).

    python notebooks/build_seaships_baseline_e2c.py
"""
import json
from pathlib import Path


def nb(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


SETUP = r'''import time, random, json, re, collections, os, glob, math, shutil
T_START = time.time()
from pathlib import Path
import numpy as np, yaml, torch, torch.nn as nn, pandas as pd
from PIL import Image
from torchvision.ops import nms, box_iou
from ultralytics import YOLO
from sklearn.metrics import f1_score, confusion_matrix
DEV = "cuda"
W = Path("/kaggle/working")
def find(pat): return sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True))
RES_PATH, PER_PATH = W / "__RES__", W / "__PER__"
RESULTS = {"_meta": {"gpu": torch.cuda.get_device_name(0)}}
def save(): json.dump(RESULTS, open(RES_PATH, "w"), indent=2)
def r4(x): return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)
def wilson(k, n, z=1.96):
    if n == 0: return None
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]
SS6 = ['ore carrier', 'bulk cargo carrier', 'general cargo ship', 'container ship', 'fishing boat', 'passenger ship']'''

SPLIT = r'''def norm(s): return str(s).lower().replace('-',' ').replace('_',' ').strip()
random.seed(0)   # same sample as ship-cross-dataset-zero-shot, E2a and E2b
dy = [y for y in find('data.yaml') if 'seaships' in y.lower()][0]; names = yaml.safe_load(open(dy))['names']
if isinstance(names, dict): names = [names[k] for k in sorted(names)]
YI2C = {i: SS6.index(norm(n)) for i, n in enumerate(names)}
assert sorted(YI2C.values()) == list(range(6)), names
root = os.path.dirname(dy); ALL = sorted(glob.glob(root+'/**/labels/*.txt', recursive=True))
labels = list(ALL); random.shuffle(labels); TEST = labels[:2500]
assert len(ALL) == 6979, len(ALL)
def img_of(lb):
    im = glob.glob(os.path.join(os.path.dirname(os.path.dirname(lb)), 'images', os.path.splitext(os.path.basename(lb))[0]+'.*'))
    return im[0] if im else None
IMG = {lb: img_of(lb) for lb in ALL}; ALL = [lb for lb in ALL if IMG[lb]]
def objects(lb):   # [(class 0..5, xyxyn, line index)]
    out = []
    for j, line in enumerate(open(lb)):
        t = line.split()
        if len(t) < 5: continue
        cx, cy, w_, h_ = map(float, t[1:5]); out.append((YI2C[int(t[0])], [cx-w_/2, cy-h_/2, cx+w_/2, cy+h_/2], j))
    return out
items = [(IMG[lb], c, b, os.path.basename(IMG[lb]) + '#' + str(j)) for lb in TEST if IMG.get(lb) for c, b, j in objects(lb)]
print('test objects', len(items), collections.Counter(SS6[i[1]] for i in items))
assert len(items) == 3230, "SeaShips sample differs from E2a/E2b (3,230 objects)"

# duplicate groups over all 6,979 files: exact 16x16 dHash or Roboflow stem (identical to E2b)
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
pool_groups = [g for g in groups.values() if not any(lb in TESTSET for lb in g)]
rng = random.Random(0); rng.shuffle(pool_groups); n_pool = sum(len(g) for g in pool_groups)
TRAIN, VAL, acc = [], [], 0
for g in pool_groups:
    (TRAIN if acc < 0.9 * n_pool else VAL).extend(g); acc += len(g)
assert not (set(TRAIN) | set(VAL)) & TESTSET
assert (len(TRAIN), len(VAL)) == (4030, 447), (len(TRAIN), len(VAL))
def e2b_stem(lb): return lb.split('/')[-3] + '__' + Path(IMG[lb]).stem
E2B_CHECK = {}
for split, lbs in (("train", TRAIN), ("val", VAL), ("test", TEST)):
    d = glob.glob(f'/kaggle/input/**/seaships_ship1/{split}/images', recursive=True)
    if d:
        assert {Path(x).stem for x in os.listdir(d[0])} == {e2b_stem(lb) for lb in lbs}, f"{split} differs from E2b"
        E2B_CHECK[split] = "identical to E2b"
print('E2b split check', E2B_CHECK or 'E2b dataset copy not mounted')
perm = list(TRAIN); random.Random(1).shuffle(perm)
SUBSETS = {100: list(TRAIN), 25: perm[:round(0.25 * len(perm))], 10: perm[:round(0.10 * len(perm))]}
def bits(lbs): return np.unpackbits(np.frombuffer(b''.join(HASH[lb] for lb in lbs), np.uint8).reshape(len(lbs), -1), axis=1).astype(np.float32) * 2 - 1
Bt, Bp = torch.tensor(bits(TEST)).to(DEV), torch.tensor(bits(TRAIN + VAL)).to(DEV)
nb_ = Bt.shape[1]
minham = torch.cat([((nb_ - Bt[i:i+512] @ Bp.T) / 2).min(1).values for i in range(0, len(TEST), 512)]).cpu().numpy()
MINHAM = {IMG[lb]: float(h) for lb, h in zip(TEST, minham)}
RESULTS["split"] = {"rule": "E2b split (same code); subsets = first 10% / 25% of the train images after random.Random(1) shuffle (nested)",
                    "e2b_check": E2B_CHECK, "test": len(TEST), "train": len(TRAIN), "val": len(VAL),
                    "subset_images": {k: len(v) for k, v in SUBSETS.items()},
                    "subset_objects": {k: dict(collections.Counter(SS6[c] for lb in v for c, _, _ in objects(lb))) for k, v in SUBSETS.items()},
                    "val_objects": dict(collections.Counter(SS6[c] for lb in VAL for c, _, _ in objects(lb))),
                    "test_objects": dict(collections.Counter(SS6[i[1]] for i in items)),
                    "test_share_min_dhash_hamming_le10": round(float((minham <= 10).mean()), 4)}
save(); print(json.dumps(RESULTS["split"], indent=1))'''

EVAL = r'''uniq = sorted(set(IMG[lb] for lb in TEST if IMG.get(lb))); SIZE = {p: Image.open(p).size for p in uniq}
def px(p, b): Wd, Hd = SIZE[p]; return [b[0]*Wd, b[1]*Hd, b[2]*Wd, b[3]*Hd]
GT_ALL = collections.defaultdict(list); OBJ_OF = collections.defaultdict(list)
for i, (p, c, b, _) in enumerate(items): GT_ALL[p].append((px(p, b), c)); OBJ_OF[p].append(i)
Y = np.array([it[1] for it in items])
def size_bin(a): return 'small' if a < 32**2 else ('medium' if a < 96**2 else 'large')
BIN = [size_bin((px(p, b)[2]-px(p, b)[0]) * (px(p, b)[3]-px(p, b)[1])) for p, _, b, _ in items]
STRICT = [MINHAM[p] > 10 for p, _, _, _ in items]
PER = {"keys": [it[3] for it in items], "gt": Y.tolist(), "size": BIN, "clean_hamming_gt10": STRICT, "pred": {}}
def save_per(): json.dump(PER, open(PER_PATH, "w"))
print('size bins', collections.Counter(BIN), 'clean', sum(STRICT))

def crop(p, b, m=0.08, im=None):
    im = im if im is not None else Image.open(p).convert('RGB'); Wd, Hd = im.size
    return im.crop((max(0,(b[0]-m*(b[2]-b[0]))*Wd), max(0,(b[1]-m*(b[3]-b[1]))*Hd), min(Wd,(b[2]+m*(b[2]-b[0]))*Wd), min(Hd,(b[3]+m*(b[3]-b[1]))*Hd)))
def agnostic(bx, sc, cl, iou=0.5):
    if len(sc) == 0: return bx, sc, cl
    k = nms(torch.tensor(bx, dtype=torch.float32), torch.tensor(sc, dtype=torch.float32), iou).numpy(); return bx[k], sc[k], cl[k]
def predict_raw(m, conf=0.001, max_det=100, bs=32):
    """class-aware predictions, px xyxy per image (COCO-style max 100 detections)."""
    out = {}
    for i in range(0, len(uniq), bs):
        for p, r in zip(uniq[i:i+bs], m.predict(uniq[i:i+bs], imgsz=640, conf=conf, max_det=max_det, verbose=False, device=0)):
            out[p] = (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int))
    return out
def match(dets, min_conf):
    """one-to-one greedy match (IoU >= 0.5, class-agnostic) of every test object; -1 = missed. dets: agnostic-NMS'd boxes per image."""
    res = np.full(len(items), -1)
    for p, ids in OBJ_OF.items():
        bx, sc, _ = dets[p]; keep = np.where(sc >= min_conf)[0]
        if len(keep) == 0: continue
        M = box_iou(torch.tensor([GT_ALL[p][k][0] for k in range(len(ids))], dtype=torch.float32), torch.tensor(bx[keep], dtype=torch.float32)).numpy()
        ug, up = set(), set()
        for a, b in sorted(((a, b) for a in range(M.shape[0]) for b in range(M.shape[1]) if M[a, b] >= 0.5), key=lambda ab: -M[ab]):
            if a in ug or b in up: continue
            ug.add(a); up.add(b); res[ids[a]] = keep[b]
    return res

def per_object(pred, matched=None):
    """pred: class 0..5 per test object, -1 = missed (counts as wrong)."""
    pred = np.asarray(pred); ok = pred == Y
    def acc(s):
        s = np.asarray(s); n = int(s.sum()); k = int(ok[s].sum())
        return {"n": n, "acc": r4(k / n) if n else None, "wilson95": wilson(k, n)}
    def mf1(s): return r4(f1_score(Y[s], pred[s], labels=sorted(set(Y[s])), average='macro', zero_division=0)) if s.any() else None
    allm = np.ones(len(Y), bool); clean = np.array(STRICT)
    out = {**acc(allm), "macro_f1": mf1(allm),
           "per_class_recall": {SS6[c]: acc(Y == c) for c in range(6)},
           "per_class_f1": dict(zip(SS6, [r4(x) for x in f1_score(Y, pred, labels=list(range(6)), average=None, zero_division=0)])),
           "by_size": {s: {**acc(np.array(BIN) == s), "macro_f1": mf1(np.array(BIN) == s)} for s in ('small', 'medium', 'large')},
           "clean_hamming_gt10": {**acc(clean), "macro_f1": mf1(clean)},
           "confusion_rows_gt_cols_pred_last_missed": confusion_matrix(Y, np.where(pred < 0, 6, pred), labels=list(range(7)))[:6].tolist()}
    if matched is not None:
        h = np.asarray(matched) >= 0
        out["object_recall"] = r4(h.mean()); out["object_recall_wilson95"] = wilson(int(h.sum()), len(h))
        out["object_recall_by_class"] = {SS6[c]: r4(h[Y == c].mean()) for c in range(6)}
        out["object_recall_by_size"] = {s: r4(h[np.array(BIN) == s].mean()) for s in ('small', 'medium', 'large')}
        out["acc_given_detected"] = r4(ok[h].mean()) if h.any() else None
    return out

THR = np.round(np.linspace(0.5, 0.95, 10), 2); RPTS = np.linspace(0, 1, 101)
def coco_map(dets):
    """class-aware AP per SeaShips type, COCO 101-point, IoU 0.50:0.95; dets[p] = (boxes px, scores, classes)."""
    ap = np.full((6, len(THR)), np.nan)
    for c in range(6):
        recs, npos, M = [], 0, {}
        for p in uniq:
            g = [b for b, k in GT_ALL[p] if k == c]; npos += len(g)
            bx, sc, cl = dets[p]; sel = np.where(cl == c)[0]
            if not len(sel): continue
            M[p] = box_iou(torch.tensor(bx[sel], dtype=torch.float32), torch.tensor(g, dtype=torch.float32).view(-1, 4)).numpy()
            recs += [(float(sc[j]), p, k) for k, j in enumerate(sel)]
        if npos == 0: continue
        recs.sort(key=lambda r: -r[0])
        for ti, t in enumerate(THR):
            used = {p: np.zeros(m.shape[1], bool) for p, m in M.items()}; tp = np.zeros(len(recs))
            for j, (_, p, k) in enumerate(recs):
                row = M[p][k]
                if row.size == 0: continue
                cand = np.where(~used[p] & (row >= t))[0]
                if len(cand): g = cand[row[cand].argmax()]; used[p][g] = True; tp[j] = 1
            if not len(recs): ap[c, ti] = 0.0; continue
            ctp = np.cumsum(tp); rec = ctp / npos; prec = np.maximum.accumulate((ctp / np.arange(1, len(recs)+1))[::-1])[::-1]
            q = np.searchsorted(rec, RPTS, side='left'); ap[c, ti] = float(np.mean([prec[i] if i < len(prec) else 0.0 for i in q]))
    return {"mAP50": r4(np.nanmean(ap[:, 0])), "mAP50_95": r4(np.nanmean(ap)),
            "AP50_per_class": {SS6[c]: r4(ap[c, 0]) for c in range(6)}, "AP50_95_per_class": {SS6[c]: r4(np.nanmean(ap[c])) for c in range(6)}}
def filt(dets, conf): return {p: tuple(a[d[1] >= conf] for a in d) for p, d in dets.items()}
q3 = lambda a: {"mean": round(float(np.mean(a)), 2), "median": round(float(np.median(a)), 2), "p90": round(float(np.percentile(a, 90)), 2)}
print(f"eval helpers ready {time.time()-T_START:.0f} s")'''

SAFE_EXIT = r'''RESULTS["_meta"]["runtime_min"] = round((time.time()-T_START)/60, 1); save(); save_per()
print(json.dumps({k: v for k, v in RESULTS.items() if k != "split"}, indent=1)[:6000])'''

# ---------------------------------------------------------------- baseline B
BASE = [
    md("# Baseline B — YOLOv11s fine-tuned directly on the six SeaShips types\n"
       "Same split as E2b. Starts: COCO `yolo11s.pt` and the seed-0 group-split checkpoint (`ship-group-split-training`). "
       "Results: `seaships_baseline_results.json`, per-object predictions: `per_object_baseline.json`."),
    code("%pip install -q ultralytics"),
    code(SETUP.replace("__RES__", "seaships_baseline_results.json").replace("__PER__", "per_object_baseline.json") + r'''
YOLO_GROUP = [p for p in find("best.pt") if "yolov11s_group" in p][0]
RESULTS["_meta"]["checkpoints"] = {"coco": "yolo11s.pt (ultralytics)", "group": "ship-group-split-training yolov11s_group seed-0 best.pt"}
print("YOLO group", YOLO_GROUP)'''),
    md("## Split (identical to E2b) and label-efficiency subsets"),
    code(SPLIT),
    code(r'''DS = W / 'seaships6'
for split, lbs in (("train", TRAIN), ("val", VAL), ("test", TEST)):
    (DS/split/'images').mkdir(parents=True, exist_ok=True); (DS/split/'labels').mkdir(parents=True, exist_ok=True)
    for lb in lbs:
        im = IMG[lb]; stem = e2b_stem(lb); shutil.copy(im, DS/split/'images'/(stem + Path(im).suffix))
        (DS/split/'labels'/(stem + '.txt')).write_text(''.join(f"{c} {' '.join(t.split()[1:5])}\n" for c, t in ((YI2C[int(t.split()[0])], t) for t in open(lb) if len(t.split()) >= 5)))
DYS = {}
for frac, lbs in SUBSETS.items():
    lst = W / f'train_{frac}.txt'; lst.write_text(''.join(str(DS/'train'/'images'/(e2b_stem(lb) + Path(IMG[lb]).suffix)) + '\n' for lb in lbs))
    DYS[frac] = W / f'seaships6_{frac}.yaml'
    yaml.safe_dump({'path': str(DS), 'train': str(lst), 'val': 'val/images', 'test': 'test/images', 'names': dict(enumerate(SS6))}, open(DYS[frac], 'w'))
print(open(DYS[100]).read(), f"dataset {time.time()-T_START:.0f} s")'''),
    md("## Evaluation helpers (shared with E2c)"),
    code(EVAL),
    md("## Train and evaluate"),
    code(r'''B = RESULTS["baseline_B"] = {
    "protocol": ("YOLOv11s 6-class, 640 px, <=50 epochs, patience 10, batch 16, seed 0; test: class-aware predict, conf 0.25, class-agnostic NMS IoU 0.5, "
                 "GT matched one-to-one at IoU >= 0.5, prediction = class of the matched box, missed object = wrong; per-object metrics over all 3,230 test objects "
                 "(6 types); mAP class-aware COCO 101-point, conf 0.001, max 100 det/image (also conf >= 0.05 for parity with the cascade)"),
    "runs": {}}
def train_yolo(start, frac, tag):
    t0 = time.time(); m = YOLO(start)
    args = dict(data=str(DYS[frac]), epochs=50, patience=10, imgsz=640, batch=16, device=0, seed=0, deterministic=True, workers=4,
                project=str(W/'runs'), name=tag, exist_ok=True, plots=False, verbose=False)
    m.train(**args)
    info = {"start": start if start == "yolo11s.pt" else "yolov11s_group seed-0 best.pt", "train_fraction": frac / 100,
            "train_images": len(SUBSETS[frac]), "train_minutes": round((time.time()-t0)/60, 1)}
    try:
        rc = pd.read_csv(W/'runs'/tag/'results.csv'); rc.columns = [c.strip() for c in rc.columns]
        bi = int((0.1 * rc['metrics/mAP50(B)'] + 0.9 * rc['metrics/mAP50-95(B)']).idxmax())   # ultralytics fitness
        info.update({"epochs_run": int(len(rc)), "best_epoch": int(rc.loc[bi, 'epoch']),
                     "val_at_best": {k: r4(rc.loc[bi, f'metrics/{k}(B)']) for k in ('mAP50', 'mAP50-95', 'precision', 'recall')}})
    except Exception as e: print('results.csv parse failed:', repr(e)[:200])
    pt = W/'runs'/tag/'weights'/'best.pt'; shutil.copy(pt, W/f'yolov11s_seaships6_{tag}.pt')
    return str(pt), info

def eval_baseline(pt, tag):
    m = YOLO(pt); raw = predict_raw(m); agn = {p: agnostic(*raw[p]) for p in uniq}; out = {}
    for c in (0.25, 0.05):
        mi = match(agn, c); pred = np.array([agn[items[i][0]][2][mi[i]] if mi[i] >= 0 else -1 for i in range(len(items))])
        out[f"conf{c}"] = {"n_pred_boxes": int(sum((agn[p][1] >= c).sum() for p in uniq)), **per_object(pred, mi)}
        if c == 0.25: PER["pred"][tag] = pred.tolist()
    out["map_conf0.001_maxdet100"] = coco_map(raw); out["map_conf0.05"] = coco_map(filt(raw, 0.05))
    try:
        v = m.val(data=str(DYS[100]), split='test', imgsz=640, batch=16, device=0, plots=False, verbose=False)
        out["ultralytics_val_test"] = {"mAP50": r4(v.box.map50), "mAP50_95": r4(v.box.map)}
    except Exception as e: print('ultralytics val skipped:', repr(e)[:200])
    return out

def run(start, frac, tag):
    pt, info = train_yolo(start, frac, tag)
    B["runs"][tag] = {"training": info, "weights": f"yolov11s_seaships6_{tag}.pt", **eval_baseline(pt, tag)}
    save(); save_per(); r = B["runs"][tag]
    print(tag, info.get("val_at_best"), "| test acc", r["conf0.25"]["acc"], "F1", r["conf0.25"]["macro_f1"], "mAP50", r["map_conf0.001_maxdet100"]["mAP50"],
          "mAP50-95", r["map_conf0.001_maxdet100"]["mAP50_95"], f"| {time.time()-T_START:.0f} s", flush=True)
    return pt

PT = {"coco": run("yolo11s.pt", 100, "coco_100"), "group": run(YOLO_GROUP, 100, "group_100")}'''),
    code(r'''fit = lambda t: B["runs"][t]["training"].get("val_at_best", {}).get("mAP50-95") or 0
BEST = max(("coco", "group"), key=lambda s: fit(f"{s}_100"))
B["selected_start"] = {"start": BEST, "rule": "higher val mAP50-95 on 100% train", "val_mAP50_95": {s: fit(f"{s}_100") for s in ("coco", "group")}}
START = "yolo11s.pt" if BEST == "coco" else YOLO_GROUP
for frac in (25, 10): run(START, frac, f"{BEST}_{frac}")
B["main"] = f"{BEST}_100"; save()'''),
    md("## Latency (FP32, batch 1, T4)"),
    code(r'''def base_once(m, p):
    t0 = time.perf_counter(); im = Image.open(p).convert('RGB')
    t1 = time.perf_counter(); r = m.predict(im, imgsz=640, conf=0.25, half=False, verbose=False, device=0)[0]
    agnostic(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()); torch.cuda.synchronize()
    t2 = time.perf_counter(); return (t1-t0)*1e3, (t2-t1)*1e3
m = YOLO(PT[BEST]); lat_imgs = uniq[:320]
for p in lat_imgs[:20]: base_once(m, p)
L = np.array([base_once(m, p) for p in lat_imgs[20:]])
B["latency_ms"] = {"setup": "FP32, batch 1, conf 0.25, 300 timed images after 20 warm-up, CUDA-synchronised", "model": B["main"],
                   "decode": q3(L[:, 0]), "detector_incl_pre_post": q3(L[:, 1]), "end_to_end": q3(L.sum(1)), "end_to_end_excl_decode": q3(L[:, 1])}'''),
    code(SAFE_EXIT),
]

# ---------------------------------------------------------------- E2c
E2C = [
    md("# E2c — E2b ship-only YOLOv11s → EfficientNet-B4 fine-tuned on SeaShips crops (six types)\n"
       "EfficientNet starts from the Ships group-split checkpoint (seed 42, `ship-group-split-training`); detector = E2b `ship-seaships-finetune`. "
       "Results: `seaships_e2c_results.json`, per-object predictions: `per_object_e2c.json`."),
    code("%pip install -q ultralytics timm"),
    code(SETUP.replace("__RES__", "seaships_e2c_results.json").replace("__PER__", "per_object_e2c.json") + r'''
import timm, torchvision.transforms.v2 as v2
from torch.utils.data import Dataset, DataLoader
class EfficientNetB4Ship(nn.Module):
    def __init__(self, num_classes=10, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b4", pretrained=False, num_classes=0, global_pool="")
        n = self.backbone.num_features; self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n,512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(512,num_classes))
    def forward(self, x): return self.head(self.pool(self.backbone.forward_features(x)))
EFF_PTH = find("best_efficientnet_b4_group.pth")[0]
DET_PT = (find("yolov11s_seaships_ship1_best.pt") or [p for p in find("best.pt") if "/e2b/" in p])[0]
RESULTS["_meta"]["checkpoints"] = {"effnet_start": "ship-group-split-training best_efficientnet_b4_group.pth (seed 42, 10 Ships classes)",
                                   "detector": "ship-seaships-finetune (E2b) ship-only YOLOv11s best.pt"}
print("EFF", EFF_PTH, "\nDET", DET_PT)'''),
    md("## Split (identical to E2b) and label-efficiency subsets"),
    code(SPLIT),
    md("## Evaluation helpers (shared with baseline B)"),
    code(EVAL),
    md("## GT crops (+8% margin), cached at 380×380"),
    code(r'''def to_u8(pil): return torch.from_numpy(np.asarray(pil.convert('RGB').resize((380, 380), Image.BILINEAR)).copy()).permute(2, 0, 1).contiguous()
def gt_crops(lbs):
    X, y, src = [], [], []
    for lb in lbs:
        im = Image.open(IMG[lb]).convert('RGB')
        for c, b, _ in objects(lb): X.append(to_u8(crop(None, b, im=im))); y.append(c); src.append(lb)
    return torch.stack(X), np.array(y), src
TR_X, TR_Y, TR_SRC = gt_crops(TRAIN); VA_X, VA_Y, _ = gt_crops(VAL)
TE_X = torch.stack([to_u8(crop(p, b)) for p, _, b, _ in items])
print('crops train', len(TR_Y), 'val', len(VA_Y), 'test', len(TE_X), f"{time.time()-T_START:.0f} s")'''),
    md("## Fine-tune EfficientNet-B4 (new 6-class output layer; best epoch by val macro-F1)"),
    code(r'''MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1) * 255; STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1) * 255
def prep(x): return (x.to(DEV, non_blocking=True).float() - MEAN) / STD
AUG = v2.Compose([v2.RandomResizedCrop(380, scale=(0.7, 1.0), antialias=True), v2.RandomHorizontalFlip(), v2.ColorJitter(0.2, 0.2, 0.2, 0.02)])
class CropDS(Dataset):
    def __init__(s, X, y): s.X, s.y = X, torch.as_tensor(y)
    def __len__(s): return len(s.y)
    def __getitem__(s, i): return AUG(s.X[i]), s.y[i]
@torch.no_grad()
def probs(model, X, amp=False, bs=64):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", enabled=amp): out.append(torch.softmax(model(prep(X[i:i+bs])).float(), 1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 6))
BS = 24; EPOCHS = {100: 20, 25: 30, 10: 40}; PATIENCE = 6
E = RESULTS["E2c"] = {"training_protocol": ("EfficientNet-B4 from the Ships checkpoint, last Linear(512,10) replaced by Linear(512,6); GT crops +8% margin, 380 px; "
                                            "aug RandomResizedCrop(0.7-1) + hflip + ColorJitter(0.2); AdamW (backbone 1e-4, head 1e-3, wd 1e-4), 1-epoch warm-up + cosine, "
                                            "AMP, batch 24, label smoothing 0.1; epochs 20/30/40 for 100/25/10% of train, patience 6; best epoch by val macro-F1 (6 types)"),
                      "runs": {}}
def train_eff(frac):
    torch.manual_seed(0); np.random.seed(0); random.seed(0); t0 = time.time()
    keep = set(SUBSETS[frac]); sel = [k for k, s in enumerate(TR_SRC) if s in keep]
    model = EfficientNetB4Ship(10); model.load_state_dict(torch.load(EFF_PTH, map_location="cpu")); model.head[-1] = nn.Linear(512, 6); model.to(DEV)
    dl = DataLoader(CropDS(TR_X[sel], TR_Y[sel]), batch_size=BS, shuffle=True, drop_last=True, num_workers=4, pin_memory=True,
                    generator=torch.Generator().manual_seed(0), persistent_workers=True)
    ep_n = EPOCHS[frac]; total = ep_n * len(dl); warm = len(dl)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 1e-4}, {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.cuda.amp.GradScaler(); crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, best_ep, bad, hist, path = (-1.0, -1.0), 0, 0, [], W / f"effb4_seaships6_{frac}.pth"
    for ep in range(ep_n):
        model.train(); tl = 0.0
        for xb, yb in dl:
            with torch.autocast("cuda"): loss = crit(model(prep(xb)), yb.to(DEV))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tl += loss.item()
        pr = probs(model, VA_X, amp=True).argmax(1)
        f1 = float(f1_score(VA_Y, pr, labels=list(range(6)), average='macro', zero_division=0)); acc = float((pr == VA_Y).mean())
        hist.append({"epoch": ep + 1, "train_loss": round(tl / len(dl), 4), "val_acc": r4(acc), "val_macro_f1": r4(f1)})
        print(frac, hist[-1], flush=True)
        if (f1, acc) > best: best, best_ep, bad = (f1, acc), ep + 1, 0; torch.save(model.state_dict(), path)
        else:
            bad += 1
            if bad >= PATIENCE: break
    model.load_state_dict(torch.load(path)); model.eval()
    return model, {"train_fraction": frac / 100, "train_images": len(SUBSETS[frac]), "train_crops": len(sel),
                   "train_crops_per_class": dict(collections.Counter(SS6[c] for c in TR_Y[sel])), "epochs_run": len(hist), "best_epoch": best_ep,
                   "val_at_best": {"acc": r4(best[1]), "macro_f1": r4(best[0])}, "history": hist, "train_minutes": round((time.time() - t0) / 60, 1),
                   "weights": path.name}'''),
    md("## Cascade on the test sample (E2b detector, conf 0.25, missed = wrong)"),
    code(r'''det = YOLO(DET_PT)
DRAW = predict_raw(det, conf=0.05)
DAGN = {p: agnostic(*DRAW[p]) for p in uniq}
DET_LIST = [(p, k) for p in uniq for k in range(len(DAGN[p][1]))]
DC_X = torch.stack([to_u8(crop(p, [b[0]/SIZE[p][0], b[1]/SIZE[p][1], b[2]/SIZE[p][0], b[3]/SIZE[p][1]])) for p, k in DET_LIST for b in [DAGN[p][0][k]]])
DET_ROW = {pk: r for r, pk in enumerate(DET_LIST)}
MATCH = {c: match(DAGN, c) for c in (0.25, 0.05)}
E["detector"] = {"weights": "E2b ship-only YOLOv11s", "candidate_boxes_conf0.05": len(DET_LIST),
                 **{f"object_recall_conf{c}": r4((MATCH[c] >= 0).mean()) for c in MATCH}}
print('det crops', len(DET_LIST), E["detector"], f"{time.time()-T_START:.0f} s")

def eval_cascade(model, tag):
    Pg = probs(model, TE_X); Pd = probs(model, DC_X); gpred = Pg.argmax(1); out = {"gt_crop": per_object(gpred)}
    PER["pred"][f"{tag}_gtcrop"] = gpred.tolist()
    for c in (0.25, 0.05):
        mi = MATCH[c]; pred = np.array([Pd[DET_ROW[(items[i][0], mi[i])]].argmax() if mi[i] >= 0 else -1 for i in range(len(items))])
        h = mi >= 0
        out[f"conf{c}"] = {"n_pred_boxes": int(sum((DAGN[p][1] >= c).sum() for p in uniq)), **per_object(pred, mi),
                           "effnet_acc_on_pred_crop": r4((pred[h] == Y[h]).mean()), "effnet_acc_on_gt_crop_same_objects": r4((gpred[h] == Y[h]).mean())}
        if c == 0.25: PER["pred"][tag] = pred.tolist()
    top1, allc = {}, {}
    for p in uniq:
        bx, sc, _ = DAGN[p]; rows = [DET_ROW[(p, k)] for k in range(len(sc))]; P = Pd[rows] if rows else np.zeros((0, 6))
        top1[p] = (bx, sc * P.max(1) if len(sc) else sc, P.argmax(1) if len(sc) else np.zeros(0, int))
        allc[p] = (np.repeat(bx, 6, 0), (sc[:, None] * P).ravel(), np.tile(np.arange(6), len(sc)))
        o = np.argsort(-allc[p][1])[:100]; allc[p] = tuple(a[o] for a in allc[p])
    out["map_top1_class_score_det_x_cls"] = coco_map(top1)
    out["map_all_classes_score_det_x_cls_maxdet100"] = coco_map(allc)
    return out

for frac in (100, 25, 10):
    model, info = train_eff(frac); tag = f"e2c_{frac}"
    E["runs"][tag] = {"training": info, **eval_cascade(model, tag)}; save(); save_per(); r = E["runs"][tag]
    print(tag, "val", info["val_at_best"], "| GT crop", r["gt_crop"]["acc"], "| cascade acc", r["conf0.25"]["acc"], "F1", r["conf0.25"]["macro_f1"],
          "mAP50", r["map_all_classes_score_det_x_cls_maxdet100"]["mAP50"], "mAP50-95", r["map_all_classes_score_det_x_cls_maxdet100"]["mAP50_95"],
          f"| {time.time()-T_START:.0f} s", flush=True)
    if frac == 100: EFF100 = model
    else: del model
    torch.cuda.empty_cache()
E["main"] = "e2c_100"; save()'''),
    md("## Latency (FP32, batch 1, T4)"),
    code(r'''@torch.no_grad()
def cascade_once(p, model):
    t0 = time.perf_counter(); im = Image.open(p).convert('RGB')
    t1 = time.perf_counter(); r = det.predict(im, imgsz=640, conf=0.25, half=False, verbose=False, device=0)[0]
    bx, sc, _ = agnostic(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()); torch.cuda.synchronize()
    t2 = time.perf_counter(); Wd, Hd = im.size
    crops = [to_u8(crop(p, [b[0]/Wd, b[1]/Hd, b[2]/Wd, b[3]/Hd], im=im)) for b in bx]
    if crops: model(prep(torch.stack(crops))).argmax(1).cpu()
    torch.cuda.synchronize(); t3 = time.perf_counter()
    return (t1-t0)*1e3, (t2-t1)*1e3, (t3-t2)*1e3, len(crops)
EFF100.eval(); lat_imgs = uniq[:320]
for p in lat_imgs[:20]: cascade_once(p, EFF100)
L = np.array([cascade_once(p, EFF100) for p in lat_imgs[20:]])
E["latency_ms"] = {"setup": "FP32, batch 1 (one image; its crops in one EfficientNet batch), conf 0.25, 300 timed images after 20 warm-up, CUDA-synchronised",
                   "decode": q3(L[:, 0]), "detector_incl_pre_post": q3(L[:, 1]), "crop_and_classifier": q3(L[:, 2]),
                   "end_to_end": q3(L[:, :3].sum(1)), "end_to_end_excl_decode": q3(L[:, 1] + L[:, 2]), "crops_per_image_mean": round(float(L[:, 3].mean()), 2)}'''),
    code(SAFE_EXIT),
]

here = Path(__file__).parent
for name, cells in (("seaships_baseline.ipynb", BASE), ("seaships_e2c.ipynb", E2C)):
    (here / name).write_text(json.dumps(nb(cells), indent=1, ensure_ascii=False)); print("wrote", here / name)
