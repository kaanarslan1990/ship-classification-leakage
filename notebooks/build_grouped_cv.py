"""Build notebooks/grouped_cv.ipynb (suggested Kaggle name: ship-grouped-cv).

Closes the main open reviewer point: the claim that the split moves accuracy more than the
architecture rests on one group-aware and one vessel-disjoint split. This notebook

  1. rebuilds the duplicate groups exactly as gemi-faz1-grup-split-egitim does and reports how many
     groups contain images with different class labels (label noise among copies of one photograph);
  2. builds a class-stratified grouped 5-fold partition (no duplicate group in two folds) and trains
     EfficientNet-B4 (seed 42) and YOLOv11s (seed 0) on every fold with the unchanged recipes
     (test = one fold, 20 %; validation = half of the next fold, 10 %; training = the rest, 70 %);
  3. optionally trains YOLO26s with seeds 0, 1, 2 on the original group-aware split (80/10/10).

The training and evaluation functions are taken verbatim from build_group_split_seeds.py, so the
recipes cannot drift. Results are written after every run. One Kaggle GPU session (12 h) does not
fit all runs: set RUN_FOLDS / RUN_YOLO26 in the first code cell and run two sessions
(e.g. folds 0-2, then folds 3-4 plus YOLO26s); download grouped_cv_results.json after each.

    python notebooks/build_grouped_cv.py
"""
import json
import runpy
from pathlib import Path

HERE = Path(__file__).parent
# Reuse the verified cells (imports, run_yolo, run_effnet) of the seed-repeat notebook.
SEED_NB = runpy.run_path(str(HERE / "build_group_split_seeds.py"))["CELLS"]
SETUP_SRC, YOLO_SRC, EFF_SRC = SEED_NB[2]["source"], SEED_NB[3]["source"], SEED_NB[4]["source"]

CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


def must_replace(src, old, new):
    assert old in src, old[:70]
    return src.replace(old, new)


md("# Grouped 5-fold cross-validation on the Ships Image Dataset\n"
   "EfficientNet-B4 and YOLOv11s on five duplicate-free folds, a count of mixed-label duplicate groups, "
   "and (optionally) YOLO26s on the original group-aware split. Recipes identical to "
   "`gemi-faz1-grup-split-egitim` / `v2-group-split-seeds-1-2`.")

code("%pip install -q ultralytics timm")

code("RUN_FOLDS = [0, 1, 2]      # session 1: [0, 1, 2]; session 2: [3, 4]\n"
     "RUN_YOLO26 = False         # session 2: True (YOLO26s, seeds 0-2, original group-aware split)\n"
     "N_FOLDS = 5")

# --- setup: group construction verbatim, then mixed-label count and fold assignment -------------
head = SETUP_SRC[:SETUP_SRC.index("random.seed(42)\nbuckets = collections.defaultdict(list)")]
setup = head + r'''
# ---- mixed-label groups: copies of one photograph that carry different class labels ----
mixed = []
for g in glist:
    c = collections.Counter(cls_of(pairs[i][1]) for i in g)
    if len(c) > 1: mixed.append({"size": len(g), "labels": {CLASS_NAMES[k]: v for k, v in c.items()}, "example": pairs[g[0]][0].name})
print(f"groups: {len(glist)}; groups with more than one class label: {len(mixed)} "
      f"({sum(m['size'] for m in mixed)} images)")
for m in mixed[:20]: print("  ", m)
assert len(glist) == 2908, "group construction differs from gemi-faz1-grup-split-egitim"

# ---- class-stratified grouped folds: each class's groups are dealt to the currently smallest fold ----
random.seed(42)
buckets = collections.defaultdict(list)
for g in glist: buckets[gclass(g)].append(g)
FOLDS = [[] for _ in range(N_FOLDS)]            # lists of groups
fold_class_n = [collections.Counter() for _ in range(N_FOLDS)]
for c, gs in sorted(buckets.items()):
    random.shuffle(gs); gs.sort(key=len, reverse=True)
    for g in gs:
        k = min(range(N_FOLDS), key=lambda j: (fold_class_n[j][c], j)); FOLDS[k].append(g); fold_class_n[k][c] += len(g)
print("images per fold:", [sum(len(g) for g in f) for f in FOLDS])
print("per class:", {CLASS_NAMES[c]: [fold_class_n[k][c] for k in range(N_FOLDS)] for c in range(NUM_CLASSES)})

RES_PATH = WORK_DIR / "grouped_cv_results.json"
RESULTS = json.load(open(RES_PATH)) if RES_PATH.exists() else {}
RESULTS["_mixed_label_groups"] = {"n_groups": len(glist), "n_mixed": len(mixed), "n_images_in_mixed": sum(m["size"] for m in mixed), "examples": mixed[:50]}
RESULTS["_folds"] = {"n_folds": N_FOLDS, "images_per_fold": [sum(len(g) for g in f) for f in FOLDS],
                     "per_class": {CLASS_NAMES[c]: [fold_class_n[k][c] for k in range(N_FOLDS)] for c in range(NUM_CLASSES)},
                     "protocol": "test = fold k; val = every second group of fold (k+1) mod 5; train = rest; seed 42"}
def save():
    json.dump(RESULTS, open(RES_PATH, "w"), indent=2)
def hours(): return (time.time() - T_START) / 3600
save()

YOLO_DIR = WORK_DIR / "yolo_data"; EFFNET_DIR = WORK_DIR / "effnet_data"; YAML_PATH = YOLO_DIR / "ships.yaml"
TAG = None; GT = PATHS = None

def materialise(splits, tag):
    """Write one train/val/test partition to disk for both model families and set the globals the runners use."""
    global TAG, GT, PATHS
    shutil.rmtree(YOLO_DIR, ignore_errors=True); shutil.rmtree(EFFNET_DIR, ignore_errors=True)
    ids = {k: set(str(p) for p, _ in v) for k, v in splits.items()}
    assert not (ids["train"] & ids["test"]) and not (ids["train"] & ids["val"]) and not (ids["val"] & ids["test"])
    th = {hashes[i] for i, pr in enumerate(pairs) if str(pr[0]) in ids["train"]}
    assert not any(hashes[i] in th for i, pr in enumerate(pairs) if str(pr[0]) in ids["test"]), "hash-identical image in train and test"
    for split_name, prs in splits.items():
        (YOLO_DIR/split_name/"images").mkdir(parents=True, exist_ok=True); (YOLO_DIR/split_name/"labels").mkdir(parents=True, exist_ok=True)
        for img_p, lbl_p in prs:
            shutil.copy(img_p, YOLO_DIR/split_name/"images"/img_p.name); shutil.copy(lbl_p, YOLO_DIR/split_name/"labels"/lbl_p.name)
            lines = [l.strip() for l in open(lbl_p) if l.strip()]
            if not lines: continue
            d = EFFNET_DIR / split_name / CLASS_NAMES[int(lines[0].split()[0])].replace(" ", "_"); d.mkdir(parents=True, exist_ok=True); shutil.copy(img_p, d / img_p.name)
    YAML_PATH.write_text(f"path: {YOLO_DIR}\ntrain: train/images\nval: val/images\ntest: test/images\n\nnc: {NUM_CLASSES}\nnames: {CLASS_NAMES}\n")
    tp = splits["test"]; GT = [int(open(l).readline().split()[0]) for _, l in tp]; PATHS = [str(p) for p, _ in tp]; TAG = tag
    print(tag, {k: len(v) for k, v in splits.items()})

def fold_splits(k):
    val_groups = FOLDS[(k + 1) % N_FOLDS][::2]; val_ids = {id(g) for g in val_groups}
    s = {"train": [], "val": [], "test": [pairs[i] for g in FOLDS[k] for i in g]}
    for j in range(N_FOLDS):
        if j == k: continue
        for g in FOLDS[j]: s["val" if id(g) in val_ids else "train"].extend(pairs[i] for i in g)
    random.seed(42 + k)
    for key in s: random.shuffle(s[key])
    return s

def original_group_split():
    """The 80/10/10 group-aware split of gemi-faz1-grup-split-egitim (for YOLO26s)."""
    random.seed(42); b = collections.defaultdict(list)
    for g in glist: b[gclass(g)].append(g)
    s = {"train": [], "val": [], "test": []}
    for c, gs in b.items():
        random.shuffle(gs); n = sum(len(g) for g in gs); acc = 0
        for g in gs:
            tgt = "train" if acc < 0.80*n else ("val" if acc < 0.90*n else "test"); s[tgt].extend(pairs[i] for i in g); acc += len(g)
    for key in s: random.shuffle(s[key])
    assert {k: len(v) for k, v in s.items()} == {"train": 6831, "val": 849, "test": 796}, "group split differs"
    return s
print(f"setup done in {hours():.2f} h")'''
code(setup)

# --- runners: verbatim, with the partition tag in the result keys --------------------------------
yolo = must_replace(YOLO_SRC, 'tp = splits["test"]; GT = [int(open(l).readline().split()[0]) for _, l in tp]; PATHS = [str(p) for p, _ in tp]\n', "")
yolo = must_replace(yolo, 'key = f"{label}_seed{seed}"', 'key = f"{label}_{TAG}_seed{seed}"')
yolo = must_replace(yolo, 'name = f"{label.lower()}_seed{seed}"', 'name = f"{label.lower()}_{TAG}_seed{seed}"')
yolo = must_replace(yolo, 'RESULTS[key] = {"model": label, "seed": seed,', 'RESULTS[key] = {"model": label, "seed": seed, "partition": TAG, "n_test": len(GT),')
code(yolo)
eff = must_replace(EFF_SRC, 'key = f"EfficientNet-B4_seed{seed}"', 'key = f"EfficientNet-B4_{TAG}_seed{seed}"')
eff = must_replace(eff, 'RESULTS[key] = {"model": "EfficientNet-B4", "seed": seed,', 'RESULTS[key] = {"model": "EfficientNet-B4", "seed": seed, "partition": TAG, "n_test": len(G),')
code(eff)

code(r'''# ---- run plan; expected minutes on a T4 (70 % training set), x1.3 safety margin ----
for k in RUN_FOLDS:
    if hours() + 1.3 * (70 + 90) / 60 > BUDGET_H: print(f"stop before fold {k}: {hours():.2f} h used"); break
    materialise(fold_splits(k), f"fold{k}")
    run_effnet(42); run_yolo("YOLOv11s", "yolo11s.pt", 0)
if RUN_YOLO26:
    materialise(original_group_split(), "group")
    for seed in (0, 1, 2):
        if hours() + 1.3 * 75 / 60 > BUDGET_H: print(f"stop before YOLO26s seed {seed}: {hours():.2f} h used"); break
        run_yolo("YOLO26s", "yolo26s.pt", seed)
print(f"finished at {hours():.2f} h; runs:", sorted(k for k in RESULTS if not k.startswith("_")))''')

code(r'''# ---- summary: mean and spread over folds; warship-commercial confusions for EfficientNet-B4 ----
W = {0, 5, 8}   # Aircraft Carrier, DDG, Submarine
summary = {}
for model, metric in (("EfficientNet-B4", "accuracy"), ("EfficientNet-B4", "f1_macro"), ("YOLOv11s", "image_level_acc"), ("YOLOv11s", "mAP@0.5"),
                      ("YOLO26s", "image_level_acc"), ("YOLO26s", "mAP@0.5")):
    part = "group" if model == "YOLO26s" else "fold"
    runs = [v for k, v in RESULTS.items() if not k.startswith("_") and v["model"] == model and v["partition"].startswith(part)]
    if not runs: continue
    vals = [r[metric] for r in runs]
    summary[f"{model} {metric}"] = {"n_runs": len(vals), "values": vals, "mean": round(float(np.mean(vals)), 4),
                                    "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None, "min": min(vals), "max": max(vals)}
cross = {}
for k, v in RESULTS.items():
    if k.startswith("_") or "confusion_matrix" not in v: continue
    cm = v["confusion_matrix"]; cross[k] = int(sum(cm[i][j] for i in range(10) for j in range(10) if i != j and ((i in W) != (j in W))))
summary["EfficientNet-B4 warship-commercial confusions per fold"] = cross
RESULTS["_summary"] = summary; save()
print(json.dumps(summary, indent=1))
shutil.rmtree(EFFNET_DIR, ignore_errors=True); shutil.rmtree(YOLO_DIR, ignore_errors=True)
print("done -> download", RES_PATH)''')

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "grouped_cv.ipynb"
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
