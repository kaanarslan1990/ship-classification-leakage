"""Rebuild the group-aware split (seed 42) exactly as in gemi-faz1-grup-split-egitim and
write file -> partition. Run with DATA_ROOT = the folder of the Kaggle dataset
vinayakshanawad/ships-dataset (the one that contains "Ships dataset").
    DATA_ROOT=... python 02_group_split_partitions.py out.json"""
import os, sys, re, random, json, collections
from pathlib import Path
import numpy as np
from PIL import Image
DATA_ROOT = Path(os.environ['DATA_ROOT'])
def _find_label(img_p):
    lbl = img_p.with_suffix(".txt")
    if lbl.exists(): return lbl
    parts = list(img_p.parts)
    if "images" in parts:
        idx = len(parts)-1-parts[::-1].index("images"); cand = Path(*parts[:idx], "labels", *parts[idx+1:]).with_suffix(".txt")
        if cand.exists(): return cand
    return None
pairs = []
for ext in (".jpg", ".jpeg", ".png"):
    for p in sorted(DATA_ROOT.rglob(f"*{ext}")):
        l = _find_label(p)
        if l is not None: pairs.append((p, l))
def cls_of(l):
    lines = [x for x in open(l) if x.strip()]; return int(lines[0].split()[0]) if lines else -1
def dhash(path, size=16):
    im = Image.open(path).convert('L').resize((size+1, size), Image.LANCZOS); a = np.asarray(im, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel()).tobytes()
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
part = {}
for c, gs in buckets.items():
    random.shuffle(gs); n = sum(len(g) for g in gs); tr, va = 0.80*n, 0.10*n; acc = 0
    for g in gs:
        t = "train" if acc < tr else ("val" if acc < tr+va else "test")
        for i in g: part[pairs[i][0].name] = t
        acc += len(g)
sizes = collections.Counter(part.values()); print(len(glist), dict(sizes), len(part), len(pairs))
assert len(glist) == 2908 and sizes == {"train": 6831, "val": 849, "test": 796} and len(part) == len(pairs)
json.dump(part, open(sys.argv[1], 'w'))
