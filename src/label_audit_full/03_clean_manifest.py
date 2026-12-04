"""Merge the three manual audits into one per-image manifest for all 8,476 images.

    python 03_clean_manifest.py   (run from the repository root)

Inputs (results/phase1): label_audit_test.json (40 conflicting test groups),
label_audit_trainval.json (335 conflicting train/val groups),
label_audit_remaining.json (2,533 label-consistent groups),
group_split_partitions_seed42.json (file -> train/val/test, from 02_group_split_partitions.py).
Output: results/phase1/label_clean_manifest.json. Cleaning rule used for retraining:
drop 'mislabel' and 'unidentifiable' images from every partition; keep 'ambiguous'.
"""
import json, collections
R = 'results/phase1/'
part = json.load(open(R + 'group_split_partitions_seed42.json'))
rows = {}
def add(src, items):
    for r in items:
        f = r['file']; assert f not in rows, f
        rows[f] = dict(label=r['label'], category=r['category'], note=r['note'], audit=src, partition=part[f])
add('test_conflicting_groups', json.load(open(R + 'label_audit_test.json'))['images'])
add('trainval_conflicting_groups', json.load(open(R + 'label_audit_trainval.json'))['images'])
add('label_consistent_groups', json.load(open(R + 'label_audit_remaining.json'))['images'])
assert len(rows) == len(part) == 8476
for f, r in rows.items():
    r['drop'] = r['category'] in ('mislabel', 'unidentifiable')
summ = collections.defaultdict(lambda: collections.Counter())
for r in rows.values(): summ[r['partition']][r['category']] += 1
sizes_after = collections.Counter(r['partition'] for r in rows.values() if not r['drop'])
cls = collections.defaultdict(lambda: [0, 0])
for r in rows.values():
    if r['partition'] == 'train':
        cls[r['label']][0] += 1; cls[r['label']][1] += r['drop']
out = dict(description='Per-image label audit of all 8,476 images (three manual passes, 2026-12-01). drop = mislabel or unidentifiable.',
           rule='drop mislabel + unidentifiable from train, val and test; keep ambiguous',
           counts_by_partition={k: dict(v) for k, v in summ.items()},
           sizes_before={k: sum(v.values()) for k, v in summ.items()}, sizes_after=dict(sizes_after),
           train_dropped_by_class={k: {'n': v[0], 'dropped': v[1]} for k, v in sorted(cls.items())},
           images=rows)
json.dump(out, open(R + 'label_clean_manifest.json', 'w'), indent=0, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != 'images'}, indent=1))
