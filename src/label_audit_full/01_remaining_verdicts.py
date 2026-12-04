"""Verdicts for the label audit of the remaining images (2026-12-01).

The earlier audit (src/label_audit, PR #4) covered the 375 duplicate groups whose
members carry different classes (2,325 images). This script covers the other
2,533 groups (6,151 images), all label-consistent. Each group is one source stem
(Roboflow augmentation copies), so one representative per group was inspected on
per-class contact sheets (work/full_audit/sheets, 170x120 thumbnails, 80 per sheet,
built by 00_make_sheets.py); every candidate was re-checked at 420x300.

Run inside the dataset folder ("Ships dataset"); writes the per-image verdicts.
    python 01_remaining_verdicts.py <sheets/index.json> <out.json>
"""
import json, sys, collections
idx = json.load(open(sys.argv[1]))
# (sheet, position) -> (category, note, suggested class or None)
V = {
 ('1_00', 16): ('unidentifiable', 'pixelated blob labelled Bulkers', None),
 ('1_00', 18): ('ambiguous', 'harbour clutter with several small cargo vessels, labelled Bulkers', None),
 ('2_02', 3): ('ambiguous', 'small ro-ro cargo ship (not a pure car carrier) labelled Car Carrier', None),
 ('2_02', 4): ('ambiguous', 'small ro-ro cargo ship (not a pure car carrier) labelled Car Carrier', None),
 ('2_02', 5): ('ambiguous', 'small ro-ro cargo ship (not a pure car carrier) labelled Car Carrier', None),
 ('2_05', 68): ('ambiguous', 'ro-ro cargo ship labelled Car Carrier', None),
 ('2_08', 60): ('ambiguous', 'small ro-ro / feeder ship labelled Car Carrier', None),
 ('3_00', 25): ('unidentifiable', 'washed-out ghost image labelled Container Ship', None),
 ('3_01', 70): ('unidentifiable', 'blurred blob labelled Container Ship', None),
 ('3_03', 66): ('unidentifiable', 'pixelated crop labelled Container Ship', None),
 ('7_00', 2): ('unidentifiable', 'few-pixel sailboat in pixelated crop', None),
 ('7_00', 4): ('unidentifiable', 'few-pixel sailboat in pixelated crop', None),
 ('7_00', 20): ('mislabel', 'submarine labelled Sailboat', 'Submarine'),
 ('9_00', 0): ('mislabel', 'cruise ship (Costa) labelled Tug', 'Cruise'),
 ('9_00', 1): ('mislabel', 'car carrier labelled Tug', 'Car Carrier'),
}
for k in [('4_00', 37), ('4_00', 38), ('4_00', 40), ('4_00', 50), ('4_01', 62), ('4_01', 63),
          ('4_01', 78), ('4_01', 79), ('4_02', 62), ('4_02', 63)]:
    V[k] = ('ambiguous', 'ro-pax / cruise ferry labelled Cruise (no ferry class; Cruise is the nearest class)', None)
rows = []
for r in idx:
    cat, note, sug = V.get((r['sheet'], r['k']), ('correct', 'label matches the vessel shown', None))
    for f, d in zip(r['files'], r['split_dirs']):
        rows.append(dict(sheet=r['sheet'], pos=r['k'], file=f, source_dir=d, label=r['class'], category=cat, note=note, suggested=sug))
assert len(rows) == 6151 and len(V) == 25
cnt = collections.Counter(x['category'] for x in rows)
grp = collections.Counter(V.get((r['sheet'], r['k']), ('correct',))[0] for r in idx)
json.dump(dict(description='Manual audit (2026-12-01) of the 6,151 images in the 2,533 label-consistent duplicate groups (one representative per group inspected on per-class contact sheets, candidates re-checked at higher resolution).',
               n_groups=len(idx), n_images=len(rows), group_counts=dict(grp), image_counts=dict(cnt), images=rows),
          open(sys.argv[2], 'w'), indent=1, ensure_ascii=False)
print(dict(grp), dict(cnt))
