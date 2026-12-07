# Full label audit and label-cleaned retraining

Extends the audit in `src/label_audit` (the 375 duplicate groups whose members carry different classes, 2,325 images) to the remaining 2,533 label-consistent groups (6,151 images), so that every one of the 8,476 images has a verdict.

1. `00_make_sheets.py <out_dir>` (run inside the dataset folder) rebuilds the duplicate groups and draws per-class contact sheets with one representative per label-consistent group (each group is one source stem; its members are Roboflow augmentation copies).
2. `01_remaining_verdicts.py <sheets/index.json> <out.json>` holds the verdicts from visual inspection and writes `results/phase1/label_audit_remaining.json`.
3. `02_group_split_partitions.py <out.json>` rebuilds the group-aware split (seed 42) exactly as on Kaggle and writes `results/phase1/group_split_partitions_seed42.json`.
4. `03_clean_manifest.py` merges the three audits into `results/phase1/label_clean_manifest.json` (one row per image) and `label_clean_drop_list.json` is the list of the 379 images that are removed (mislabelled or unidentifiable).
5. `notebooks/build_clean_label_retrain.py` builds the Kaggle notebooks that retrain YOLOv11s and EfficientNet-B4 on the cleaned labels (`clean_label_retrain.ipynb`) and the matching seed-1/2 baselines on the original labels (`noisy_label_baseline.ipynb`).

Remaining groups (2,533 groups / 6,151 images): 2,508 / 6,055 correct, 16 / 54 ambiguous (ro-pax ferries labelled Cruise, small ro-ro cargo ships labelled Car Carrier, a cluttered harbour crop), 6 / 34 unidentifiable, 3 / 8 mislabelled (a submarine labelled Sailboat, a cruise ship and a car carrier labelled Tug).

All 8,476 images: train 6,831 -> 6,537, val 849 -> 804, test 796 -> 756 after removing mislabelled and unidentifiable images. Ambiguous images are kept.
