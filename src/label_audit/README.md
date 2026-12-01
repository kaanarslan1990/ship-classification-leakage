# Label audit of the group-aware test split

Manual check (2026-12-01) of the 226 test images that fall into the 40 duplicate groups whose members carry different classes (group-aware split, seed 42, 796 test images).

1. `01_rebuild_test_groups.py` rebuilds the test groups (file stem + identical 256-bit dHash, union-find) and writes `test_groups.json`.
2. `02_predict_test.py` runs the group-split EfficientNet-B4 and YOLOv11s on the 796 test images (reproduces 96.48% / 96.86%).
3. `03_label_audit.py` holds the per-image verdicts from visual inspection and writes `results/phase1/label_audit_test.json`.

Run from a folder (`AUDIT_DIR`) that contains `ds/test_images/` and `ds/labels/` from the Kaggle dataset `vinayakshanawad/ships-dataset`.

4. `04_trainval_contact_sheets.py` (run inside the dataset folder with `OUT=<dir>`) rebuilds the groups over all 8,476 images and draws contact sheets of the 375 conflicting groups; `05_trainval_verdicts.py` holds the verdicts for the 335 groups outside the test split, saved in `results/phase1/label_audit_trainval.json`.

Test result: 177 correct (crops of different vessels from one source photograph), 21 mislabelled or out-of-taxonomy, 17 unidentifiable, 11 ambiguous two-vessel crops. Without the 38 mislabelled/unidentifiable images: EfficientNet-B4 99.2%, YOLOv11s 98.8% (758 images).

Training/validation result (2,099 images): 1,775 correct, 79 mislabelled, 220 unidentifiable, 25 ambiguous. 108 of the 218 Recreational and 67 of the 317 Sailboat training images are mislabelled or unidentifiable.
