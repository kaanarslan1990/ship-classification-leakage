"""Write the per-class LaTeX tables of the paper from the result files in results/.

    python src/06_make_paper_tables.py

Output: paper/latex/tables/perclass_original.tex, paper/latex/tables/perclass_group.tex
Detector P/R/AP50 are Ultralytics box metrics; EfficientNet-B4 P/R are image-level.
F1 is computed here as 2PR/(P+R) from the stored P and R.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "latex" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["Aircraft Carrier", "Bulkers", "Car Carrier", "Container Ship", "Cruise",
           "DDG", "Recreational", "Sailboat", "Submarine", "Tug"]
N_ORIG = {"Aircraft Carrier": 91, "Bulkers": 30, "Car Carrier": 205, "Container Ship": 97, "Cruise": 90,
          "DDG": 100, "Recreational": 27, "Sailboat": 37, "Submarine": 87, "Tug": 92}


def load(p):
    return json.load(open(RES / p))


def f1(p, r):
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def fmt(x):
    return f"{x:.3f}"


def row(cells):
    return " & ".join(cells) + r" \\"


def table_original():
    orig = load("original_split_details.json")
    base = load("baseline_yolov5su_yolov8s_results.json")
    v11 = orig["yolov11s_test_per_class_ultralytics"]
    eff = orig["efficientnet_b4"]["per_class"]
    models = [
        ("YOLOv5su", {c: (base["YOLOv5su"]["per_class"][c]["precision"], base["YOLOv5su"]["per_class"][c]["recall"]) for c in CLASSES}),
        ("YOLOv8s", {c: (base["YOLOv8s"]["per_class"][c]["precision"], base["YOLOv8s"]["per_class"][c]["recall"]) for c in CLASSES}),
        ("YOLOv11s", {c: (v11[c][0], v11[c][1]) for c in CLASSES}),
        ("EfficientNet-B4", {c: (eff[c]["precision"], eff[c]["recall"]) for c in CLASSES}),
    ]
    lines = [r"\begin{tabular}{@{}lr" + "ccc" * 4 + "@{}}", r"\toprule",
             " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{m}}}" for m, _ in models) + r" \\",
             "".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(4)),
             row(["Class", "$n$"] + ["P", "R", "F1"] * 4), r"\midrule"]
    means = [[0, 0, 0] for _ in models]
    for c in CLASSES:
        cells = [c, str(N_ORIG[c])]
        for k, (_, d) in enumerate(models):
            p, r = d[c]
            cells += [fmt(p), fmt(r), fmt(f1(p, r))]
            means[k][0] += p / 10; means[k][1] += r / 10; means[k][2] += f1(p, r) / 10
        lines.append(row(cells))
    lines += [r"\midrule", row(["Macro mean", "856"] + [fmt(v) for m in means for v in m]), r"\bottomrule", r"\end{tabular}"]
    (OUT / "perclass_original.tex").write_text("\n".join(lines) + "\n")


def table_group():
    gy = load("phase1/group_split_yolo_results.json")
    ge = load("phase1/group_split_effnet_results.json")
    info = load("phase1/group_split_info.json")
    n = info["per_class"]["test"]
    yolos = ["YOLOv5su", "YOLOv8s", "YOLOv11s"]
    head = " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{m}}}" for m in yolos) + r" & \multicolumn{3}{c}{EfficientNet-B4} \\"
    lines = [r"\begin{tabular}{@{}lr" + "ccc" * 4 + "@{}}", r"\toprule", head,
             "".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(4)),
             row(["Class", "$n$"] + ["AP50", "R", "F1"] * 3 + ["P", "R", "F1"]), r"\midrule"]
    sums = [[0, 0, 0] for _ in range(4)]
    for c in CLASSES:
        cells = [c, str(n[c])]
        for k, m in enumerate(yolos):
            pc = gy[m]["per_class"][c]
            vals = [pc["AP50"], pc["recall"], f1(pc["precision"], pc["recall"])]
            cells += [fmt(v) for v in vals]
            sums[k] = [a + b / 10 for a, b in zip(sums[k], vals)]
        pc = ge["per_class"][c]
        vals = [pc["precision"], pc["recall"], f1(pc["precision"], pc["recall"])]
        cells += [fmt(v) for v in vals]
        sums[3] = [a + b / 10 for a, b in zip(sums[3], vals)]
        lines.append(row(cells))
    lines += [r"\midrule", row(["Macro mean", "796"] + [fmt(v) for s in sums for v in s]), r"\bottomrule", r"\end{tabular}"]
    (OUT / "perclass_group.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    table_original()
    table_group()
    print(sorted(p.name for p in OUT.glob("*.tex")))
