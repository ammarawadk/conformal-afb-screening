"""Recompute the numbers in Tables 3, 4, 6, 7 and 8 of the paper from the released files.

Inputs (all in this repository): data/mendeley_labels_dedup/, data/splits/,
results/scores/ and results/summaries/.
Outputs: results/reproduced/*.csv, plus a printed comparison with the values in the paper.

    python scripts/reproduce_tables.py            # full run (about 5-10 min, CPU only)
    python scripts/reproduce_tables.py --quick    # fewer random draws, for a smoke test
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afbcp import (auroc, crc_box_losses, crc_split_eval, lower_threshold,  # noqa: E402
                   mendeley_image_scores, simulate_three_way, znsm_image_scores)

LABELS = ROOT / "data" / "mendeley_labels_dedup"
AUDIT = ROOT / "data" / "splits" / "znsm_removed_and_duplicates.csv"
SCORES, SUMM = ROOT / "results" / "scores", ROOT / "results" / "summaries"
OUT = ROOT / "results" / "reproduced"

# run name -> (suffix of the score files, training summary file)
# Score files ending in _rectF were re-scored with rect=False; they are the ones used in the paper.
RUNS = {
    "yolo11s_1280_s0": ("_y11s1280_rectF", "y11s1280_summary.json"),
    "yolo11s_1280_s1": ("_y11s1280_s1", "y11s1280_s1_summary.json"),
    "yolo11s_1280_s2": ("_y11s1280_s2", "y11s1280_s2_summary.json"),
    "yolo11n_1024_s0": ("_rectF", "baseline_summary.json"),
    "yolo11n_1024_stainaug_s0": ("_stainaug_rectF", "stainaug_summary.json"),
    "yolo11n_1280_s0": ("_y11n1280_s0", "y11n1280_s0_summary.json"),
    "yolo11n_1280_s1": ("_y11n1280_s1", "y11n1280_s1_summary.json"),
    "yolo11n_1280_s2": ("_y11n1280_s2", "y11n1280_s2_summary.json"),
}
MAIN3 = ["yolo11s_1280_s0", "yolo11n_1024_s0", "yolo11n_1024_stainaug_s0"]
MICS = ["Microscope-1", "Microscope-2", "Microscope-3"]

# Values printed in the paper, for the comparison at the end.
PAPER = {
    ("T3", "yolo11s_1280_s0"): dict(floor_test=0.088, miss20=0.189, feas20=1.00, miss10=0.095, feas10=0.45, floor_pool=0.086, feas10_pool=0.68),
    ("T3", "yolo11n_1024_s0"): dict(floor_test=0.103, miss20=0.190, feas20=1.00, miss10=0.105, feas10=0.24, floor_pool=0.090, feas10_pool=0.56),
    ("T3", "yolo11n_1024_stainaug_s0"): dict(floor_test=0.098, miss20=0.190, feas20=1.00, miss10=0.102, feas10=0.29, floor_pool=0.086, feas10_pool=0.67),
    ("T4", "yolo11s_1280_s0"): dict(auc2=0.941, auc3=0.922, M1_05=0.17, M1_10=0.24, M2_05=0.31, M2_10=0.42, M3_05=0.27, M3_10=0.37),
    ("T4", "yolo11n_1024_s0"): dict(auc2=0.921, auc3=0.818, M1_05=0.32, M1_10=0.45, M2_05=0.43, M2_10=0.55, M3_05=0.30, M3_10=0.53),
    ("T4", "yolo11n_1024_stainaug_s0"): dict(auc2=0.944, auc3=0.531, M1_05=0.45, M1_10=0.61, M2_05=0.39, M2_10=0.49, M3_05=0.21, M3_10=0.29),
}
PAPER_T6 = {  # (run, microscope, alpha): (miss, fp, refer_pos, refer_neg) in %
    ("yolo11s_1280_s0", 2, 0.05): (4.7, 4.8, 29.2, 43.4), ("yolo11s_1280_s0", 2, 0.10): (9.6, 9.0, 11.3, 16.4),
    ("yolo11s_1280_s0", 3, 0.05): (4.7, 4.7, 17.7, 65.6), ("yolo11s_1280_s0", 3, 0.10): (9.5, 8.6, 8.0, 32.2),
    ("yolo11n_1024_s0", 2, 0.05): (4.8, 4.6, 23.0, 57.2), ("yolo11n_1024_s0", 2, 0.10): (9.6, 9.1, 12.9, 28.5),
    ("yolo11n_1024_s0", 3, 0.05): (4.7, 4.8, 22.8, 92.6), ("yolo11n_1024_s0", 3, 0.10): (9.5, 9.3, 15.3, 78.6),
    ("yolo11n_1024_stainaug_s0", 2, 0.05): (4.4, 4.7, 15.7, 54.4), ("yolo11n_1024_stainaug_s0", 2, 0.10): (9.5, 8.4, 7.6, 21.2),
    ("yolo11n_1024_stainaug_s0", 3, 0.05): (4.8, 4.7, 59.1, 95.3), ("yolo11n_1024_stainaug_s0", 3, 0.10): (9.5, 9.6, 49.1, 90.4),
}


def load_gt():
    """Ground-truth boxes of the validation and test images that contain bacilli."""
    boxes = {}
    for sp in ("val", "test"):
        for f in sorted((LABELS / sp).glob("*.txt")):
            b = [tuple(map(float, l.split()[1:5])) for l in open(f) if l.strip()]
            if b:
                boxes[(sp, f.stem)] = b
    return boxes


def detections(suffix):
    b = pd.read_csv(SCORES / f"scores_mendeley_boxes{suffix}.csv")
    b = b[b["split"].isin(["val", "test"])]
    d = {}
    for r in b.itertuples(index=False):
        d.setdefault(r.image_id, []).append((r.cx, r.cy, r.w, r.h, r.conf))
    return d


def main(quick=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n_crc = 200 if quick else 2000
    n_draws = 1000 if quick else 10000
    gt = load_gt()
    pos_ids = {sp: sorted(i for (s, i) in gt if s == sp) for sp in ("val", "test")}
    print(f"Mendeley positive images: val {len(pos_ids['val'])}, test {len(pos_ids['test'])}")

    # ---- dataset counts (Table 1 / Fig. S1)
    z0 = znsm_image_scores(SCORES / "scores_znsm_images_y11s1280_rectF.csv", AUDIT)
    counts = z0.groupby(["microscope", "positive"]).size().unstack()
    counts.to_csv(OUT / "znsm_clean_counts.csv"); print("\nZNSM-iDB clean images (0 = negative, 1 = positive):\n", counts)

    rows3, rows4, rows6, rowsR = [], [], [], []
    for run, (suf, summ) in RUNS.items():
        print(f"\n=== {run}")
        S = json.load(open(SUMM / summ))
        det = detections(suf)
        # ---- CRC, test-only (primary) and pooled (secondary)
        crc = {}
        for pool, ids in (("test", [("test", i) for i in pos_ids["test"]]),
                          ("pooled", [("val", i) for i in pos_ids["val"]] + [("test", i) for i in pos_ids["test"]])):
            L = crc_box_losses({i: gt[(s, i)] for s, i in ids}, det)
            crc[pool] = crc_split_eval(L, n_splits=n_crc, seed=0)
        rows3.append(dict(run=run, mAP50=S.get("test_mAP50"), mAP50_95=S.get("test_mAP50_95"),
                          precision=S.get("test_precision"), recall=S.get("test_recall"),
                          floor_test=crc["test"]["floor"], miss20=crc["test"][0.2][0], feas20=crc["test"][0.2][1],
                          miss10=crc["test"][0.1][0], feas10=crc["test"][0.1][1],
                          floor_pool=crc["pooled"]["floor"], feas10_pool=crc["pooled"][0.1][1]))
        # ---- discrimination and source-only transfer
        src = mendeley_image_scores(SCORES / f"scores_mendeley_boxes{suf}.csv")
        src_pool = np.array([src.get(("val", i), 0.0) for i in pos_ids["val"]] + [src.get(("test", i), 0.0) for i in pos_ids["test"]])
        src_test = np.array([src.get(("test", i), 0.0) for i in pos_ids["test"]])
        z = znsm_image_scores(SCORES / f"scores_znsm_images{suf}.csv", AUDIT)
        r4 = dict(run=run)
        for mic in MICS:
            d = z[z.microscope == mic]; p = d[d.positive == 1]
            for a in (0.05, 0.10):
                r4[f"M{mic[-1]}_{int(a*100):02d}"] = float(np.mean(p.score < lower_threshold(src_pool, a)))
                r4[f"M{mic[-1]}_{int(a*100):02d}_testonly"] = float(np.mean(p.score < lower_threshold(src_test, a)))
            if mic != "Microscope-1":
                n = d[d.positive == 0]
                r4[f"auc{mic[-1]}"] = auroc(p.score, n.score)
                r4[f"auc{mic[-1]}_max"] = auroc(p.max_conf, n.max_conf)
                r4[f"fa025_{mic[-1]}"] = float(np.mean(n.max_conf >= 0.25))
                for a in (0.05, 0.10):
                    t = simulate_three_way(p.score.values, n.score.values, a, m=20, draws=n_draws, seed=11)
                    rows6.append(dict(run=run, microscope=int(mic[-1]), alpha=a, **t))
        rows4.append(r4)
        print({k: round(v, 3) for k, v in r4.items() if k != "run"})

    T3, T4, T6 = pd.DataFrame(rows3), pd.DataFrame(rows4), pd.DataFrame(rows6)
    T3.to_csv(OUT / "table3_crc.csv", index=False)
    T4.to_csv(OUT / "table4_transfer_auroc.csv", index=False)
    T6.to_csv(OUT / "table6_threeway.csv", index=False)

    # ---- comparison with the paper
    print("\n=== Comparison with the paper (differences larger than rounding are flagged) ===")
    bad = 0
    for (tab, run), exp in PAPER.items():
        got = (T3 if tab == "T3" else T4).set_index("run").loc[run]
        for k, v in exp.items():
            # half a unit of the last digit printed in the paper
            tol = 0.0051 if k.startswith("M") else 0.0051 if "feas" in k else 0.00051
            if quick and ("feas" in k or "miss" in k): tol = 0.05
            flag = abs(got[k] - v) > tol
            bad += flag
            print(f"{tab} {run:26s} {k:12s} paper {v:.3f}  reproduced {got[k]:.3f}{'   <-- CHECK' if flag else ''}")
    t6 = T6.set_index(["run", "microscope", "alpha"])
    for (run, mic, a), exp in PAPER_T6.items():
        got = t6.loc[(run, mic, a)]
        vals = [float(100 * got[c]) for c in ("miss", "false_pos", "refer_pos", "refer_neg")]
        flag = any(abs(g - e) > (0.06 if not quick else 1.5) for g, e in zip(vals, exp))
        bad += flag
        print(f"T6 {run:26s} M{mic} a={a:.2f} paper {exp}  reproduced {tuple(round(v, 1) for v in vals)}{'   <-- CHECK' if flag else ''}")
    print(f"\n{bad} value(s) differ from the paper beyond rounding." if bad else "\nAll compared values match the paper.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
