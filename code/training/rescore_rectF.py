"""
paper4 - rescore the three trained detectors with rect=False (square letterbox, as in training). NO training.
Run from VS Code on your GPU:   python rescore_rectF.py
Writes NEW files next to the old ones (old CSVs are not touched):
  runs/scores_mendeley_boxes{_TAG}_rectF.csv   runs/scores_znsm_images{_TAG}_rectF.csv
and prints, for each model, the AP50 recomputed from its new Mendeley CSV (test split)
next to the model.val AP50 in its summary JSON, so you can see whether the two now agree.
"""
import csv, json, glob
from pathlib import Path
import numpy as np

ROOT = Path(__import__("os").environ.get("PAPER4_ROOT", "."))  # project root; set PAPER4_ROOT
DATA = ROOT / "data_clean" / "yolo_mendeley" / "data.yaml"
ZNSM = ROOT / "dataset" / "ZNSMiDB (2)"
RUNS = ROOT / "runs"
PRED_BATCH = 8
MODELS = [  # (suffix used in file names, weights, imgsz, summary json)
    ("",           RUNS / "baseline_yolo11n" / "weights" / "best.pt", 1024, RUNS / "baseline_summary.json"),
    ("_stainaug",  RUNS / "stainaug_yolo11n" / "weights" / "best.pt", 1024, RUNS / "stainaug_summary.json"),
    ("_y11s1280",  RUNS / "y11s1280" / "weights" / "best.pt",         1280, RUNS / "y11s1280_summary.json"),
]

def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx0, by0, bx1, by1 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    iw = max(0, min(ax1, bx1)-max(ax0, bx0)); ih = max(0, min(ay1, by1)-max(ay0, by0)); I = iw*ih
    return I / (a[2]*a[3] + b[2]*b[3] - I + 1e-12)

def ap50(rows, split="test"):
    """COCO-style 101-point AP at IoU 0.5 from (split, image_id, cx, cy, w, h, conf) rows."""
    det = {}
    for r in rows:
        if r[1] == split: det.setdefault(r[2], []).append((*r[3:7], r[7]))
    lab = sorted((DATA.parent / "labels" / split).glob("*.txt"))
    scored, npos = [], 0
    for p in lab:
        g = [list(map(float, l.split()[1:5])) for l in p.read_text().splitlines() if l.strip()]
        npos += len(g); used = [False]*len(g)
        for d in sorted(det.get(p.stem, []), key=lambda d: -d[4]):
            best, bi = 0.0, -1
            for j, gb in enumerate(g):
                if not used[j]:
                    v = iou(gb, d[:4])
                    if v > best: best, bi = v, j
            if best >= 0.5: used[bi] = True; scored.append((d[4], 1))
            else: scored.append((d[4], 0))
    scored.sort(key=lambda x: -x[0])
    tp = np.cumsum([s[1] for s in scored]); fp = np.cumsum([1-s[1] for s in scored])
    rec = tp/npos; prec = tp/np.maximum(tp+fp, 1e-9)
    mpre = np.flip(np.maximum.accumulate(np.flip(np.concatenate([[1], prec, [0]]))))
    mrec = np.concatenate([[0], rec, [1]]); x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((y[1:]+y[:-1])/2*np.diff(x)))

def main():
    import torch
    from ultralytics import YOLO
    dev = 0 if torch.cuda.is_available() else "cpu"
    print("CUDA:", torch.cuda.is_available())
    report = {}
    for suffix, w, imgsz, sj in MODELS:
        model = YOLO(str(w)); print("\n== scoring", w, "imgsz", imgsz, "rect=False")
        rows = []
        for split in ["val", "test"]:
            files = sorted((DATA.parent / "images" / split).iterdir())
            for i in range(0, len(files), PRED_BATCH):
                chunk = files[i:i+PRED_BATCH]
                for f, r in zip(chunk, model.predict(source=[str(p) for p in chunk], imgsz=imgsz, conf=0.001, rect=False,
                                                     device=dev, stream=True, verbose=False)):
                    for xywhn, c in zip(r.boxes.xywhn.tolist(), r.boxes.conf.tolist()):
                        rows.append(["mendeley", split, f.stem, *xywhn, c])
        with open(RUNS / f"scores_mendeley_boxes{suffix}_rectF.csv", "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["source","split","image_id","cx","cy","w","h","conf"]); wr.writerows(rows)
        zrows = []
        for d in sorted(p for p in ZNSM.iterdir() if p.is_dir()):
            cat = d.name.split("_Microscope")[0].replace("_Seg", "")
            mic = "Microscope-" + d.name.split("Microscope-")[1][0]
            files = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".bmp"))
            for i in range(0, len(files), PRED_BATCH):
                chunk = files[i:i+PRED_BATCH]
                for f, r in zip(chunk, model.predict(source=[str(p) for p in chunk], imgsz=imgsz, conf=0.001, rect=False,
                                                     device=dev, stream=True, verbose=False)):
                    cs = sorted(r.boxes.conf.tolist(), reverse=True)
                    zrows.append([f.name, d.name, cat, mic, int(cat != "Without_bacilli"), len(cs),
                                  cs[0] if cs else 0.0, json.dumps([round(x, 4) for x in cs[:50]])])
        with open(RUNS / f"scores_znsm_images{suffix}_rectF.csv", "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["file","folder","category","microscope","positive","n_det","max_conf","top50_conf"]); wr.writerows(zrows)
        a = ap50(rows); v = json.load(open(sj))["test_mAP50"]
        report[suffix or "_baseline"] = {"AP50_from_new_csv": round(a, 3), "AP50_model_val": round(v, 3)}
        print("AP50 from new CSV (test): %.3f   model.val AP50: %.3f" % (a, v))
    json.dump(report, open(RUNS / "rescore_rectF_check.json", "w"), indent=2)
    print("\ndone ->", RUNS, report)

if __name__ == "__main__":
    main()
