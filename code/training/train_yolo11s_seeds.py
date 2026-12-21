"""
paper4 - Step 4: retrain the main detector (YOLO11s, 1280 px) with another seed, to measure seed-to-seed variation.
Same data, split, seed, epochs and (default) augmentation as train_baseline.py.
Run from VS Code on your own GPU:   python train_yolo11s_seeds.py 1     (then again with 2)
Requires:  pip install ultralytics pandas
Outputs go to <PAPER4_ROOT>/runs/ (weights, metrics, per-image score CSVs).
"""
import os, sys, csv, glob, json
from pathlib import Path

ROOT = Path(__import__("os").environ.get("PAPER4_ROOT", "."))  # project root; set PAPER4_ROOT
DATA = ROOT / "data_clean" / "yolo_mendeley" / "data.yaml"
ZNSM = ROOT / "dataset" / "ZNSMiDB (2)"
RUNS = ROOT / "runs"
IMGSZ = 1280          # higher than the baseline (1024) to keep small bacilli
EPOCHS = 100
BATCH = 4             # lower to 2 if CUDA runs out of memory
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1
TAG = f"y11s1280_s{SEED}"
WORKERS = 2           # each worker is a full Python process on Windows; 8 exhausted system RAM at epoch 19
PRED_BATCH = 8        # images per GPU batch when scoring a list of files (a list is otherwise run as ONE batch)

def predict_files(model, files, dev):
    """Yield (path, result) in small batches; ultralytics puts a whole list of paths on the GPU at once."""
    for i in range(0, len(files), PRED_BATCH):
        chunk = files[i:i + PRED_BATCH]
        yield from zip(chunk, model.predict(source=[str(p) for p in chunk], imgsz=IMGSZ, conf=0.001, rect=False,
                                            device=dev, stream=True, verbose=False))

def main():
    import torch
    from ultralytics import YOLO
    dev = 0 if torch.cuda.is_available() else "cpu"
    print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    # 1) train on the deduplicated Mendeley split
    last = RUNS / TAG / "weights" / "last.pt"
    # an interrupted run still has its optimizer state in last.pt (a finished run has it stripped)
    if last.exists() and torch.load(last, map_location="cpu", weights_only=False).get("optimizer") is not None:
        print("resuming from", last)
        YOLO(str(last)).train(resume=True, workers=WORKERS, device=dev)
    else:
        YOLO("yolo11s.pt").train(data=str(DATA), imgsz=IMGSZ, epochs=EPOCHS, batch=BATCH, seed=SEED, device=dev,
                                 workers=WORKERS, project=str(RUNS), name=f"{TAG}", exist_ok=True, patience=30, plots=True)
    best = RUNS / TAG / "weights" / "best.pt"
    model = YOLO(str(best))

    # 2) in-domain test metrics (box level)
    m = model.val(data=str(DATA), split="test", imgsz=IMGSZ, device=dev, conf=0.001,
                  project=str(RUNS), name=f"{TAG}_test", exist_ok=True)
    summary = {"test_mAP50": float(m.box.map50), "test_mAP50_95": float(m.box.map),
               "test_precision": float(m.box.mp), "test_recall": float(m.box.mr)}
    print(summary)

    # 3) raw detections (low threshold) on Mendeley val/test -> calibration & evaluation for conformal risk control
    out_rows = []
    for split in ["val", "test"]:
        img_dir = DATA.parent / "images" / split
        for r in model.predict(source=str(img_dir), imgsz=IMGSZ, conf=0.001, rect=False, device=dev, stream=True, verbose=False):
            stem = Path(r.path).stem
            b = r.boxes
            for xywhn, c in zip(b.xywhn.tolist(), b.conf.tolist()):
                out_rows.append(["mendeley", split, stem, *xywhn, c])
    with open(RUNS / f"scores_mendeley_boxes_{TAG}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["source","split","image_id","cx","cy","w","h","conf"]); w.writerows(out_rows)

    # 4) external shift: ZNSM-iDB, image level (no boxes there) -> max score + top-k scores per image
    zrows = []
    for d in sorted(p for p in ZNSM.iterdir() if p.is_dir()):
        cat = d.name.split("_Microscope")[0].replace("_Seg", "")
        mic = "Microscope-" + d.name.split("Microscope-")[1][0]
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".bmp"))
        for f, r in predict_files(model, files, dev):
            cs = sorted(r.boxes.conf.tolist(), reverse=True)
            zrows.append([f.name, d.name, cat, mic, int(cat != "Without_bacilli"), len(cs),
                          cs[0] if cs else 0.0, json.dumps([round(x, 4) for x in cs[:50]])])
    with open(RUNS / f"scores_znsm_images_{TAG}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file","folder","category","microscope","positive","n_det","max_conf","top50_conf"]); w.writerows(zrows)

    json.dump(summary, open(RUNS / f"{TAG}_summary.json", "w"), indent=2)
    print("done ->", RUNS)

if __name__ == "__main__":
    main()
