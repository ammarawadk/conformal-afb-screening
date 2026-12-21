"""
paper4 - Step 2: same detector, trained with strong stain-colour and scale augmentation.
Only the augmentation differs from train_baseline.py (same data, split, seed, epochs).
Run from VS Code on your own GPU:   python train_stainaug.py
Requires:  pip install ultralytics pandas
Outputs go to <PAPER4_ROOT>/runs/ (weights, metrics, per-image score CSVs).
"""
import os, csv, glob, json
from pathlib import Path

ROOT = Path(__import__("os").environ.get("PAPER4_ROOT", "."))  # project root; set PAPER4_ROOT
DATA = ROOT / "data_clean" / "yolo_mendeley" / "data.yaml"
ZNSM = ROOT / "dataset" / "ZNSMiDB (2)"
RUNS = ROOT / "runs"
IMGSZ = 1024          # bacilli are small; do not train at 640
EPOCHS = 100
BATCH = 8             # lower to 4 if CUDA runs out of memory
SEED = 0
TAG = "stainaug"
# Augmentation (Ultralytics defaults in brackets): hue shift and saturation/brightness cover
# the stain-colour differences between labs; wider scale covers the different magnifications.
AUG = dict(hsv_h=0.10, hsv_s=0.90, hsv_v=0.50,   # [0.015, 0.7, 0.4]
           scale=0.70, degrees=10.0, flipud=0.5, # [0.5, 0.0, 0.0]
           mixup=0.05)                            # [0.0]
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
    model = YOLO("yolo11n.pt")
    model.train(data=str(DATA), imgsz=IMGSZ, epochs=EPOCHS, batch=BATCH, seed=SEED, device=dev,
                project=str(RUNS), name=f"{TAG}_yolo11n", exist_ok=True, patience=30, plots=True, **AUG)
    best = RUNS / f"{TAG}_yolo11n" / "weights" / "best.pt"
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
