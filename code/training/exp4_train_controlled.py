"""
paper4 - Experiment 4: controlled comparison of detector size.
Trains YOLO11n with exactly the settings of the main YOLO11s runs (1,280 px, batch 4, 100 epochs,
patience 30, default augmentation), so that the two architectures differ only in size.
YOLO11s already has three seeds at these settings (runs/y11s1280, y11s1280_s1, y11s1280_s2).

Run from VS Code on your GPU, once per seed:
    python exp4_train_controlled.py 0
    python exp4_train_controlled.py 1
    python exp4_train_controlled.py 2
Requires:  pip install ultralytics pandas
Writes    <PAPER4_ROOT>/runs/y11n1280_s<seed>/...                       (weights, curves)
          <PAPER4_ROOT>/runs/scores_mendeley_boxes_y11n1280_s<seed>.csv
          <PAPER4_ROOT>/runs/scores_znsm_images_y11n1280_s<seed>.csv
          <PAPER4_ROOT>/runs/y11n1280_s<seed>_summary.json
An interrupted run resumes from last.pt when started again with the same seed.
Expected time on the RTX 3060: about 1.5-2 h per seed.
"""
import sys, csv, json
from pathlib import Path

ROOT = Path(__import__("os").environ.get("PAPER4_ROOT", "."))  # project root; set PAPER4_ROOT
DATA = ROOT / "data_clean" / "yolo_mendeley" / "data.yaml"
ZNSM = ROOT / "dataset" / "ZNSMiDB (2)"
RUNS = ROOT / "runs"
ARCH = "yolo11n.pt"
IMGSZ = 1280          # same as the YOLO11s runs
EPOCHS = 100
BATCH = 4             # same as the YOLO11s runs
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
TAG = f"y11n1280_s{SEED}"
WORKERS = 2
PRED_BATCH = 8


def predict_files(model, files, dev):
    for i in range(0, len(files), PRED_BATCH):
        chunk = files[i:i + PRED_BATCH]
        yield from zip(chunk, model.predict(source=[str(p) for p in chunk], imgsz=IMGSZ, conf=0.001, rect=False,
                                            device=dev, stream=True, verbose=False))


def main():
    import torch
    from ultralytics import YOLO
    dev = 0 if torch.cuda.is_available() else "cpu"
    print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    last = RUNS / TAG / "weights" / "last.pt"
    if last.exists() and torch.load(last, map_location="cpu", weights_only=False).get("optimizer") is not None:
        print("resuming from", last)
        YOLO(str(last)).train(resume=True, workers=WORKERS, device=dev)
    else:
        YOLO(ARCH).train(data=str(DATA), imgsz=IMGSZ, epochs=EPOCHS, batch=BATCH, seed=SEED, device=dev,
                         workers=WORKERS, project=str(RUNS), name=TAG, exist_ok=True, patience=30, plots=True)
    model = YOLO(str(RUNS / TAG / "weights" / "best.pt"))

    m = model.val(data=str(DATA), split="test", imgsz=IMGSZ, device=dev, conf=0.001,
                  project=str(RUNS), name=f"{TAG}_test", exist_ok=True)
    summary = {"test_mAP50": float(m.box.map50), "test_mAP50_95": float(m.box.map),
               "test_precision": float(m.box.mp), "test_recall": float(m.box.mr)}
    print(summary)

    rows = []
    for split in ["val", "test"]:
        for r in model.predict(source=str(DATA.parent / "images" / split), imgsz=IMGSZ, conf=0.001, rect=False,
                               device=dev, stream=True, verbose=False):
            for xywhn, c in zip(r.boxes.xywhn.tolist(), r.boxes.conf.tolist()):
                rows.append(["mendeley", split, Path(r.path).stem, *xywhn, c])
    with open(RUNS / f"scores_mendeley_boxes_{TAG}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["source", "split", "image_id", "cx", "cy", "w", "h", "conf"]); w.writerows(rows)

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
        w = csv.writer(f)
        w.writerow(["file", "folder", "category", "microscope", "positive", "n_det", "max_conf", "top50_conf"])
        w.writerows(zrows)

    json.dump(summary, open(RUNS / f"{TAG}_summary.json", "w"), indent=2)
    print("done ->", RUNS)


if __name__ == "__main__":
    main()
