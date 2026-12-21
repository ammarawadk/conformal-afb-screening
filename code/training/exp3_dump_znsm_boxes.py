"""
paper4 - Experiment 3: why does the maximum detection confidence rank Microscope 3 images below chance?
Saves EVERY detection box (not only its confidence) of each trained detector on the ZNSM-iDB images,
so that the field-stop edge and fixed dust specks can be tested afterwards without another GPU run,
and draws the highest-scoring negative images of Microscope 3 with their boxes.

Run from VS Code on your GPU:   python exp3_dump_znsm_boxes.py
Requires:  pip install ultralytics pandas pillow
Reads    <PAPER4_ROOT>/runs/<model>/weights/best.pt  and  <PAPER4_ROOT>/dataset/ZNSMiDB (2)/
Writes   <PAPER4_ROOT>/runs/exp3/boxes_znsm_<model>.csv     (one row per detection)
         <PAPER4_ROOT>/runs/exp3/top_negatives_<model>/*.png (Microscope 3, 12 highest-scoring negatives)
Nothing in dataset/ or the existing runs/ files is changed.
Expected time on the RTX 3060: about 10-20 min per model (3,519 images).
"""
import csv, json
from pathlib import Path

ROOT = Path(__import__("os").environ.get("PAPER4_ROOT", "."))  # project root; set PAPER4_ROOT
ZNSM = ROOT / "dataset" / "ZNSMiDB (2)"
RUNS = ROOT / "runs"
OUT = RUNS / "exp3"
MODELS = {                         # tag: (weights, input size used in training)
    "y11n":     (RUNS / "baseline_yolo11n" / "weights" / "best.pt", 1024),
    "stainaug": (RUNS / "stainaug_yolo11n" / "weights" / "best.pt", 1024),
    "y11s":     (RUNS / "y11s1280" / "weights" / "best.pt", 1280),
}
PRED_BATCH = 8
N_SHOW = 12


def znsm_files():
    for d in sorted(p for p in ZNSM.iterdir() if p.is_dir()):
        cat = d.name.split("_Microscope")[0].replace("_Seg", "")
        mic = "Microscope-" + d.name.split("Microscope-")[1][0]
        for f in sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".bmp")):
            yield f, d.name, cat, mic


def main():
    import torch
    from ultralytics import YOLO
    from PIL import Image, ImageDraw, ImageOps
    dev = 0 if torch.cuda.is_available() else "cpu"
    print("CUDA:", torch.cuda.is_available())
    OUT.mkdir(parents=True, exist_ok=True)
    files = list(znsm_files())

    for tag, (weights, imgsz) in MODELS.items():
        model = YOLO(str(weights))
        rows, best = [], []
        for i in range(0, len(files), PRED_BATCH):
            chunk = files[i:i + PRED_BATCH]
            res = model.predict(source=[str(c[0]) for c in chunk], imgsz=imgsz, conf=0.001, rect=False,
                                device=dev, verbose=False)
            for (f, folder, cat, mic), r in zip(chunk, res):
                h, w = r.orig_shape
                b = r.boxes
                confs = b.conf.tolist()
                for xywhn, c in zip(b.xywhn.tolist(), confs):
                    rows.append([folder, f.name, cat, mic, int(cat != "Without_bacilli"), w, h, *[round(v, 5) for v in xywhn], round(c, 5)])
                if mic == "Microscope-3" and cat == "Without_bacilli":
                    best.append((max(confs) if confs else 0.0, f, [(x, c) for x, c in zip(b.xyxy.tolist(), confs)]))
        with open(OUT / f"boxes_znsm_{tag}.csv", "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["folder", "file", "category", "microscope", "positive", "img_w", "img_h", "cx", "cy", "w", "h", "conf"])
            wr.writerows(rows)
        print(tag, "detections:", len(rows))

        # draw the highest-scoring negative images of Microscope 3 (red: conf >= 0.25, yellow: lower)
        sd = OUT / f"top_negatives_{tag}"
        sd.mkdir(exist_ok=True)
        for rank, (mx, f, boxes) in enumerate(sorted(best, key=lambda t: -t[0])[:N_SHOW], 1):
            im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")  # boxes are in the EXIF-rotated frame, as ultralytics reads it
            dr = ImageDraw.Draw(im)
            for (x1, y1, x2, y2), c in sorted(boxes, key=lambda t: -t[1])[:10]:
                col = (255, 0, 0) if c >= 0.25 else (255, 220, 0)
                dr.rectangle([x1 - 4, y1 - 4, x2 + 4, y2 + 4], outline=col, width=3)
                dr.text((x1, max(0, y1 - 14)), f"{c:.2f}", fill=col)
            im.save(sd / f"{rank:02d}_max{mx:.2f}_{f.stem}.png")
    print("done ->", OUT)


if __name__ == "__main__":
    main()
