"""Image scores from detector outputs.

The image score is the mean of the k highest box confidences (k = 10 in the paper);
an image without detections scores 0.
"""
import json

import numpy as np
import pandas as pd


def topk_mean(confs, k=10):
    v = sorted((float(c) for c in confs), reverse=True)[:k]
    return float(np.mean(v)) if v else 0.0


def _parse(x):
    return json.loads(x) if isinstance(x, str) and x.strip() else []


def znsm_image_scores(scores_csv, audit_csv=None, k=10, clean=True):
    """Per-image scores on ZNSM-iDB.

    scores_csv: one row per image file with `top50_conf` (JSON list of the 50 highest confidences).
    audit_csv:  data/znsm_audit.csv; with clean=True only distinct, conflict-free,
                non-autofocus images are returned (the evaluation set of the paper).
    """
    s = pd.read_csv(scores_csv)
    s["key"] = s["folder"] + "/" + s["file"].astype(str)
    s["score"] = s["top50_conf"].apply(lambda x: topk_mean(_parse(x), k))
    if clean:
        a = pd.read_csv(audit_csv)
        kept = set(a.loc[a["status"] == "kept", "file"])
        s = s[s["key"].isin(kept) & ~s["category"].str.startswith("Autofocus")]
    # sorted by folder/file so that random calibration draws are reproducible
    return s.sort_values("key").reset_index(drop=True)


def mendeley_image_scores(boxes_csv, k=10):
    """Top-k image scores on the Mendeley validation/test images, indexed by (split, image_id)."""
    b = pd.read_csv(boxes_csv)
    return b.groupby(["split", "image_id"])["conf"].apply(lambda v: topk_mean(v, k))
