"""Split-conformal thresholds, the three-way rule and conformal risk control (CRC).

Notation follows the paper: alpha = target miss rate on positive images,
beta = target false-positive rate on negative images.
"""
import math

import numpy as np


# ---------------------------------------------------------------- thresholds
def lower_threshold(cal_pos, alpha):
    """tau_lo = k-th smallest calibration-positive score, k = floor(alpha (m + 1)).

    Guarantees P(score_test_pos < tau_lo) <= alpha for an exchangeable test positive.
    Returns -inf when k = 0 (no image can be declared negative).
    """
    v = np.sort(np.asarray(cal_pos, float))
    k = math.floor(alpha * (len(v) + 1))
    return float(v[k - 1]) if k >= 1 else -np.inf


def upper_threshold(cal_neg, beta):
    """tau_hi = k-th smallest calibration-negative score, k = ceil((1 - beta)(m + 1)).

    Guarantees P(score_test_neg > tau_hi) <= beta. Returns +inf when k > m.
    """
    v = np.sort(np.asarray(cal_neg, float))
    k = math.ceil((1 - beta) * (len(v) + 1))
    return float(v[k - 1]) if k <= len(v) else np.inf


def three_way_decision(scores, t_lo, t_hi):
    """-1 = negative (score < t_lo), +1 = positive (score > t_hi), 0 = refer to a microscopist.
    If t_hi < t_lo, t_hi is raised to t_lo."""
    s = np.asarray(scores, float)
    t_hi = max(t_hi, t_lo)
    return np.where(s < t_lo, -1, np.where(s > t_hi, 1, 0))


def simulate_three_way(pos, neg, alpha, beta=None, m=20, draws=10000, seed=0):
    """Repeated random calibration: m positives and m negatives calibrate, the rest are tested.

    Returns mean missed-positive rate, false-positive rate, share of positives and of
    negatives referred, and the share of draws in which t_hi was raised to t_lo.
    """
    beta = alpha if beta is None else beta
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    rng = np.random.default_rng(seed)
    klo = math.floor(alpha * (m + 1)); khi = math.ceil((1 - beta) * (m + 1))
    acc = np.zeros(5)
    for _ in range(draws):
        ip = rng.permutation(len(pos)); ineg = rng.permutation(len(neg))
        cp, tp = np.sort(pos[ip[:m]]), pos[ip[m:]]
        cn, tn = np.sort(neg[ineg[:m]]), neg[ineg[m:]]
        tlo = cp[klo - 1] if klo >= 1 else -np.inf
        thi_raw = cn[khi - 1] if khi <= m else np.inf
        thi = max(thi_raw, tlo)
        acc += [np.mean(tp < tlo), np.mean(tn > thi),
                np.mean((tp >= tlo) & (tp <= thi)), np.mean((tn >= tlo) & (tn <= thi)),
                float(thi_raw < tlo)]
    acc /= draws
    return dict(miss=acc[0], false_pos=acc[1], refer_pos=acc[2], refer_neg=acc[3], raised=acc[4])


# ------------------------------------------------- finite-sample (PAC) variants
def _binom_cdf(x, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, x + 1))


def pac_k_lower(alpha, m, delta=0.10):
    """Largest k with P(realised miss > alpha) <= delta, using miss ~ Beta(k, m - k + 1).
    P(Beta(k, m-k+1) > a) = P(Binomial(m, a) <= k - 1). Returns 0 if none exists."""
    ks = [k for k in range(1, m + 1) if _binom_cdf(k - 1, m, alpha) <= delta]
    return max(ks) if ks else 0


def pac_k_upper(beta, m, delta=0.10):
    """Smallest k with P(realised false-positive rate > beta) <= delta. Returns m + 1 if none."""
    ks = [k for k in range(1, m + 1) if _binom_cdf(m - k, m, beta) <= delta]
    return min(ks) if ks else m + 1


# ------------------------------------------------------ conformal risk control
def _iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0)); ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-12)


LAMBDAS = np.round(np.arange(0, 0.6001, 0.001), 3)


def crc_box_losses(gt_boxes, detections, lambdas=LAMBDAS, iou_thr=0.5):
    """Per-image loss curves L[i, j] = share of ground-truth bacilli of image i that are not
    covered by a detection with confidence >= lambdas[j] and IoU >= iou_thr.

    gt_boxes:   dict image_id -> list of (cx, cy, w, h)   (normalised YOLO format)
    detections: dict image_id -> list of (cx, cy, w, h, conf)
    L[:, 0] is the detector floor (bacilli reached by no detection at any threshold).
    """
    L = []
    for iid, gts in gt_boxes.items():
        dets = detections.get(iid, [])
        cov = np.array([max([d[4] for d in dets if _iou(g, d[:4]) >= iou_thr], default=-1.0) for g in gts])
        L.append([(cov < l).mean() for l in lambdas])
    return np.array(L)


def crc_split_eval(L, alphas=(0.1, 0.2), n_splits=2000, seed=0):
    """Random half/half splits: choose the largest lambda whose CRC bound
    (m/(m+1)) * mean_cal_loss + 1/(m+1) <= alpha, evaluate the mean loss on the other half.
    If no lambda is feasible, lambda = 0 is used (its loss is the detector floor).
    Returns {alpha: (mean test miss rate, share of feasible splits)} and the floor."""
    rng = np.random.default_rng(seed)
    out = {"floor": float(L[:, 0].mean())}
    for a in alphas:
        miss, feas = [], []
        for _ in range(n_splits):
            idx = rng.permutation(len(L)); c, t = idx[:len(L) // 2], idx[len(L) // 2:]
            m = len(c)
            ok = (m / (m + 1)) * L[c].mean(0) + 1 / (m + 1) <= a
            j = np.where(ok)[0].max() if ok.any() else 0
            feas.append(ok.any()); miss.append(L[t][:, j].mean())
        out[a] = (float(np.mean(miss)), float(np.mean(feas)))
    return out
