import numpy as np


def auroc(pos, neg):
    """Mann-Whitney AUROC: P(score_pos > score_neg), ties counted as 1/2."""
    p = np.asarray(pos, float)[:, None]
    n = np.asarray(neg, float)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (p.size * n.size))
