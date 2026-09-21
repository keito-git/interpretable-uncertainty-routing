"""Common loaders and metrics for the journal-version analyses.

Reads the saved per-image prediction files read-only.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("UAR_WORKDIR", Path(__file__).resolve().parents[2])) / "data"
OUT = Path(os.environ.get("UAR_WORKDIR", Path(__file__).resolve().parents[2])) / "outputs" / "journal"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

EPS = 1e-12
CORE5 = ["gnoise", "blur", "occlude", "bright", "pixelate"]
EXT6 = ["shot_noise", "impulse_noise", "motion_blur", "contrast", "jpeg", "elastic"]
SEV = [1, 2, 3, 4, 5]


def ent(p):
    pc = np.clip(p, EPS, 1.0)
    return -np.sum(pc * np.log(pc), axis=-1)


def _npz(path: Path):
    p = path / "predictions.npz"
    return np.load(p) if p.exists() else None


def load_ens(cond: str):
    """cond is e.g. 'none_s0', 'gnoise_s4', 'jpeg_s3', 'rafdb'."""
    d = _npz(DATA / "shift_ens" / cond)
    if d is None:
        d = _npz(DATA / "shift_ens_ext" / cond)
    return d


def load_single(cond: str):
    return _npz(DATA / "shift_single" / cond)


def load_other(model: str, cond: str):
    return _npz(DATA / model / cond)


def decomp(member, K=None):
    m = member if K is None else member[:K]
    mean_p = m.mean(0)
    tot = ent(mean_p)
    ale = np.stack([ent(m[k]) for k in range(len(m))]).mean(0)
    epi = np.maximum(tot - ale, 0.0)
    return mean_p, tot, ale, epi


def feats(pred, member_idx=None):
    """L-UAR feature matrix. Columns:
    0 H_tot, 1 H_ale, 2 H_epi, 3 mean_maxprob, 4 top2gap,
    5 std_member_maxprob, 6 std_member_entropy
    """
    m = pred["member"]
    mean_p = pred["mean_prob"]
    tot = ent(mean_p)
    ale = pred["aleatoric"]
    epi = pred["epistemic"]
    maxp = mean_p.max(1)
    srt = np.sort(mean_p, axis=1)
    top2gap = srt[:, -1] - srt[:, -2]
    mem_maxp = m.max(2)
    std_mem_maxp = mem_maxp.std(0)
    mem_ent = np.stack([ent(m[k]) for k in range(m.shape[0])])
    std_mem_ent = mem_ent.std(0)
    return np.stack([tot, ale, epi, maxp, top2gap, std_mem_maxp, std_mem_ent], axis=1)


FEATNAMES = ["H_tot", "H_ale", "H_epi", "mean_maxprob", "top2gap",
             "std_mem_maxp", "std_mem_ent"]


def ambiguous_mask(soft, q=2 / 3):
    """Top-1/3 of the FERPlus annotator voting entropy = 'ambiguous' faces."""
    ve = ent(soft.astype(np.float64))
    return ve >= np.quantile(ve, q), ve


def retention_curve(reject_score, is_ood, amb, n_grid=400):
    """Sweep the rejection threshold; return (ood_rejection_rate,
    ambiguous-ID retention, all-ID retention) along the curve."""
    order = np.argsort(-reject_score)
    n = len(reject_score)
    n_ood = max(int(is_ood.sum()), 1)
    n_amb = max(int(amb.sum()), 1)
    n_id = max(int((~is_ood.astype(bool)).sum()), 1)
    ood_c = np.cumsum(is_ood[order])
    amb_c = np.cumsum(amb[order])
    id_c = np.cumsum(~is_ood[order].astype(bool))
    ks = np.unique(np.linspace(0, n, n_grid).astype(int))
    x = np.concatenate([[0.0], ood_c[ks[1:] - 1] / n_ood])
    y_amb = np.concatenate([[1.0], 1 - amb_c[ks[1:] - 1] / n_amb])
    y_id = np.concatenate([[1.0], 1 - id_c[ks[1:] - 1] / n_id])
    return x, y_amb, y_id


def curve_area(x, y):
    idx = np.argsort(x)
    return float(np.trapz(y[idx], x[idx]))


def routing_auc(reject_score, is_ood, amb):
    """The routing metric (ambiguous-ID retention vs
    OOD-rejection). Chance = 0.5, oracle = 1.0."""
    x, y_amb, _ = retention_curve(reject_score, is_ood, amb)
    return curve_area(x, y_amb)


def auroc(score, label):
    """Rank-based AUROC with proper tie handling (scipy rankdata = C speed)."""
    from scipy.stats import rankdata
    label = np.asarray(label)
    pos = label == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
