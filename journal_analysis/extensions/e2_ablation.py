"""Feature ablation of the learned router (L-UAR).

The same logistic-regression router and held-out-degradation protocol are trained on
different feature sets (full L-UAR features, generic ensemble statistics without the
decomposed terms, single-model features, decomposed terms only, total entropy only),
and paired bootstrap intervals are reported for the differences.

Feature sets:
  S1 full L-UAR           H_tot, H_ale, H_epi, maxprob, top2gap, std_mem_maxp, std_mem_ent
  S2 generic ensemble     S1 without H_ale and H_epi
  S3 generic ensemble+    S2 plus three further member statistics
  S4 single model only    entropy, maxprob, top2gap of one member
  S5 decomposition only   H_ale, H_epi
  S6 total entropy only   H_tot
"""
from __future__ import annotations

import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(__file__).rsplit("/", 1)[0])
from common import (CORE5, OUT, SEV, ambiguous_mask, auroc, ent, load_ens,
                    load_single, retention_curve, curve_area, routing_auc)

TRAIN_CORR = ["gnoise", "blur", "occlude"]
TEST_CORR = ["bright", "pixelate"]


def all_feats(pred):
    """Superset of every feature any set uses; columns named in COLS."""
    m = pred["member"]                     # (K,N,C)
    mean_p = pred["mean_prob"]
    tot = ent(mean_p)
    ale = pred["aleatoric"]
    epi = pred["epistemic"]
    maxp = mean_p.max(1)
    srt = np.sort(mean_p, axis=1)
    top2gap = srt[:, -1] - srt[:, -2]
    mem_maxp = m.max(2)                    # (K,N)
    std_mem_maxp = mem_maxp.std(0)
    rng_mem_maxp = mem_maxp.max(0) - mem_maxp.min(0)
    mem_ent = np.stack([ent(m[k]) for k in range(m.shape[0])])
    std_mem_ent = mem_ent.std(0)
    cls_std = m.std(0)                     # (N,C)
    cls_std_mean = cls_std.mean(1)
    cls_std_max = cls_std.max(1)
    # single-member (no ensemble) view
    p0 = m[0]
    ent0 = ent(p0)
    maxp0 = p0.max(1)
    s0 = np.sort(p0, axis=1)
    gap0 = s0[:, -1] - s0[:, -2]
    return np.stack([tot, ale, epi, maxp, top2gap, std_mem_maxp, std_mem_ent,
                     rng_mem_maxp, cls_std_mean, cls_std_max,
                     ent0, maxp0, gap0], axis=1)


COLS = ["H_tot", "H_ale", "H_epi", "maxprob", "top2gap", "std_mem_maxp",
        "std_mem_ent", "rng_mem_maxp", "cls_std_mean", "cls_std_max",
        "ent0", "maxp0", "gap0"]
IDX = {c: i for i, c in enumerate(COLS)}

SETS = {
    "S1 full L-UAR":
        ["H_tot", "H_ale", "H_epi", "maxprob", "top2gap", "std_mem_maxp", "std_mem_ent"],
    "S2 no-decomposition (generic ensemble stats)":
        ["H_tot", "maxprob", "top2gap", "std_mem_maxp", "std_mem_ent"],
    "S3 generic-ensemble+ (richer, still no decomposition)":
        ["H_tot", "maxprob", "top2gap", "std_mem_maxp", "std_mem_ent",
         "rng_mem_maxp", "cls_std_mean", "cls_std_max"],
    "S4 single-model only (no ensemble)":
        ["ent0", "maxp0", "gap0"],
    "S5 decomposition only":
        ["H_ale", "H_epi"],
    "S6 total entropy only":
        ["H_tot"],
}


def gather(conds):
    Fs, ns = [], []
    for c in conds:
        d = load_ens(c)
        Fs.append(all_feats(d))
        ns.append(len(d["epistemic"]))
    return np.concatenate(Fs), ns


def run_protocol(train_corr, test_corr, seed=0, nboot=500):
    ce = load_ens("none_s0")
    cs = load_single("none_s0")
    n_clean = len(ce["epistemic"])
    amb_clean, _ = ambiguous_mask(ce["soft"])
    Fc = all_feats(ce)

    tr_conds = [f"{c}_s{s}" for c in train_corr for s in SEV]
    te_conds = [f"{c}_s{s}" for c in test_corr for s in SEV]
    Ftr_ood, _ = gather(tr_conds)
    Fte_ood, n_te = gather(te_conds)

    Xtr = np.concatenate([Fc, Ftr_ood])
    ytr = np.concatenate([np.zeros(n_clean), np.ones(len(Ftr_ood))])
    Xte = np.concatenate([Fc, Fte_ood])
    is_ood = np.concatenate([np.zeros(n_clean, int), np.ones(len(Fte_ood), int)])
    amb = np.concatenate([amb_clean, np.zeros(len(Fte_ood), bool)])

    # reference scalars on the same test pool
    epi_te = np.concatenate([ce["epistemic"]] +
                            [load_ens(c)["epistemic"] for c in te_conds])
    smx_te = np.concatenate([1 - cs["maxprob"]] +
                            [1 - load_single(c)["maxprob"] for c in te_conds])

    res, scores = {}, {}
    for name, cols in SETS.items():
        j = [IDX[c] for c in cols]
        a, b = Xtr[:, j], Xte[:, j]
        mu, sd = a.mean(0), a.std(0) + 1e-9
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit((a - mu) / sd, ytr)
        s = clf.predict_proba((b - mu) / sd)[:, 1]
        scores[name] = s
        x, y_amb, y_id = retention_curve(s, is_ood, amb)
        res[name] = {
            "routing_auc": round(routing_auc(s, is_ood, amb), 4),
            "all-ID retention AUC": round(curve_area(x, y_id), 4),
            "OOD detection AUROC": round(auroc(s, is_ood), 4),
            "n_features": len(cols),
            "weights": {c: round(float(w), 3) for c, w in zip(cols, clf.coef_[0])},
        }
    for name, s in [("REF threshold-UAR (epistemic)", epi_te),
                    ("REF single-model 1-maxprob", smx_te)]:
        x, y_amb, y_id = retention_curve(s, is_ood, amb)
        scores[name] = s
        res[name] = {"routing_auc": round(routing_auc(s, is_ood, amb), 4),
                     "all-ID retention AUC": round(curve_area(x, y_id), 4),
                     "OOD detection AUROC": round(auroc(s, is_ood), 4)}
    rng = np.random.default_rng(seed)
    rnd = rng.random(len(is_ood))
    x, y_amb, y_id = retention_curve(rnd, is_ood, amb)
    res["REF RANDOM"] = {"routing_auc": round(curve_area(x, y_amb), 4),
                         "all-ID retention AUC": round(curve_area(x, y_id), 4),
                         "OOD detection AUROC": round(auroc(rnd, is_ood), 4)}

    # paired bootstrap: S1 (with decomposition) vs S2 / S3 (without)
    boots = {}
    if nboot <= 0:
        return res, boots
    key_full = "S1 full L-UAR"
    pairs = [(key_full, o) for o in ["S2 no-decomposition (generic ensemble stats)",
                                     "S3 generic-ensemble+ (richer, still no decomposition)",
                                     "S4 single-model only (no ensemble)"]]
    pairs.append(("S5 decomposition only", "S6 total entropy only"))
    for key_full, other in pairs:
        d_auc, d_auroc = [], []
        for _ in range(nboot):
            ci = rng.integers(0, n_clean, n_clean)
            oi = rng.integers(n_clean, len(is_ood), len(is_ood) - n_clean)
            bi = np.concatenate([ci, oi])
            io = is_ood[bi]
            am = amb[bi]
            d_auc.append(routing_auc(scores[key_full][bi], io, am)
                         - routing_auc(scores[other][bi], io, am))
            d_auroc.append(auroc(scores[key_full][bi], io) - auroc(scores[other][bi], io))
        boots[f"{key_full}  minus  {other}"] = {
            "d_routing_auc": round(float(np.mean(d_auc)), 4),
            "d_routing_auc_ci95": [round(float(np.percentile(d_auc, 2.5)), 4),
                                   round(float(np.percentile(d_auc, 97.5)), 4)],
            "d_ood_auroc": round(float(np.mean(d_auroc)), 4),
            "d_ood_auroc_ci95": [round(float(np.percentile(d_auroc, 2.5)), 4),
                                 round(float(np.percentile(d_auroc, 97.5)), 4)],
        }
    return res, boots


def main():
    out = {}
    print("held-out-corruption protocol (train gnoise/blur/occlude -> test bright/pixelate)",
          flush=True)
    res, boots = run_protocol(TRAIN_CORR, TEST_CORR)
    out["held_out_unseen_corruptions"] = {"results": res, "paired_bootstrap": boots}
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    print(json.dumps(boots, indent=2, ensure_ascii=False), flush=True)
    json.dump(out, open(OUT / "e2_ablation_v2.json", "w"), indent=2, ensure_ascii=False)

    print("leave-one-corruption-out ...", flush=True)
    loco = {}
    for held in CORE5:
        tr = [c for c in CORE5 if c != held]
        r, _ = run_protocol(tr, [held], nboot=0)
        loco[held] = {k: v["routing_auc"] for k, v in r.items()}
        loco[held + " | OOD AUROC"] = {k: v["OOD detection AUROC"] for k, v in r.items()}
        print(held, json.dumps(loco[held], ensure_ascii=False), flush=True)
    keys = list(SETS.keys()) + ["REF threshold-UAR (epistemic)",
                                "REF single-model 1-maxprob", "REF RANDOM"]
    loco["MEAN over held-out"] = {
        k: round(float(np.mean([loco[h][k] for h in CORE5])), 4) for k in keys}
    out["leave_one_corruption_out"] = loco
    json.dump(out, open(OUT / "e2_ablation_v2.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(loco["MEAN over held-out"], indent=2, ensure_ascii=False))
    print("wrote", OUT / "e2_ablation_v2.json")


if __name__ == "__main__":
    main()
