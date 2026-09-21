"""Budgeted deferral queue.

A fixed fraction B of the stream can be sent to a human. For each rule and budget,
the script reports the precision of the deferral queue P(ambiguous ID | deferred),
the coverage of ambiguous faces, the share of shifted inputs in the queue and related
rates. Rules: nested one-dimensional bands on each scalar, two-dimensional UAR
(reject on H_epi, defer on H_ale) and two-dimensional L-UAR. Thresholds are fitted on
a random half and evaluated on the other half.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(__file__).rsplit("/", 1)[0])
from common import CORE5, OUT, SEV, ambiguous_mask, ent, feats, load_ens, load_single

BUDGETS = (0.03, 0.04, 0.05, 0.10, 0.20)
PREVALENCES = (0.05, 0.10, 0.25)


def build():
    ce = load_ens("none_s0")
    cs = load_single("none_s0")
    n_clean = len(ce["epistemic"])
    amb_clean, _ = ambiguous_mask(ce["soft"])
    conds = [f"{c}_s{s}" for c in CORE5 for s in SEV]
    es = [load_ens(c) for c in conds]
    ss = [load_single(c) for c in conds]
    cat = lambda f: np.concatenate([f(ce)] + [f(e) for e in es])
    n_ood = sum(len(e["epistemic"]) for e in es)
    return dict(
        H_ale=cat(lambda x: x["aleatoric"]),
        H_epi=cat(lambda x: x["epistemic"]),
        H_tot=cat(lambda x: ent(x["mean_prob"])),
        ens_invmax=cat(lambda x: 1 - x["mean_prob"].max(1)),
        single_invmax=np.concatenate([1 - cs["maxprob"]] + [1 - s["maxprob"] for s in ss]),
        F=np.concatenate([feats(ce)] + [feats(e) for e in es]),
        correct=cat(lambda x: (x["mean_prob"].argmax(1) == x["hard"])).astype(bool),
        is_ood=np.concatenate([np.zeros(n_clean, bool), np.ones(n_ood, bool)]),
        amb=np.concatenate([amb_clean, np.zeros(n_ood, bool)]),
        n_clean=n_clean)


def report(rej, dfr, is_ood, amb, corr, pi):
    """Prevalence-weighted rates: the pool is balanced, so ID and OOD rates are
    computed separately and recombined at the requested prevalence."""
    idm = ~is_ood
    acc = (~rej) & (~dfr)
    n_id, n_ood = max(idm.sum(), 1), max(is_ood.sum(), 1)
    p_def_id, p_def_ood = (dfr & idm).sum() / n_id, (dfr & is_ood).sum() / n_ood
    w_id, w_ood = (1 - pi) * p_def_id, pi * p_def_ood
    w_tot = w_id + w_ood
    p_def_amb = (dfr & idm & amb).sum() / n_id
    n_amb = max((amb & idm).sum(), 1)
    return {
        "defer rate": round(float(w_tot), 4),
        "defer-queue precision P(ambiguous ID | deferred)":
            round(float((1 - pi) * p_def_amb / w_tot), 4) if w_tot > 0 else None,
        "OOD contamination P(OOD | deferred)":
            round(float(w_ood / w_tot), 4) if w_tot > 0 else None,
        "ambiguous ID coverage P(deferred | ambiguous ID)":
            round(float((dfr & idm & amb).sum() / n_amb), 4),
        "accepted-set accuracy (ID only)":
            round(float(corr[acc & idm].mean()), 4) if (acc & idm).sum() else None,
        "accepted OOD rate": round(float((acc & is_ood).sum() / n_ood), 4),
        "ID retention (accept+defer)": round(float(((~rej) & idm).sum() / n_id), 4),
    }


def fit_1d_budget(s, is_ood, amb, corr, pi, B, ngrid=60):
    """Nested rule: reject if s>t2, defer if t1<s<=t2, subject to defer rate<=B.
    Chooses the (t1,t2) maximising defer-queue precision at the largest feasible
    ambiguous coverage -- i.e. the best possible use of the budget."""
    q = np.quantile(s, np.linspace(0, 1, ngrid))
    best = (-1, None)
    for i in range(ngrid):
        t2 = q[i]
        rej = s > t2
        for jj in range(i + 1):
            t1 = q[jj]
            dfr = (s > t1) & (~rej)
            r = report(rej, dfr, is_ood, amb, corr, pi)
            if r["defer rate"] > B or r["defer-queue precision P(ambiguous ID | deferred)"] is None:
                continue
            score = r["defer-queue precision P(ambiguous ID | deferred)"] * r["defer rate"]
            if score > best[0]:
                best = (score, (float(t1), float(t2)))
    return best[1]


def fit_2d_budget(sr, sd, is_ood, amb, corr, pi, B, ngrid=60):
    qr = np.quantile(sr, np.linspace(0, 1, ngrid))
    qd = np.quantile(sd, np.linspace(0, 1, ngrid))
    best = (-1, None)
    for tr in qr:
        rej = sr > tr
        for td in qd:
            dfr = (sd > td) & (~rej)
            r = report(rej, dfr, is_ood, amb, corr, pi)
            if r["defer rate"] > B or r["defer-queue precision P(ambiguous ID | deferred)"] is None:
                continue
            score = r["defer-queue precision P(ambiguous ID | deferred)"] * r["defer rate"]
            if score > best[0]:
                best = (score, (float(tr), float(td)))
    return best[1]


def main():
    d = build()
    rng = np.random.default_rng(7)
    n_clean, n_all = d["n_clean"], len(d["is_ood"])
    cl = rng.permutation(n_clean)
    od = rng.permutation(np.arange(n_clean, n_all))
    val = np.concatenate([cl[:n_clean // 2], od[:len(od) // 2]])
    tst = np.concatenate([cl[n_clean // 2:], od[len(od) // 2:]])
    mu, sd_ = d["F"][val].mean(0), d["F"][val].std(0) + 1e-9
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
        (d["F"][val] - mu) / sd_, d["is_ood"][val].astype(int))
    luar = clf.predict_proba((d["F"] - mu) / sd_)[:, 1]
    d["L-UAR score"] = luar

    v = lambda k: d[k][val]
    t = lambda k: d[k][tst]
    v_ood, v_amb, v_corr = d["is_ood"][val], d["amb"][val], d["correct"][val]
    t_ood, t_amb, t_corr = d["is_ood"][tst], d["amb"][tst], d["correct"][tst]

    scal = ["H_tot", "H_ale", "H_epi", "ens_invmax", "single_invmax", "L-UAR score"]
    out = {"note": __doc__.strip().splitlines()[0], "results": {}}
    for pi in PREVALENCES:
        for B in BUDGETS:
            key = f"pi={pi}, defer budget={B}"
            row = {}
            for name in scal:
                thr = fit_1d_budget(v(name), v_ood, v_amb, v_corr, pi, B)
                if thr is None:
                    continue
                t1, t2 = thr
                s = t(name)
                row[f"1D nested: {name}"] = report(s > t2, (s > t1) & (s <= t2),
                                                   t_ood, t_amb, t_corr, pi)
            thr = fit_2d_budget(v("H_epi"), v("H_ale"), v_ood, v_amb, v_corr, pi, B)
            if thr:
                tr, td = thr
                row["2D UAR (reject H_epi, defer H_ale)"] = report(
                    t("H_epi") > tr, (t("H_ale") > td) & (t("H_epi") <= tr),
                    t_ood, t_amb, t_corr, pi)
            thr = fit_2d_budget(v("L-UAR score"), v("H_ale"), v_ood, v_amb, v_corr, pi, B)
            if thr:
                tr, td = thr
                row["2D L-UAR (reject learned, defer H_ale)"] = report(
                    t("L-UAR score") > tr, (t("H_ale") > td) & (t("L-UAR score") <= tr),
                    t_ood, t_amb, t_corr, pi)
            out["results"][key] = row
            print(key, "done", flush=True)
    json.dump(out, open(OUT / "e1c_defer_budget_v2.json", "w"), indent=2, ensure_ascii=False)
    print("wrote", OUT / "e1c_defer_budget_v2.json")


if __name__ == "__main__":
    main()
