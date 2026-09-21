"""Additional checks: relation between shift detection and accuracy loss, per-severity
comparison with single-model confidence, the conditional-separation interaction
statistic, compute-matched scores from the same forward pass, and the analytic
standard error for the natural out-of-distribution set.
"""
from __future__ import annotations
import json, sys
import numpy as np
sys.path.insert(0, str(__file__).rsplit("/", 1)[0])
from common import CORE5, EXT6, OUT, SEV, ambiguous_mask, auroc, ent, load_ens, load_single

RNG = np.random.default_rng(0)


def hanley_mcneil_se(a, n1, n0):
    q1 = a / (2 - a)
    q2 = 2 * a * a / (1 + a)
    return float(np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a))
                         / (n1 * n0)))


def main():
    ce = load_ens("none_s0"); cs = load_single("none_s0")
    amb, _ = ambiguous_mask(ce["soft"])
    c_epi, c_ale = ce["epistemic"], ce["aleatoric"]
    c_tot = ent(ce["mean_prob"]); c_inv = 1 - ce["mean_prob"].max(1)
    c_smx = 1 - cs["maxprob"]
    clean_acc = float((ce["mean_prob"].argmax(1) == ce["hard"]).mean())
    out = {}

    # ---------------- (A) is there anything to detect? --------------------- #
    rows = {}
    for c in CORE5 + EXT6:
        for s in (3, 4, 5):
            d = load_ens(f"{c}_s{s}")
            if d is None:
                continue
            acc = float((d["mean_prob"].argmax(1) == d["hard"]).mean())
            lab = np.concatenate([np.zeros(len(c_epi), int), np.ones(len(d["epistemic"]), int)])
            a = auroc(np.concatenate([c_epi, d["epistemic"]]), lab)
            rows[f"{c}_s{s}"] = {"accuracy": round(acc, 4),
                                 "accuracy drop vs clean": round(clean_acc - acc, 4),
                                 "epistemic OOD AUROC": round(a, 4)}
    drops = np.array([v["accuracy drop vs clean"] for v in rows.values()])
    aucs = np.array([v["epistemic OOD AUROC"] for v in rows.values()])
    from scipy.stats import spearmanr, pearsonr
    boot = []
    for _ in range(1000):
        i = RNG.integers(0, len(drops), len(drops))
        boot.append(spearmanr(drops[i], aucs[i]).statistic)
    out["A_shift_detection_tracks_actual_harm"] = {
        "note": ("If a corruption costs no accuracy there is no operational shift "
                 "to detect and a detector that fires on it would raise false alarms."),
        "spearman(accuracy drop, epistemic OOD AUROC)": round(float(spearmanr(drops, aucs).statistic), 4),
        "ci95": [round(float(np.percentile(boot, 2.5)), 4),
                 round(float(np.percentile(boot, 97.5)), 4)],
        "pearson": round(float(pearsonr(drops, aucs).statistic), 4),
        "harmless corruptions (accuracy drop < 2 points)": {
            k: v for k, v in rows.items() if v["accuracy drop vs clean"] < 0.02},
        "per_condition": rows}

    # ---------------- (B) occlusion across severities ---------------------- #
    occ = {}
    for c in ("occlude", "blur", "bright", "gnoise", "pixelate"):
        r = {}
        for s in SEV:
            d = load_ens(f"{c}_s{s}"); g = load_single(f"{c}_s{s}")
            lab = np.concatenate([np.zeros(len(c_epi), int), np.ones(len(d["epistemic"]), int)])
            a1 = auroc(np.concatenate([c_epi, d["epistemic"]]), lab)
            a2 = auroc(np.concatenate([c_smx, 1 - g["maxprob"]]), lab)
            acc = float((d["mean_prob"].argmax(1) == d["hard"]).mean())
            r[f"s{s}"] = {"epistemic": round(a1, 4), "single conf": round(a2, 4),
                          "epistemic wins": bool(a1 > a2), "ensemble accuracy": round(acc, 4)}
        occ[c] = r
    out["B_per_severity_vs_single_confidence"] = occ

    # ---------------- (C) interaction: each component wins its own task ---- #
    dis = np.load(str(__import__("common").DATA / "processed" / "ferplus_test.npz"),
                  allow_pickle=True)["disagreement"].astype(float)
    ve = ent(ce["soft"].astype(np.float64))
    hi, lo = np.quantile(ve, 2 / 3), np.quantile(ve, 1 / 3)
    m_add = (ve >= hi) | (ve <= lo)
    lab_add = (ve[m_add] >= hi).astype(int)
    ood_epi, ood_ale = [], []
    for c in CORE5:
        for s in SEV:
            d = load_ens(f"{c}_s{s}")
            ood_epi.append(d["epistemic"]); ood_ale.append(d["aleatoric"])
    ood_epi = np.concatenate(ood_epi); ood_ale = np.concatenate(ood_ale)
    lab_shift = np.concatenate([np.zeros(len(c_epi), int), np.ones(len(ood_epi), int)])

    def d_add(i):
        return (auroc(c_ale[m_add][i], lab_add[i]) - auroc(c_epi[m_add][i], lab_add[i]))

    def d_shift(ic, io):
        l = np.concatenate([np.zeros(len(ic), int), np.ones(len(io), int)])
        return (auroc(np.concatenate([c_epi[ic], ood_epi[io]]), l)
                - auroc(np.concatenate([c_ale[ic], ood_ale[io]]), l))

    n_add = int(m_add.sum())
    base_add = d_add(np.arange(n_add))
    base_shift = d_shift(np.arange(len(c_epi)), np.arange(len(ood_epi)))
    inter = []
    for _ in range(400):
        ia = RNG.integers(0, n_add, n_add)
        ic = RNG.integers(0, len(c_epi), len(c_epi))
        io = RNG.integers(0, len(ood_epi), len(ood_epi))
        inter.append(d_add(ia) + d_shift(ic, io))
    out["C_conditional_separation_interaction"] = {
        "note": ("Interaction = (aleatoric - epistemic) on the disagreement task "
                 "PLUS (epistemic - aleatoric) on the shift task. Positive and "
                 "significant means each component wins its OWN task, which is "
                 "exactly the conditional-separation claim."),
        "aleatoric - epistemic on disagreement (ADD AUROC)": round(base_add, 4),
        "epistemic - aleatoric on shift (AUROC)": round(base_shift, 4),
        "interaction": round(base_add + base_shift, 4),
        "interaction_ci95": [round(float(np.percentile(inter, 2.5)), 4),
                             round(float(np.percentile(inter, 97.5)), 4)],
        "significant": bool(np.percentile(inter, 2.5) > 0)}

    # ---------------- (D) compute-matched, within the same ensemble -------- #
    scores = {"epistemic": (c_epi, ood_epi)}
    o_tot, o_inv = [], []
    for c in CORE5:
        for s in SEV:
            d = load_ens(f"{c}_s{s}")
            o_tot.append(ent(d["mean_prob"])); o_inv.append(1 - d["mean_prob"].max(1))
    scores["ensemble predictive entropy"] = (c_tot, np.concatenate(o_tot))
    scores["ensemble 1-maxprob"] = (c_inv, np.concatenate(o_inv))
    scores["aleatoric"] = (c_ale, ood_ale)
    base = {k: round(auroc(np.concatenate([a, b]), lab_shift), 4) for k, (a, b) in scores.items()}
    cmp_ = {}
    for other in ("ensemble predictive entropy", "ensemble 1-maxprob", "aleatoric"):
        ds = []
        for _ in range(400):
            ic = RNG.integers(0, len(c_epi), len(c_epi))
            io = RNG.integers(0, len(ood_epi), len(ood_epi))
            l = np.concatenate([np.zeros(len(ic), int), np.ones(len(io), int)])
            a1, b1 = scores["epistemic"]; a2, b2 = scores[other]
            ds.append(auroc(np.concatenate([a1[ic], b1[io]]), l)
                      - auroc(np.concatenate([a2[ic], b2[io]]), l))
        cmp_[f"epistemic minus {other}"] = {
            "diff": round(float(np.mean(ds)), 4),
            "ci95": [round(float(np.percentile(ds, 2.5)), 4),
                     round(float(np.percentile(ds, 97.5)), 4)],
            "significant": bool(np.percentile(ds, 2.5) > 0)}
    out["D_compute_matched_within_the_same_ensemble"] = {
        "note": ("These four scores are read off the SAME 5-member ensemble in the "
                 "same forward pass, so parameter count and inference cost are "
                 "identical by construction; only the read-out differs."),
        "shift AUROC (all 5 core corruptions, all severities)": base,
        "paired bootstrap": cmp_}

    # ---------------- (E) analytic CI for the 176-sample natural OOD ------- #
    nat = json.load(open(__import__("common").DATA / "analysis_shift" / "natural_ood.json"))
    a = nat["NF_natural_OOD_detection"]["epistemic_AUROC"]
    n1, n0 = nat["n_NF_nonface"], nat["n_clean_test_faces"]
    se = hanley_mcneil_se(a, n1, n0)
    out["E_natural_OOD_sample_size"] = {
        "epistemic AUROC (non-face, n=176 vs 3563)": a,
        "Hanley-McNeil SE": round(se, 4),
        "approx 95% CI": [round(a - 1.96 * se, 4), round(a + 1.96 * se, 4)],
        "z vs chance": round((a - 0.5) / se, 2),
        "aleatoric AUROC on 81 'unknown' ambiguous faces":
            nat["unknown_ambiguous_check"]["aleatoric_AUROC"]}

    json.dump(out, open(OUT / "v3_additional_checks.json", "w"), indent=2, ensure_ascii=False)
    for k in ("A_shift_detection_tracks_actual_harm", "C_conditional_separation_interaction",
              "D_compute_matched_within_the_same_ensemble", "E_natural_OOD_sample_size"):
        v = dict(out[k])
        v.pop("per_condition", None)
        print(f"=== {k} ===")
        print(json.dumps(v, indent=1, ensure_ascii=False))
    print("=== B occlusion ===")
    print(json.dumps(out["B_per_severity_vs_single_confidence"]["occlude"], indent=1))


if __name__ == "__main__":
    main()
