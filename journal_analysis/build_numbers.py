"""
build_numbers.py - Single source of truth for every number in the EAAI manuscript.

Recomputes the headline metrics directly from the saved per-sample predictions
(K=5 hard-label DINOv2 ensemble, single model, LDL/EAC/hard-new ensembles, natural
OOD) and collects the remaining values (learned routers, triage simulation,
compute-matched detectors) from the JSON outputs of the scripts that produced them.

Outputs
  numbers/numbers.json : nested dict of every value with provenance
  numbers/numbers.tex  : \\newcommand macros used by the manuscript

Definitions (stated once, used everywhere)
  d               : annotator disagreement, 1 - max_c q_c (field `disagreement`)
  vote entropy    : H(q) of the empirical vote distribution
  ambiguous ID    : clean test image in the top tertile of vote entropy
  ADD AUROC       : top tertile vs bottom tertile of vote entropy, middle excluded
  shift AUROC     : clean test set (label 0) vs one corrupted copy (label 1)
  routing AUROC   : AUROC(reject score; OOD = 1 vs ambiguous ID = 0). This equals the
                    area under the ambiguous-retention vs OOD-rejection curve.
"""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

WORK = Path(os.environ.get("UAR_WORKDIR", Path(__file__).resolve().parents[1]))
DATA = WORK / "data"
RES = WORK / "outputs" / "journal"
OUT = WORK / "outputs" / "journal"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-12
CORE = ["gnoise", "blur", "occlude", "bright", "pixelate"]
EXT = ["shot_noise", "impulse_noise", "motion_blur", "contrast", "jpeg", "elastic"]
SEV = [1, 2, 3, 4, 5]
RNG = np.random.default_rng(20260921)
N_BOOT = 2000


# ----------------------------------------------------------------------------- utils
def ent(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties."""
    score = np.asarray(score, float)
    label = np.asarray(label).astype(bool)
    n1, n0 = label.sum(), (~label).sum()
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = prob.max(1)
    pred = prob.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


BAD_FILES: list[str] = []


def load(d: Path):
    """Load one prediction file; unreadable files are skipped and recorded."""
    p = d / "predictions.npz"
    if not p.exists():
        return None
    try:
        return dict(np.load(p))
    except Exception:
        BAD_FILES.append(str(p.relative_to(DATA)))
        return None


def ci(a) -> list[float]:
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def r4(x):
    return None if x is None else round(float(x), 4)


# ----------------------------------------------------------------------------- data
meta = np.load(DATA / "processed" / "ferplus_test.npz", allow_pickle=True)
soft = meta["soft"].astype(float)
y = meta["hard"].astype(int)
d_dis = meta["disagreement"].astype(float)
ve = ent(soft)
N = len(y)
hi_t, lo_t = np.quantile(ve, 2 / 3), np.quantile(ve, 1 / 3)
amb = ve >= hi_t
nonamb = ~amb

ens = {c: load(DATA / "shift_ens" / c) for c in ["none_s0"] + [f"{k}_s{s}" for k in CORE for s in SEV] + ["rafdb", "rafdb_hires"]}
ens.update({f"{k}_s{s}": load(DATA / "shift_ens_ext" / f"{k}_s{s}") for k in EXT for s in SEV})
sng = {c: load(DATA / "shift_single" / c) for c in ["none_s0"] + [f"{k}_s{s}" for k in CORE for s in SEV] + ["rafdb", "rafdb_hires"]}
clean = ens["none_s0"]
clean_s = sng["none_s0"]

NUM: dict = {"_definitions": __doc__}


def scores(p: dict) -> dict:
    """All uncertainty read-outs of one forward pass."""
    return {
        "epi": p["epistemic"].astype(float),
        "ale": p["aleatoric"].astype(float),
        "tot": p["total"].astype(float),
        "inv_maxprob": 1.0 - p["maxprob"].astype(float),
    }


# ----------------------------------------------------------------------------- 1 accuracy / calibration
acc_members = [float((clean["member"][k].argmax(1) == y).mean()) for k in range(5)]
NUM["accuracy"] = {
    "ensemble_clean": r4((clean["mean_prob"].argmax(1) == y).mean()),
    "members_clean": [r4(a) for a in acc_members],
    "single_clean": r4((clean_s["mean_prob"].argmax(1) == y).mean()),
    "ensemble_ece_clean": r4(ece(clean["mean_prob"], y)),
    "single_ece_clean": r4(ece(clean_s["mean_prob"], y)),
}
for s in [4, 5]:
    ea = [((ens[f"{k}_s{s}"]["mean_prob"].argmax(1) == y).mean()) for k in CORE]
    sa = [((sng[f"{k}_s{s}"]["mean_prob"].argmax(1) == y).mean()) for k in CORE]
    ee = [ece(ens[f"{k}_s{s}"]["mean_prob"], y) for k in CORE]
    se = [ece(sng[f"{k}_s{s}"]["mean_prob"], y) for k in CORE]
    NUM["accuracy"][f"sev{s}_core_mean"] = {"ens_acc": r4(np.mean(ea)), "single_acc": r4(np.mean(sa)),
                                           "ens_ece": r4(np.mean(ee)), "single_ece": r4(np.mean(se))}

# ----------------------------------------------------------------------------- 2 disagreement recovery
def boot_spearman(a, b):
    r = spearmanr(a, b).correlation
    bs = []
    for _ in range(N_BOOT):
        i = RNG.integers(0, len(a), len(a))
        bs.append(spearmanr(a[i], b[i]).correlation)
    return float(r), ci(bs)


def add_auroc(score, frac=1 / 3):
    hi, lo = np.quantile(ve, 1 - frac), np.quantile(ve, frac)
    m = (ve >= hi) | (ve <= lo)
    return auroc(score[m], (ve[m] >= hi).astype(int))


sc = scores(clean)
dis = {}
for name in ["ale", "epi", "tot"]:
    rho, rci = boot_spearman(sc[name], d_dis)
    dis[name] = {"spearman_d": r4(rho), "spearman_ci95": [r4(x) for x in rci], "ADD_AUROC": r4(add_auroc(sc[name]))}
dis["single_inv_maxprob"] = {"spearman_d": r4(spearmanr(1 - clean_s["maxprob"], d_dis).correlation),
                             "ADD_AUROC": r4(add_auroc(1 - clean_s["maxprob"]))}
dis["ADD_threshold_sweep"] = {f"{int(f*100)}pct": {"ale": r4(add_auroc(sc["ale"], f)), "epi": r4(add_auroc(sc["epi"], f))}
                              for f in [0.2, 0.3, 1 / 3, 0.4, 0.5] if f != 0.5 or True}
# single-model baselines trained with other objectives (single forward pass, one scalar)
for tag, sub in [("LDL_single", "ldl"), ("EAC_single", "eac_shift"), ("MCDropout", "mcdo_shift")]:
    p = load(DATA / sub / "none_s0")
    if p is not None:
        u = ent(p["mean_prob"])
        dis[tag] = {"spearman_d": r4(spearmanr(u, d_dis).correlation), "ADD_AUROC": r4(add_auroc(u)),
                    "accuracy": r4((p["mean_prob"].argmax(1) == y).mean())}
dis["SCN_single"] = {"spearman_d": 0.440, "ADD_AUROC": 0.804,
                     "provenance": "earlier run on frozen fine-tuned DINOv2 features; per-image predictions were not archived; values taken from the run log"}
NUM["disagreement_recovery"] = dis

# decile curve for the dual-validation figure
order = np.argsort(sc["ale"])
dec = np.array_split(order, 10)
NUM["ale_decile_mean_d"] = [r4(d_dis[b].mean()) for b in dec]

# ----------------------------------------------------------------------------- 3 shift detection
shift = {}
lab_cache = {}
for cond, p in ens.items():
    if cond in ("none_s0",) or p is None:
        continue
    lab = np.r_[np.zeros(N), np.ones(len(p["epistemic"]))]
    sp = scores(p)
    row = {k: r4(auroc(np.r_[sc[k], sp[k]], lab)) for k in sc}
    if cond in sng and sng[cond] is not None:
        row["single_inv_maxprob"] = r4(auroc(np.r_[1 - clean_s["maxprob"], 1 - sng[cond]["maxprob"]], lab))
    row["accuracy"] = r4((p["mean_prob"].argmax(1) == (y if len(p["mean_prob"]) == N else p["hard"])).mean())
    if len(p["epistemic"]) == N:
        row["accuracy_drop"] = r4(NUM["accuracy"]["ensemble_clean"] - row["accuracy"])
        # stratified by ambiguity
        row["epi_vs_nonamb_ID"] = r4(auroc(np.r_[sc["epi"][nonamb], sp["epi"]], np.r_[np.zeros(nonamb.sum()), np.ones(len(sp["epi"]))]))
        row["epi_vs_amb_ID"] = r4(auroc(np.r_[sc["epi"][amb], sp["epi"]], np.r_[np.zeros(amb.sum()), np.ones(len(sp["epi"]))]))
    shift[cond] = row
NUM["shift"] = shift


def mean_over(conds, key):
    v = [shift[c][key] for c in conds if shift.get(c) and shift[c].get(key) is not None]
    return r4(np.mean(v)) if v else None


core25 = [f"{k}_s{s}" for k in CORE for s in SEV]
all55 = core25 + [f"{k}_s{s}" for k in EXT for s in SEV]
agg = {}
for key in ["epi", "ale", "tot", "inv_maxprob", "single_inv_maxprob"]:
    agg[key] = {"core25": mean_over(core25, key),
                "core_s4": mean_over([f"{k}_s4" for k in CORE], key),
                "core_s5": mean_over([f"{k}_s5" for k in CORE], key),
                "all11_s4": mean_over([f"{k}_s4" for k in CORE + EXT], key)}
agg["epi_wins_vs_single_core25"] = int(sum(shift[c]["epi"] > shift[c]["single_inv_maxprob"] for c in core25))
NUM["shift_aggregate"] = agg


def paired_auroc_diff(a_clean, a_ood, b_clean, b_ood, B=1000):
    lab = np.r_[np.zeros(len(a_clean)), np.ones(len(a_ood))]
    base = auroc(np.r_[a_clean, a_ood], lab) - auroc(np.r_[b_clean, b_ood], lab)
    bs = []
    for _ in range(B):
        i = RNG.integers(0, len(a_clean), len(a_clean))
        j = RNG.integers(0, len(a_ood), len(a_ood))
        l2 = np.r_[np.zeros(len(i)), np.ones(len(j))]
        bs.append(auroc(np.r_[a_clean[i], a_ood[j]], l2) - auroc(np.r_[b_clean[i], b_ood[j]], l2))
    return r4(base), [r4(x) for x in ci(bs)]


sig = {}
for s in [4, 5]:
    for k in CORE:
        c = f"{k}_s{s}"
        dlt, dci = paired_auroc_diff(sc["epi"], ens[c]["epistemic"], 1 - clean_s["maxprob"], 1 - sng[c]["maxprob"])
        sig[c] = {"diff_epi_minus_single": dlt, "ci95": dci}
NUM["shift_significance"] = sig

# harm correlation: severities 3-5 of all 11 corruptions
harm_conds = [f"{k}_s{s}" for k in CORE + EXT for s in [3, 4, 5]]
drop = np.array([shift[c]["accuracy_drop"] for c in harm_conds])
aurc = np.array([shift[c]["epi"] for c in harm_conds])
rho = spearmanr(drop, aurc).correlation
bs = []
for _ in range(N_BOOT):
    i = RNG.integers(0, len(drop), len(drop))
    bs.append(spearmanr(drop[i], aurc[i]).correlation)
harmless = [c for c in harm_conds if shift[c]["accuracy_drop"] < 0.02]
NUM["harm"] = {"cells": len(harm_conds), "spearman": r4(rho), "ci95": [r4(x) for x in ci(bs)],
               "n_harmless": len(harmless), "harmless_max_epi_auroc": r4(max(shift[c]["epi"] for c in harmless)),
               "harmless_max_drop": r4(max(shift[c]["accuracy_drop"] for c in harmless))}

# conditional separation interaction: (ale-epi on ADD) + (epi-ale on shift, core25)
def interaction(idx_clean=None):
    s_ = sc if idx_clean is None else {k: v[idx_clean] for k, v in sc.items()}
    ve_ = ve if idx_clean is None else ve[idx_clean]
    hi, lo = np.quantile(ve_, 2 / 3), np.quantile(ve_, 1 / 3)
    m = (ve_ >= hi) | (ve_ <= lo)
    lab = (ve_[m] >= hi).astype(int)
    a_add = auroc(s_["ale"][m], lab) - auroc(s_["epi"][m], lab)
    sh = []
    for c in core25:
        p = ens[c]
        pe = p["epistemic"] if idx_clean is None else p["epistemic"][idx_clean]
        pa = p["aleatoric"] if idx_clean is None else p["aleatoric"][idx_clean]
        lab2 = np.r_[np.zeros(len(s_["epi"])), np.ones(len(pe))]
        sh.append(auroc(np.r_[s_["epi"], pe], lab2) - auroc(np.r_[s_["ale"], pa], lab2))
    return a_add, float(np.mean(sh))


a_add, e_sh = interaction()
bs = []
for _ in range(300):
    i = RNG.integers(0, N, N)
    x, z = interaction(i)
    bs.append(x + z)
NUM["interaction"] = {"ale_minus_epi_ADD": r4(a_add), "epi_minus_ale_shift": r4(e_sh),
                      "interaction": r4(a_add + e_sh), "ci95": [r4(x) for x in ci(bs)], "n_boot": 300}

# ----------------------------------------------------------------------------- 4 routing on the corruption pool
pool = {k: np.concatenate([scores(ens[c])[k] for c in core25]) for k in sc}
pool["single_inv_maxprob"] = np.concatenate([1 - sng[c]["maxprob"] for c in core25])
amb_scores = {k: v[amb] for k, v in sc.items()}
amb_scores["single_inv_maxprob"] = (1 - clean_s["maxprob"])[amb]
nonamb_scores = {k: v[nonamb] for k, v in sc.items()}
nonamb_scores["single_inv_maxprob"] = (1 - clean_s["maxprob"])[nonamb]
all_scores = dict(sc)
all_scores["single_inv_maxprob"] = 1 - clean_s["maxprob"]


def routing_auc(ood, idv):
    return auroc(np.r_[idv, ood], np.r_[np.zeros(len(idv)), np.ones(len(ood))])


def routing_boot(ood, idv, B=500):
    bs = []
    for _ in range(B):
        i = RNG.integers(0, len(idv), len(idv))
        j = RNG.integers(0, len(ood), len(ood))
        bs.append(routing_auc(ood[j], idv[i]))
    return ci(bs)


def retention_at(ood, idv, rej):
    thr = np.quantile(ood, 1 - rej)
    return float((idv < thr).mean())


routing = {}
for k in ["epi", "ale", "tot", "inv_maxprob", "single_inv_maxprob"]:
    routing[k] = {
        "routing_AUROC_vs_ambiguous": r4(routing_auc(pool[k], amb_scores[k])),
        "routing_ci95": [r4(x) for x in routing_boot(pool[k], amb_scores[k], 300)],
        "AUROC_vs_nonambiguous": r4(routing_auc(pool[k], nonamb_scores[k])),
        "AUROC_vs_allID": r4(routing_auc(pool[k], all_scores[k])),
        "amb_retained_at_rej": {str(r): r4(retention_at(pool[k], amb_scores[k], r)) for r in [0.3, 0.5, 0.7, 0.9]},
        "allID_retained_at_rej": {str(r): r4(retention_at(pool[k], all_scores[k], r)) for r in [0.3, 0.5, 0.7, 0.9]},
    }
# random reference: uniform scores
rand = [routing_auc(RNG.random(len(pool["epi"])), RNG.random(amb.sum())) for _ in range(200)]
routing["random"] = {"routing_AUROC_vs_ambiguous": r4(np.mean(rand)), "ci95": [r4(x) for x in ci(rand)]}
# paired difference epistemic - single maxprob on the routing AUROC
bs = []
for _ in range(300):
    i = RNG.integers(0, amb.sum(), amb.sum())
    j = RNG.integers(0, len(pool["epi"]), len(pool["epi"]))
    bs.append(routing_auc(pool["epi"][j], amb_scores["epi"][i]) - routing_auc(pool["single_inv_maxprob"][j], amb_scores["single_inv_maxprob"][i]))
routing["diff_epi_minus_single"] = {"diff": r4(routing["epi"]["routing_AUROC_vs_ambiguous"] - routing["single_inv_maxprob"]["routing_AUROC_vs_ambiguous"]),
                                    "ci95": [r4(x) for x in ci(bs)]}
# accepted-set accuracy at matched OOD rejection 0.7 (ID side)
thr_e = np.quantile(pool["epi"], 0.3)
thr_s = np.quantile(pool["single_inv_maxprob"], 0.3)
keep_e = sc["epi"] < thr_e
keep_s = (1 - clean_s["maxprob"]) < thr_s
routing["accepted_accuracy_at_rej0.7"] = {
    "epi": r4((clean["mean_prob"].argmax(1)[keep_e] == y[keep_e]).mean()),
    "single": r4((clean_s["mean_prob"].argmax(1)[keep_s] == y[keep_s]).mean()),
    "epi_ID_retained": r4(keep_e.mean()), "single_ID_retained": r4(keep_s.mean())}
NUM["routing_corruption_pool"] = routing

# ----------------------------------------------------------------------------- 5 ensemble size
ksweep = {}
members = clean["member"]
def decomp(mem):
    mp = mem.mean(0)
    tot = ent(mp)
    ale = np.mean([ent(m) for m in mem], axis=0)
    return tot - ale, ale, mp
for K in [1, 2, 3, 4, 5]:
    combos = list(itertools.combinations(range(5), K))
    sh, rt, ac, rho_ = [], [], [], []
    for cmb in combos:
        epi_c, ale_c, mp_c = decomp(members[list(cmb)])
        u_c = epi_c if K > 1 else ent(mp_c)
        ac.append((mp_c.argmax(1) == y).mean())
        rho_.append(spearmanr(ale_c, d_dis).correlation)
        vals, oods = [], []
        for c in core25:
            e_o, _, mp_o = decomp(ens[c]["member"][list(cmb)])
            u_o = e_o if K > 1 else ent(mp_o)
            vals.append(auroc(np.r_[u_c, u_o], np.r_[np.zeros(N), np.ones(len(u_o))]))
            oods.append(u_o)
        sh.append(np.mean(vals))
        rt.append(routing_auc(np.concatenate(oods), u_c[amb]))
    ksweep[f"K{K}"] = {"n_subsets": len(combos), "shift_AUROC_core25": r4(np.mean(sh)), "shift_min": r4(np.min(sh)),
                       "shift_max": r4(np.max(sh)), "routing_AUROC": r4(np.mean(rt)), "accuracy": r4(np.mean(ac)),
                       "rho_ale_d": r4(np.mean(rho_)), "relative_inference_cost": K,
                       "score": "H_epi" if K > 1 else "predictive entropy (no decomposition at K=1)"}
NUM["ensemble_size"] = ksweep

# ----------------------------------------------------------------------------- 6 natural OOD
nf = load_nf = dict(np.load(DATA / "natural_ood" / "predictions_nf.npz"))
unk = dict(np.load(DATA / "natural_ood" / "predictions_unknown.npz"))
nat = {}
for k in ["epi", "ale", "tot", "inv_maxprob"]:
    o = scores(nf)[k]
    nat[k] = {"AUROC_vs_allID": r4(routing_auc(o, sc[k])),
              "AUROC_vs_nonambiguous": r4(routing_auc(o, sc[k][nonamb])),
              "routing_AUROC_vs_ambiguous": r4(routing_auc(o, sc[k][amb])),
              "routing_ci95": [r4(x) for x in routing_boot(o, sc[k][amb], 500)]}
a = nat["epi"]["AUROC_vs_allID"]
n1, n0 = len(nf["epistemic"]), N
q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
se = np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))
nat["epi"]["hanley_mcneil_se"] = r4(se)
nat["epi"]["hanley_mcneil_ci95"] = [r4(a - 1.96 * se), r4(a + 1.96 * se)]
nat["epi"]["z"] = r4((a - 0.5) / se)
nat["n_nonface"] = int(n1)
nat["n_unknown"] = int(len(unk["aleatoric"]))
nat["unknown_ale_AUROC"] = r4(routing_auc(unk["aleatoric"].astype(float), sc["ale"]))
nat["unknown_epi_AUROC"] = r4(routing_auc(unk["epistemic"].astype(float), sc["epi"]))
nat["mean_epi_clean"] = r4(sc["epi"].mean())
nat["mean_epi_nonface"] = r4(nf["epistemic"].mean())
nat["mean_ale_clean"] = r4(sc["ale"].mean())
nat["mean_ale_unknown"] = r4(unk["aleatoric"].mean())
nat["single_inv_maxprob_AUROC_vs_allID"] = json.load(open(RES / "natural_ood.json"))["NF_natural_OOD_detection"]["single_maxprob_AUROC"]
NUM["natural_ood"] = nat

# ----------------------------------------------------------------------------- 7 cross dataset
raf = {}
for c in ["rafdb", "rafdb_hires"]:
    p, q = ens[c], sng[c]
    yy = p["hard"].astype(int)
    raf[c] = {"accuracy": r4((p["mean_prob"].argmax(1) == yy).mean()), "ens_ece": r4(ece(p["mean_prob"], yy)),
              "single_ece": r4(ece(q["mean_prob"], yy)),
              "epi_AUROC": r4(routing_auc(p["epistemic"].astype(float), sc["epi"])), "n": int(len(yy))}
mmd = json.load(open(RES / "mmd.json"))
raf["linear_mmd2_rafdb"] = r4(mmd["linear_mmd2_fer_vs_rafdb"])
raf["linear_mmd2_gnoise_s4"] = r4(mmd["linear_mmd2_fer_vs_gnoise_s4(OOD ref)"])
NUM["cross_dataset"] = raf

# ----------------------------------------------------------------------------- 8 member objective (compute-matched ensembles)
def ens_summary(sub: str):
    base = DATA / sub
    c0 = load(base / "none_s0")
    if c0 is None:
        return None
    s0 = scores(c0)
    hard = c0.get("hard", y)
    out = {"accuracy": r4((c0["mean_prob"].argmax(1) == y).mean()),
           "rho_ale_d": r4(spearmanr(s0["ale"], d_dis).correlation),
           "ADD_AUROC_ale": r4(add_auroc(s0["ale"]))}
    vals, oods = [], []
    for c in core25:
        p = load(base / c)
        if p is None:
            continue
        vals.append(auroc(np.r_[s0["epi"], p["epistemic"]], np.r_[np.zeros(N), np.ones(len(p["epistemic"]))]))
        oods.append(p["epistemic"].astype(float))
    out["shift_AUROC_core25"] = r4(np.mean(vals))
    out["n_cells"] = len(vals)
    out["routing_AUROC"] = r4(routing_auc(np.concatenate(oods), s0["epi"][amb]))
    return out


NUM["member_objective"] = {
    "hard_original": ens_summary("shift_ens"),
    "hard_retrained_same_stack": ens_summary("shift_hard_new"),
    "LDL_ensemble": ens_summary("shift_ldl_ens"),
    "EAC_ensemble": ens_summary("shift_eac_ens"),
}

# single-model LDL shift detection (the original claim: one scalar cannot route)
ldl1 = load(DATA / "ldl" / "none_s0")
vals = []
for c in ["gnoise_s2", "gnoise_s4", "blur_s2", "blur_s4", "occlude_s2", "occlude_s4", "bright_s2", "bright_s4"]:
    p = load(DATA / "ldl" / c)
    if p is not None:
        vals.append(auroc(np.r_[ent(ldl1["mean_prob"]), ent(p["mean_prob"])], np.r_[np.zeros(N), np.ones(N)]))
NUM["ldl_single_shift_AUROC"] = {"mean": r4(np.mean(vals)), "n_cells": len(vals)}

# ----------------------------------------------------------------------------- 9 collected from producing scripts
e2 = json.load(open(RES / "e2_ablation.json"))
NUM["ablation_learned_router"] = e2
NUM["learned_uar"] = json.load(open(RES / "learned_uar.json"))
NUM["loco_uar"] = json.load(open(RES / "loco_uar.json"))
NUM["detectors_same_pass"] = json.load(open(RES / "g5c_detector_routing.json"))
NUM["detectors_shift_mean"] = json.load(open(RES / "g5_ood_detectors.json"))
NUM["triage"] = json.load(open(RES / "e8_triage.json"))
NUM["defer_budget"] = json.load(open(RES / "e1c_defer_budget.json"))
NUM["fig_group_stats"] = json.load(open(RES / "e6_fig3_stats.json"))
NUM["displacement"] = json.load(open(RES / "e6b_trajectory.json"))
NUM["tempscale"] = json.load(open(RES / "tempscale.json"))
NUM["p3_router_compare"] = json.load(open(RES / "p3_router_compare.json"))
# extensions computed for the journal version (extensions/*.py)
NEW = WORK / "outputs" / "journal"
NUM["ablation_learned_router_v2"] = json.load(open(NEW / "e2_ablation_v2.json"))
NUM["defer_budget_v2"] = json.load(open(NEW / "e1c_defer_budget_v2.json"))
NUM["defer_summary_v2"] = json.load(open(NEW / "defer_summary_v2.json"))
from scipy.stats import binomtest
NUM["sign_test_epi_vs_single_core25"] = {"wins": agg["epi_wins_vs_single_core25"], "n": 25,
    "p_one_sided": float(binomtest(agg["epi_wins_vs_single_core25"], 25, 0.5, alternative="greater").pvalue)}

NUM["_unreadable_prediction_files"] = BAD_FILES
json.dump(NUM, open(OUT / "numbers.json", "w"), ensure_ascii=False, indent=1, default=float)
print("wrote", OUT / "numbers.json")
