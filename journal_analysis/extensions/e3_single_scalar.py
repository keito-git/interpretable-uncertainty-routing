"""What a single uncertainty scalar can and cannot do for routing.

For each scalar, reports the AUROC of shifted inputs against ambiguous and against
non-ambiguous clean faces, and the three-way outcome of nested-threshold rules at
matched rejection rates.
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, str(__file__).rsplit("/", 1)[0])
from common import (CORE5, OUT, SEV, ambiguous_mask, auroc, ent, load_ens,
                    load_single)


def main():
    ce = load_ens("none_s0")
    cs = load_single("none_s0")
    n_clean = len(ce["epistemic"])
    amb_clean, ve = ambiguous_mask(ce["soft"])
    conds = [f"{c}_s{s}" for c in CORE5 for s in SEV]
    es = [load_ens(c) for c in conds]
    ss = [load_single(c) for c in conds]

    def cat(f):
        return np.concatenate([f(ce)] + [f(e) for e in es])

    sc = {
        "H_epi (epistemic)": cat(lambda x: x["epistemic"]),
        "H_ale (aleatoric)": cat(lambda x: x["aleatoric"]),
        "H_tot (ensemble predictive entropy)": cat(lambda x: ent(x["mean_prob"])),
        "ens 1-maxprob": cat(lambda x: 1 - x["mean_prob"].max(1)),
        "single 1-maxprob": np.concatenate([1 - cs["maxprob"]] + [1 - s["maxprob"] for s in ss]),
    }
    n_ood = sum(len(e["epistemic"]) for e in es)
    is_ood = np.concatenate([np.zeros(n_clean, bool), np.ones(n_ood, bool)])
    amb = np.concatenate([amb_clean, np.zeros(n_ood, bool)])
    nonamb = (~is_ood) & (~amb)

    out = {"note": __doc__.strip().splitlines()[0]}

    # ---- (1) can the scalar tell an ambiguous ID face from a shifted input? --
    part1 = {}
    for name, s in sc.items():
        m_amb = amb | is_ood
        part1[name] = {
            "AUROC(OOD vs ambiguous ID)": round(auroc(s[m_amb], is_ood[m_amb].astype(int)), 4),
            "AUROC(OOD vs non-ambiguous ID)": round(
                auroc(s[nonamb | is_ood], is_ood[nonamb | is_ood].astype(int)), 4),
            "AUROC(OOD vs all ID)": round(auroc(s, is_ood.astype(int)), 4),
            "median on ambiguous ID": round(float(np.median(s[amb])), 4),
            "median on non-ambiguous ID": round(float(np.median(s[nonamb])), 4),
            "median on OOD": round(float(np.median(s[is_ood])), 4),
        }
    out["scalar_cannot_separate_ambiguity_from_shift"] = {
        "reading": ("0.5 means the scalar ranks ambiguous in-distribution faces "
                    "exactly like genuinely shifted inputs; below 0.5 means it "
                    "ranks them as MORE suspicious than the shifted inputs, so a "
                    "nested-threshold rule rejects them first."),
        "values": part1}

    # ---- (2) where do ambiguous ID faces land at matched OOD rejection? ------
    part2 = {}
    for rate in (0.5, 0.7):
        row = {}
        for name, s in sc.items():
            t2 = np.quantile(s[is_ood], 1 - rate)
            rej = s > t2
            # give the nested rule its best defer band: everything not rejected
            # and above the median of the remaining scores
            rest = s[(~rej)]
            t1 = np.quantile(rest, 0.5)
            dfr = (~rej) & (s > t1)
            row[f"1D nested: {name}"] = {
                "ambiguous ID -> Reject": round(float((rej & amb).sum() / amb.sum()), 4),
                "ambiguous ID -> Defer": round(float((dfr & amb).sum() / amb.sum()), 4),
                "ambiguous ID -> Accept": round(float(((~rej) & (~dfr) & amb).sum() / amb.sum()), 4),
                "non-ambiguous ID -> Accept": round(
                    float(((~rej) & (~dfr) & nonamb).sum() / nonamb.sum()), 4),
            }
        # 2-D UAR at the same OOD rejection rate, defer band matched in size
        se, sa = sc["H_epi (epistemic)"], sc["H_ale (aleatoric)"]
        te = np.quantile(se[is_ood], 1 - rate)
        rej = se > te
        ta = np.quantile(sa[~rej], 0.5)
        dfr = (~rej) & (sa > ta)
        row["2D UAR (reject on H_epi, defer on H_ale)"] = {
            "ambiguous ID -> Reject": round(float((rej & amb).sum() / amb.sum()), 4),
            "ambiguous ID -> Defer": round(float((dfr & amb).sum() / amb.sum()), 4),
            "ambiguous ID -> Accept": round(float(((~rej) & (~dfr) & amb).sum() / amb.sum()), 4),
            "non-ambiguous ID -> Accept": round(
                float(((~rej) & (~dfr) & nonamb).sum() / nonamb.sum()), 4),
        }
        part2[f"OOD rejection = {rate}"] = row
    out["three_way_outcome_at_matched_OOD_rejection"] = part2

    json.dump(out, open(OUT / "e3_single_scalar.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("wrote", OUT / "e3_single_scalar.json")


if __name__ == "__main__":
    main()
