"""Annotation triage simulation.

Each test image starts with m randomly drawn votes; a budget of B images receives its
remaining votes. Quality is the mean Jensen-Shannon divergence to the full vote
distribution. Selection rules: H_ale, H_epi, H_tot, single-model confidence, random
and an oracle.
"""
from __future__ import annotations
import json, sys
import numpy as np
sys.path.insert(0, str(__file__).rsplit("/", 1)[0])
from common import DATA, OUT, ent, load_ens, load_single

EPS = 1e-12


def js(p, q):
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(np.clip(a, EPS, 1) * (np.log(np.clip(a, EPS, 1)) - np.log(np.clip(b, EPS, 1))), axis=-1)
    return np.maximum(0.5 * kl(p, m) + 0.5 * kl(q, m), 0) / np.log(2)


def main():
    meta = np.load(DATA / "processed" / "ferplus_test.npz", allow_pickle=True)
    votes = meta["votes"].astype(int)
    full = votes / votes.sum(1, keepdims=True)
    n, C = votes.shape
    ce = load_ens("none_s0")
    cs = load_single("none_s0")
    scores = {
        "H_ale (ours)": ce["aleatoric"],
        "H_epi": ce["epistemic"],
        "H_tot (ensemble entropy)": ent(ce["mean_prob"]),
        "1 - maxprob (single model)": 1 - cs["maxprob"],
    }
    out = {"n_images": int(n), "median votes per image": int(np.median(votes.sum(1))),
           "protocol": ("each image starts with m randomly drawn votes; B images "
                        "receive their remaining votes; quality = mean JS (bits) "
                        "to the full-vote distribution, lower is better"),
           "results": {}}
    for m in (3, 4):
        for frac in (0.1, 0.2, 0.3):
            B = int(frac * n)
            rows = {k: [] for k in list(scores) + ["random", "oracle (max JS gain)"]}
            base = []
            for rep in range(20):
                rng = np.random.default_rng(100 + rep)
                init = np.zeros_like(votes)
                for i in range(n):
                    tot = votes[i].sum()
                    pool = np.repeat(np.arange(C), votes[i])
                    take = rng.choice(pool, size=min(m, tot), replace=False)
                    init[i] = np.bincount(take, minlength=C)
                p_init = init / np.maximum(init.sum(1, keepdims=True), 1)
                j0 = js(p_init, full)
                base.append(float(j0.mean()))
                gain = j0 - js(full, full)          # = j0
                for k, s in scores.items():
                    sel = np.argsort(-s)[:B]
                    j = j0.copy(); j[sel] = 0.0
                    rows[k].append(float(j.mean()))
                sel = rng.permutation(n)[:B]
                j = j0.copy(); j[sel] = 0.0
                rows["random"].append(float(j.mean()))
                sel = np.argsort(-gain)[:B]
                j = j0.copy(); j[sel] = 0.0
                rows["oracle (max JS gain)"].append(float(j.mean()))
            out["results"][f"m={m}, budget={int(frac*100)}%"] = {
                "no re-annotation": round(float(np.mean(base)), 5),
                **{k: round(float(np.mean(v)), 5) for k, v in rows.items()},
                "H_ale vs random (relative error reduction)":
                    round(float(1 - (np.mean(base) - np.mean(rows["H_ale (ours)"]))
                                / max(np.mean(base) - np.mean(rows["random"]), 1e-9)) * -1 + 0, 5),
            }
            r = out["results"][f"m={m}, budget={int(frac*100)}%"]
            r["reduction: H_ale"] = round(r["no re-annotation"] - r["H_ale (ours)"], 5)
            r["reduction: random"] = round(r["no re-annotation"] - r["random"], 5)
            r["reduction: H_tot"] = round(r["no re-annotation"] - r["H_tot (ensemble entropy)"], 5)
            r["reduction: single conf"] = round(r["no re-annotation"] - r["1 - maxprob (single model)"], 5)
            r["reduction: oracle"] = round(r["no re-annotation"] - r["oracle (max JS gain)"], 5)
            r["H_ale / random"] = round(r["reduction: H_ale"] / max(r["reduction: random"], 1e-9), 3)
            r["fraction of oracle attained (H_ale)"] = round(
                r["reduction: H_ale"] / max(r["reduction: oracle"], 1e-9), 3)
            r.pop("H_ale vs random (relative error reduction)", None)
            print(f"m={m} B={int(frac*100)}%  H_ale={r['reduction: H_ale']:.4f} "
                  f"H_tot={r['reduction: H_tot']:.4f} single={r['reduction: single conf']:.4f} "
                  f"random={r['reduction: random']:.4f} oracle={r['reduction: oracle']:.4f} "
                  f"| H_ale/random={r['H_ale / random']}", flush=True)
    json.dump(out, open(OUT / "e8_triage.json", "w"), indent=2, ensure_ascii=False)
    print("wrote", OUT / "e8_triage.json")


if __name__ == "__main__":
    main()
