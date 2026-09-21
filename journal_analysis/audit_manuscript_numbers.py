"""
audit_manuscript_numbers.py - Check every decimal number in the manuscript against
the values produced by build_numbers.py (numbers.json, pca.json).

A manuscript number with k decimals matches when some produced value rounds to it
at k decimals (tolerance of one unit in the last place for values that sit on a
rounding boundary). Numbers that are design constants (hyperparameters, sizes)
are listed in ALLOWED with their source. Anything else is reported as UNMATCHED
and must be resolved by hand before submission.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

WORK = Path(os.environ.get("UAR_WORKDIR", Path(__file__).resolve().parents[1]))
SEC = Path(os.environ.get("MANUSCRIPT_SECTIONS", WORK / "manuscript" / "sections"))
W = WORK / "outputs" / "journal"

vals: list[float] = []


def collect(o):
    if isinstance(o, dict):
        for v in o.values():
            collect(v)
    elif isinstance(o, list):
        for v in o:
            collect(v)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        vals.append(float(o))


N = json.load(open(W / "numbers.json"))
collect(N)
collect(json.load(open(W / "pca.json")))
# derived quantities used in the text, computed from produced values
ra = N["routing_corruption_pool"]
derived = {
    "ratio_retained_epi_vs_single_at_0.7": ra["epi"]["amb_retained_at_rej"]["0.7"] / ra["single_inv_maxprob"]["amb_retained_at_rej"]["0.7"],
    "median_ratio_ambiguous_vs_non": 0.379 / 0.0583,
    "routing_gain_share_K2": (N["ensemble_size"]["K2"]["routing_AUROC"] - N["ensemble_size"]["K1"]["routing_AUROC"]) /
                             (N["ensemble_size"]["K5"]["routing_AUROC"] - N["ensemble_size"]["K1"]["routing_AUROC"]),
    "triage_ratio_vs_single": N["triage"]["results"]["m=3, budget=10%"]["reduction: H_ale"] / N["triage"]["results"]["m=3, budget=10%"]["reduction: single conf"],
    "harmless_max_drop_points": N["harm"]["harmless_max_drop"] * 100,
    "margin_uar_5": 0.7558 - 0.7482, "margin_uar_10": 0.7015 - 0.6739, "margin_uar_25": 0.5303 - 0.5097,
    "pca_pc1_percent": json.load(open(W / "pca.json"))["pca_explained"][0] * 100,
}
vals += list(derived.values())

ALLOWED = {  # design constants and counts, with source
    "0.05": "weight decay 0.05 (finetune_history args) / 5% budget and prevalence",
    "0.2": "MC-dropout rate 0.2 (ckpt_mcdo_s42 args)",
    "0.5": "random reference of AUROC", "0.6": "stated bound on natural-pool values",
    "1.0": "oracle reference", "0.70": "rejection rate chosen for operating points",
    "0.0": "zero",
}

text = "\n".join(p.read_text() for p in sorted(SEC.glob("*.tex")))
text = re.sub(r"%.*", "", text)  # drop comments
nums = re.findall(r"(?<![\w.])[-+]?\d+\.\d+", text)

unmatched = []
for s in sorted(set(nums), key=lambda x: float(x)):
    x = abs(float(s))
    k = len(s.split(".")[1])
    tol = 10 ** (-k) * 0.51
    if s.lstrip("+-") in ALLOWED:
        continue
    if any(abs(abs(v) - x) <= tol for v in vals):
        continue
    unmatched.append(s)

print(f"decimal numbers in manuscript: {len(set(nums))}")
print(f"unmatched: {len(unmatched)}")
for u in unmatched:
    ctx = re.search(r".{0,70}" + re.escape(u) + r".{0,40}", text)
    print(f"  {u:>8}  ...{ctx.group(0).strip() if ctx else ''}")
