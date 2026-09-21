"""
make_figures.py - Result figures for the EAAI manuscript.

Every plotted value is either read from numbers/numbers.json or recomputed from the
same saved predictions with the same definitions as build_numbers.py.
Fonts: Times New Roman (lab rule). Palette: Okabe-Ito, validated for CVD with
secondary encoding (marker and line style differ per series).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

WORK = Path(os.environ.get("UAR_WORKDIR", Path(__file__).resolve().parents[1]))
DATA = WORK / "data"
W = WORK / "outputs" / "journal"
FIG = W / "figures"
FIG.mkdir(parents=True, exist_ok=True)
NUM = json.load(open(W / "numbers.json"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.4,
    "grid.color": "#d9d9d9",
})
BLUE, VERM, GREEN, PINK, ORANGE, GREY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#6b6b6b"
EPS = 1e-12
CORE = ["gnoise", "blur", "occlude", "bright", "pixelate"]
EXT = ["shot_noise", "impulse_noise", "motion_blur", "contrast", "jpeg", "elastic"]
NICE = {"gnoise": "Gaussian noise", "blur": "Blur", "occlude": "Occlusion", "bright": "Brightness",
        "pixelate": "Pixelation", "shot_noise": "Shot noise", "impulse_noise": "Impulse noise",
        "motion_blur": "Motion blur", "contrast": "Contrast", "jpeg": "JPEG", "elastic": "Elastic"}


def ent(p):
    p = np.clip(p, EPS, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def load(d):
    return dict(np.load(d / "predictions.npz"))


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


meta = np.load(DATA / "processed" / "ferplus_test.npz", allow_pickle=True)
ve = ent(meta["soft"].astype(float))
d_dis = meta["disagreement"].astype(float)
amb = ve >= np.quantile(ve, 2 / 3)
clean = load(DATA / "shift_ens" / "none_s0")
clean_s = load(DATA / "shift_single" / "none_s0")
N = len(ve)

# ------------------------------------------------------------------ Fig. 3 disagreement
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"width_ratios": [1, 1.25]})
dec = NUM["ale_decile_mean_d"]
ax[0].plot(range(1, 11), dec, marker="o", ms=4.5, lw=1.4, color=BLUE)
ax[0].set_xticks(range(1, 11))
ax[0].set_xlabel(r"Decile of $H_{\mathrm{ale}}$ on clean test images")
ax[0].set_ylabel(r"Mean annotator disagreement $d$")
r = NUM["disagreement_recovery"]["ale"]
ax[0].text(0.04, 0.95, rf"Spearman $\rho$ = {r['spearman_d']:.3f}" + "\n" +
           rf"95% CI [{r['spearman_ci95'][0]:.3f}, {r['spearman_ci95'][1]:.3f}]",
           transform=ax[0].transAxes, va="top", fontsize=7.5)
ax[0].grid(axis="y")
ax[0].set_title("(a)", loc="left")

cor = np.concatenate([load(DATA / "shift_ens" / f"{k}_s4")["aleatoric"] for k in CORE]).astype(float)
groups = [("Clean, non-ambiguous", clean["aleatoric"][~amb], BLUE, "-"),
          ("Clean, ambiguous", clean["aleatoric"][amb], VERM, "--"),
          ("Corrupted, severity 4", cor, GREY, ":")]
for name, v, c, ls in groups:
    xs = np.sort(v)
    ax[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=c, ls=ls, lw=1.5,
               label=f"{name}, median {np.median(v):.3f}")
    ax[1].plot([np.median(v)], [0.5], marker="o", ms=4.5, color=c, zorder=4)
ax[1].axhline(0.5, color="#bbbbbb", lw=0.6)
ax[1].set_xlim(0, 1.3)
ax[1].set_ylim(0, 1.0)
ax[1].set_xlabel(r"Aleatoric uncertainty $H_{\mathrm{ale}}$")
ax[1].set_ylabel("Cumulative share of images")
ax[1].legend(frameon=False, loc="lower right")
ax[1].grid(alpha=0.6)
ax[1].set_title("(b)", loc="left")
fig.tight_layout()
save(fig, "fig3_disagreement")

# ------------------------------------------------------------------ Fig. 4 shift + harm
sh = NUM["shift"]
rows = CORE + EXT
M = np.array([[sh[f"{k}_s{s}"]["epi"] for s in range(1, 6)] for k in rows])
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={"width_ratios": [1.05, 1]})
im = ax[0].imshow(M, cmap="Blues", vmin=0.5, vmax=0.8, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax[0].text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                   color="white" if M[i, j] > 0.68 else "#222222")
ax[0].set_yticks(range(len(rows)))
ax[0].set_yticklabels([NICE[k] for k in rows])
ax[0].set_xticks(range(5))
ax[0].set_xticklabels([str(s) for s in range(1, 6)])
ax[0].set_xlabel("Corruption severity")
ax[0].spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax[0], fraction=0.05, pad=0.02)
cb.set_label(r"Shift AUROC of $H_{\mathrm{epi}}$", fontsize=8)
cb.outline.set_visible(False)
ax[0].set_title("(a)", loc="left")

cells = [f"{k}_s{s}" for k in rows for s in [3, 4, 5]]
x = np.array([sh[c]["accuracy_drop"] for c in cells]) * 100
yv = np.array([sh[c]["epi"] for c in cells])
core_mask = np.array([c.rsplit("_s", 1)[0] in CORE for c in cells])
ax[1].scatter(x[core_mask], yv[core_mask], s=22, color=BLUE, marker="o", label="Core corruptions", zorder=3,
              edgecolor="white", linewidth=0.5)
ax[1].scatter(x[~core_mask], yv[~core_mask], s=24, color=VERM, marker="s", label="Additional corruptions",
              zorder=3, edgecolor="white", linewidth=0.5)
ax[1].axvspan(-1, 2, color="#eeeeee", zorder=0)
ax[1].text(2.8, 0.797, "shaded: accuracy drop < 2 points", fontsize=7, color="#444444", va="top")
ax[1].axhline(0.5, color=GREY, lw=0.7, ls="--")
h = NUM["harm"]
ax[1].text(0.97, 0.05, rf"Spearman $\rho$ = {h['spearman']:.2f}" + "\n" +
           rf"95% CI [{h['ci95'][0]:.2f}, {h['ci95'][1]:.2f}]", transform=ax[1].transAxes,
           ha="right", va="bottom", fontsize=7.5)
ax[1].set_xlim(-1, 52)
ax[1].set_ylim(0.48, 0.8)
ax[1].set_xlabel("Ensemble accuracy drop from clean (points)")
ax[1].set_ylabel(r"Shift AUROC of $H_{\mathrm{epi}}$")
ax[1].legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.17))
ax[1].grid(axis="y")
ax[1].set_title("(b)", loc="left")
fig.tight_layout()
save(fig, "fig4_shift_harm")

# ------------------------------------------------------------------ Fig. 5 routing curves
def retention_curve(ood, idv, grid=np.linspace(0, 1, 101)):
    """Share of ambiguous in-distribution images kept at each OOD-rejection rate."""
    out = []
    for r in grid:
        if r <= 0:
            out.append(1.0)
            continue
        thr = np.quantile(ood, 1 - r)
        out.append(float((idv < thr).mean()))
    return grid, np.array(out)


core25 = [f"{k}_s{s}" for k in CORE for s in range(1, 6)]
ens_c = {c: load(DATA / "shift_ens" / c) for c in core25}
sng_c = {c: load(DATA / "shift_single" / c) for c in core25}
nf = dict(np.load(DATA / "natural_ood" / "predictions_nf.npz"))
series = [
    ("Epistemic $H_{\\mathrm{epi}}$", "epistemic", BLUE, "-", "o"),
    ("Predictive entropy $H_{\\mathrm{tot}}$", "total", GREEN, "--", "s"),
    ("Aleatoric $H_{\\mathrm{ale}}$", "aleatoric", PINK, "-.", "^"),
]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
for j, (title, pool_name) in enumerate([("(a) Corruption pool, 25 conditions", "corr"),
                                        ("(b) Natural pool, non-face images", "nat")]):
    for name, key, c, ls, mk in series:
        ood = (np.concatenate([ens_c[x][key] for x in core25]) if pool_name == "corr" else nf[key]).astype(float)
        idv = clean[key][amb].astype(float)
        g, rr = retention_curve(ood, idv)
        k2 = {"epistemic": "epi", "total": "tot", "aleatoric": "ale"}[key]
        auc = (NUM["routing_corruption_pool"][k2]["routing_AUROC_vs_ambiguous"] if pool_name == "corr"
               else NUM["natural_ood"][k2]["routing_AUROC_vs_ambiguous"])
        ax[j].plot(g, rr, color=c, ls=ls, lw=1.4, marker=mk, markevery=20, ms=4, label=f"{name}: {auc:.3f}")
    if pool_name == "corr":
        ood = np.concatenate([1 - sng_c[x]["maxprob"] for x in core25]).astype(float)
        g, rr = retention_curve(ood, (1 - clean_s["maxprob"][amb]).astype(float))
        auc = NUM["routing_corruption_pool"]["single_inv_maxprob"]["routing_AUROC_vs_ambiguous"]
        ax[j].plot(g, rr, color=ORANGE, ls=(0, (1, 1)), lw=1.4, marker="D", markevery=20, ms=3.5,
                   label=f"Single model, 1 $-$ max prob.: {auc:.3f}")
    ax[j].plot([0, 1], [1, 0], color=GREY, lw=0.8, ls="--", label="Random rejection: 0.500")
    ax[j].set_title(title, loc="left")
    ax[j].set_xlabel("Share of shifted inputs rejected")
    ax[j].grid(alpha=0.6)
    ax[j].legend(frameon=False, loc="upper right" if pool_name == "corr" else "lower left", fontsize=6.6,
                 title="Area under curve", title_fontsize=6.6)
ax[0].set_ylabel("Share of ambiguous faces retained")
fig.tight_layout()
save(fig, "fig5_routing")

# ------------------------------------------------------------------ Fig. 6 ensemble size
ks = NUM["ensemble_size"]
K = [1, 2, 3, 4, 5]
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
v = [ks[f"K{k}"]["shift_AUROC_core25"] for k in K]
lo = [ks[f"K{k}"]["shift_min"] for k in K]
hi = [ks[f"K{k}"]["shift_max"] for k in K]
ax[0].fill_between(K, lo, hi, color=BLUE, alpha=0.15, lw=0, label="Range over member subsets")
ax[0].plot(K, v, marker="o", color=BLUE, lw=1.4, ms=4.5, label="Mean over member subsets")
ax[0].set_ylabel("Shift AUROC, 25 conditions")
ax[0].set_title("(a)", loc="left")
ax[0].legend(frameon=False, loc="lower right")
v2 = [ks[f"K{k}"]["routing_AUROC"] for k in K]
ax[1].plot(K, v2, marker="s", color=VERM, lw=1.4, ms=4.5)
ax[1].set_ylabel("Routing AUROC")
ax[1].set_title("(b)", loc="left")
for a in ax:
    a.set_xticks(K)
    a.set_xticklabels([f"{k}\n({k}$\\times$)" for k in K])
    a.set_xlabel("Ensemble size $K$ (inference cost)")
    a.grid(axis="y")
fig.tight_layout()
save(fig, "fig6_ensemble_size")

# ------------------------------------------------------------------ Fig. 7 feature space (PCA)
def feats(p):
    m = p["member"].astype(float)
    mp = p["mean_prob"].astype(float)
    srt = np.sort(mp, 1)
    mem_ent = np.stack([ent(m[k]) for k in range(m.shape[0])])
    return np.stack([p["total"], p["aleatoric"], p["epistemic"], mp.max(1), srt[:, -1] - srt[:, -2],
                     m.max(2).std(0), mem_ent.std(0)], 1).astype(float)


rng = np.random.default_rng(0)
Fc = feats(clean)
Fo = np.concatenate([feats(load(DATA / "shift_ens" / f"{k}_s4")) for k in CORE])
Fo = Fo[rng.choice(len(Fo), 1500, replace=False)]
Fn = feats(nf)
Fall = np.concatenate([Fc, Fo, Fn])
mu, sd = Fall.mean(0), Fall.std(0) + 1e-9
Z = (Fall - mu) / sd
U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
P = (Z - Z.mean(0)) @ Vt[:2].T
expl = (S[:2] ** 2) / (S ** 2).sum()
nc, no = len(Fc), len(Fo)
Pc, Po, Pn = P[:nc], P[nc:nc + no], P[nc + no:]
fig, ax = plt.subplots(figsize=(3.8, 3.3))
ax.scatter(Po[:, 0], Po[:, 1], s=4, color=GREY, alpha=0.35, marker="o", lw=0, label="Corrupted, severity 4")
ax.scatter(Pc[~amb, 0], Pc[~amb, 1], s=4, color=BLUE, alpha=0.45, marker="o", lw=0, label="Clean, non-ambiguous")
ax.scatter(Pc[amb, 0], Pc[amb, 1], s=5, color=VERM, alpha=0.5, marker="s", lw=0, label="Clean, ambiguous")
ax.scatter(Pn[:, 0], Pn[:, 1], s=12, color=GREEN, alpha=0.9, marker="^", lw=0, label="Non-face images")
ax.set_xlabel(f"Principal component 1 ({expl[0]*100:.0f}% of variance)")
ax.set_ylabel(f"Principal component 2 ({expl[1]*100:.0f}% of variance)")
ax.legend(frameon=False, markerscale=2.2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7)
ax.grid(alpha=0.5)
fig.tight_layout()
save(fig, "fig7_feature_pca")
json.dump({"pca_explained": [float(e) for e in expl], "loadings_pc1": Vt[0].tolist(), "loadings_pc2": Vt[1].tolist(),
           "feature_order": ["H_tot", "H_ale", "H_epi", "mean_maxprob", "top2gap", "std_member_maxprob", "std_member_entropy"]},
          open(W / "pca.json", "w"), indent=1)
print("figures written to", FIG)
