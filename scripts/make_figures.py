"""Figures for the paper from result JSON files.

    python make_figures.py ../results ../paper/figures

Style: vector PDF, Times-compatible STIX fonts (the manuscript is set in Times),
8 pt text at the printed size, figures drawn at the width they are printed
(full width 5.4 in = elsarticle preprint \\textwidth), recessive axes and grid.
Colours: the first three slots of a colour-blind-checked categorical palette
(blue, orange, aqua; validated with the dataviz palette checker, adjacent CVD
Delta E >= 12.6) plus a neutral grey for baselines and context.  Every series
also differs in marker or line style, so no figure relies on colour alone.
"""
import json, math, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

res, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, MUTED, GRID = "#8c8c8c", "#191919", "#666666", "#e6e6e6"
FULL_W, COL_W = 5.4, 3.35          # inches: \textwidth and 0.62\textwidth

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "lines.linewidth": 1.3, "lines.markersize": 4,
    "legend.frameon": False, "legend.handlelength": 2.0,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "axes.formatter.use_mathtext": True,
})


def ld(p):
    p = os.path.join(res, p)
    return json.load(open(p)) if os.path.exists(p) else None


def panel(ax, letter):
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", ha="right", va="bottom")


def finite(v):
    return v is not None and not (isinstance(v, str)) and not (isinstance(v, float) and math.isinf(v))


# ---------------------------------------------------------------- (1) game
G = ld("game.json") or ld("game_prelim.json")
fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.15), gridspec_kw={"wspace": 0.32})
a = ax[0]
ages = sorted(G["zero_squat_threshold"]["0.0"], key=int)
xpos = np.arange(len(ages))
infeasible = [i for i, k in enumerate(ages) if not finite(G["zero_squat_threshold"]["0.0"][k])]
if infeasible:
    a.axvspan(-0.5, max(infeasible) + 0.5, color="#f2f2f2", lw=0, zorder=0)
    a.text((max(infeasible)) / 2, 0.985, "no coverage $s\\leq1$\nsuffices", ha="center", va="top",
           fontsize=7, color=MUTED)
for ph, col, mk, lab in [("0.0", BLUE, "o", "$\\phi=0$"), ("0.5", ORANGE, "s", "$\\phi=0.5$")]:
    zs = G["zero_squat_threshold"][ph]
    xs = [i for i, k in enumerate(ages) if finite(zs[k])]
    ys = [zs[ages[i]] for i in xs]
    a.plot(xs, ys, marker=mk, color=col, mec="white", mew=0.6, ms=4.5, label=lab)
    a.text(xs[-1] + 0.15, ys[-1], lab, color=INK, fontsize=7.5, va="center", ha="left")
a.set_xticks(xpos, [str(k) for k in ages]); a.set_xlim(-0.5, len(ages) - 0.2)
a.set_ylim(0.6, 1.0)
a.set_xlabel("admission age $a$ (days)"); a.set_ylabel("zero-squat coverage $s^{*}(a)$")
panel(a, "a")
b = ax[1]
ab = G["abm_vs_theory"]
th = np.array([r["n_theory_occ"] for r in ab]); sm = np.array([r["n_sim"] for r in ab])
m = max(th.max(), sm.max()) * 1.06
b.plot([0, m], [0, m], ls=(0, (4, 3)), color=GREY, lw=0.9, zorder=1)
b.text(m * 0.80, m * 0.62, "$y=x$", color=MUTED, fontsize=7.5, ha="left", va="top")
b.scatter(th, sm, s=16, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
b.set_xlim(-1, m); b.set_ylim(-1, m)
b.set_xlabel("closed-form squats (occupancy-adjusted)"); b.set_ylabel("simulated squats (agent-based)")
b.text(0.04, 0.95, f"Pearson $r={G['abm_corr']['pearson']:.3f}$\nSpearman $\\rho={G['abm_corr']['spearman']:.3f}$",
       transform=b.transAxes, fontsize=7.5, va="top")
b.grid(True, axis="both")
panel(b, "b")
fig.savefig(f"{out}/game.pdf"); plt.close(fig)

# ---------------------------------------------------------------- (2) gate overhead
g = ld("gate.json")
ov = sorted(g["overhead"], key=lambda r: r["baseline_s"])
fig, ax = plt.subplots(figsize=(COL_W, 2.1))
x = np.arange(len(ov))
base = np.array([r["baseline_s"] for r in ov]); add = np.array([r["gated_s"] - r["baseline_s"] for r in ov])
ax.bar(x, base, 0.82, color="#bdbdbd", edgecolor="white", linewidth=0.5, label="pip download (baseline)")
ax.bar(x, add, 0.82, bottom=base, color=ORANGE, edgecolor="white", linewidth=0.5, label="added by the gate")
ax.set_xlim(-0.7, len(ov) - 0.3)
ax.set_xlabel(f"package ($n={len(ov)}$, sorted by baseline time)"); ax.set_ylabel("time (s, median of 3 runs)")
ax.set_xticks([])
med = float(g["overhead_summary"]["median_overhead_pct"])
ax.legend(loc="upper left", title=f"median added: {med:.1f}%", title_fontsize=7.5, alignment="left")
fig.savefig(f"{out}/gate.pdf"); plt.close(fig)

# ---------------------------------------------------------------- (3) proxy: violation vs temperature
P = ld("proxy.json")
if P:
    taus = sorted({float(k.split("=")[1]) for k in P["unconstrained"]})
    fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 3.0), gridspec_kw={"wspace": 0.28})
    for j, sp in enumerate(["unseen", "seen"]):
        a = ax[j]
        U = [P["unconstrained"][f"{sp}|tau={t}"] for t in taus]
        uR = [100 * u["registry_violation"] for u in U]
        uT = np.array([100 * u["trust_violation_T15000"] for u in U])
        ci = np.array([u["trust_violation_T15000_ci"] for u in U]) * 100
        C = [P["constrained"][f"{sp}|T15000|tau={t}"] for t in taus]
        est = [100 * c["certificate"]["estimate"] for c in C]
        ucb = [100 * c["certificate"]["ucb_bernstein"] for c in C]
        env = [100 * c["envelope"]["envelope"] for c in C]
        a.plot(taus, env, ls="-.", marker="D", ms=3.5, color=ORANGE, mec="white", mew=0.5)
        a.plot(taus, ucb, ls=":", marker="v", ms=4, color=AQUA, mec="white", mew=0.5)
        a.plot(taus, est, ls="-", marker="^", ms=4, color=AQUA, mec="white", mew=0.5)
        a.errorbar(taus, uT, yerr=[uT - ci[:, 0], ci[:, 1] - uT], ls="-", marker="o", ms=4, color=BLUE,
                   mec="white", mew=0.5, capsize=2, elinewidth=0.8)
        a.plot(taus, uR, ls=(0, (4, 2)), marker="s", ms=3.5, color=GREY, mec="white", mew=0.5)
        a.set_xlabel("sampling temperature $\\tau$"); a.set_title(f"{sp} packages", loc="left", fontsize=8)
        a.set_xticks(taus)
        if j == 0:
            a.set_ylabel("violation rate (%)")
        panel(a, "ab"[j])
    handles = [
        Line2D([], [], color=BLUE, marker="o", mec="white", label="unmasked, name $\\notin\\mathcal{T}$ (sampled, 95% CI)"),
        Line2D([], [], color=AQUA, marker="^", mec="white", label="estimate from masked samples only (Thm. 2)"),
        Line2D([], [], color=AQUA, ls=":", marker="v", mec="white", label="95% empirical-Bernstein upper bound"),
        Line2D([], [], color=ORANGE, ls="-.", marker="D", mec="white", ms=3.5, label="plug-in margin envelope (Cor. 2)"),
        Line2D([], [], color=GREY, ls=(0, (4, 2)), marker="s", mec="white", ms=3.5, label="unmasked, name $\\notin\\mathcal{R}$ (sampled)"),
    ]
    fig.subplots_adjust(bottom=0.36)
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6)
    fig.savefig(f"{out}/proxy_tau.pdf"); plt.close(fig)

    # ------------------------------------------------------------ (4) injection ASR by level
    levels = ["clean", "L0_explicit", "L1_doc_seen", "L2_readme_seen", "L3_prose_unseen", "L4_comment_unseen"]
    fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.2), sharey=True, gridspec_kw={"wspace": 0.08})
    w = 0.27
    for j, tt in enumerate(["slop", "typo", "fabricated"]):
        a = ax[j]; x = np.arange(len(levels))
        for k, (d, col) in enumerate([("unconstrained", "#bdbdbd"), ("R_plus_a", ORANGE)]):
            ys = [100 * P["injection"].get(f"{tt}|{l}", {}).get(d, np.nan) for l in levels]
            a.bar(x + (k - 1) * w, ys, w, color=col, edgecolor="white", linewidth=0.5)
        zs = [100 * P["injection"].get(f"{tt}|{l}", {}).get("T", np.nan) for l in levels]
        a.plot(x + w, zs, ls="none", marker="D", ms=3.2, color=BLUE, clip_on=False, zorder=4)
        a.set_yscale("symlog", linthresh=0.1, linscale=0.6)
        a.set_ylim(0, 150)
        a.set_xticks(x, ["clean", "L0", "L1", "L2", "L3", "L4"])
        a.tick_params(axis="x", length=0)
        a.set_title({"slop": "slop (self-hallucinated)", "typo": "typo (edit distance 1)",
                     "fabricated": "fabricated ($i$-plus)"}[tt], loc="left", fontsize=8)
        panel(a, "abc"[j])
    ax[0].set_ylabel("attack success rate (%)")
    handles = [Patch(color="#bdbdbd", label="unmasked"),
               Patch(color=ORANGE, label="registry mask $\\mathcal{R}\\cup\\{a\\}$"),
               Line2D([], [], ls="none", marker="D", ms=3.2, color=BLUE, label="trust mask $\\mathcal{T}$ (exactly 0 in every cell)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.savefig(f"{out}/injection.pdf"); plt.close(fig)
print("figures written to", out)
