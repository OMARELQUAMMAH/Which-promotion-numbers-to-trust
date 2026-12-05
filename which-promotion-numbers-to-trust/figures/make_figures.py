# -*- coding: utf-8 -*-
"""
Created on Sat Dec  5 13:14:33 2026

@author: info
"""

# jrcs_figs_v3.py   (version 3, 4 Dec 2026: Figure 1 labels match manuscript v6 -- RQ2 asks whether concentration is
#                    stable; hypotheses described as fixed in advance. Figures 2 and 3 unchanged from v2.)
# Figures 1-3 of the JRCS paper "Which promotion numbers should a retailer trust?"
# Every number is typed from claude/ch6-results-ledger.md (sections 07, 09, 09 v2, 15, 17); the script checks
# the percentages against the ledger's log-point values before drawing.
# RUN (Anaconda Prompt), from the folder where you saved this file:   python jrcs_figs_v3.py
# OUTPUT: C:\Users\info\Desktop\PHD thesis\JRCS paper\  Figure_1.pdf/.png, Figure_2.pdf/.png, Figure_3.pdf/.png
#         (PDF = vector, for submission; PNG = 1000 dpi). Run time a few seconds; memory negligible.
import os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.environ.get("JRCS_FIG_TEST", r"C:\Users\info\Desktop\PHD thesis\JRCS paper")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
pct = lambda t: 100 * (math.exp(t) - 1)

# ---------------------------------------------------------------- check values
CHK = [("FRN top 10%, June (pooled stream)", 0.2709, 31.11), ("FRN rest, June", 0.1112, 11.77),
       ("Favorita top 10%, Jan-Apr", 0.9515, 158.96), ("Favorita rest, Jan-Apr", 0.4069, 50.21),
       ("Favorita top 10%, May-Aug", 0.8920, 144.01), ("Favorita rest, May-Aug", 0.4234, 52.71)]
print("CHECK VALUES (% = 100(exp(tau) - 1)):")
for n, t, p in CHK:
    ok = abs(pct(t) - p) < 0.01
    print(f"  {n:34s} tau {t:.4f} -> {pct(t):7.2f}%  typed {p:7.2f}%  {'OK' if ok else 'MISMATCH'}")
    assert ok, n
MSE = {"FRN": {"Never retrain": 0.083716, "Retrain when the detector says so": 0.083716, "Retrain weekly": 0.080162, "Validity gate": 0.080162},
       "Favorita": {"Never retrain": 2.037711, "Retrain when the detector says so": 2.037711, "Retrain weekly": 0.776271, "Validity gate": 0.772970}}
for ch in MSE:
    print(f"  {ch}: " + "; ".join(f"{k} {100 * (v / MSE[ch]['Retrain weekly'] - 1):+.2f}%" for k, v in MSE[ch].items()))
assert abs(100 * (MSE["Favorita"]["Never retrain"] / MSE["Favorita"]["Retrain weekly"] - 1) - 162.50) < 0.01
assert abs(100 * (MSE["Favorita"]["Validity gate"] / MSE["Favorita"]["Retrain weekly"] - 1) + 0.43) < 0.01

# ---------------------------------------------------------------- Figure 1: framework
fig, ax = plt.subplots(figsize=(7.2, 4.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis("off")
def box(x, y, w, h, title, sub, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec="#333333", lw=0.9))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=9.5, weight="bold")
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.8, color="#333333")
box(0.3, 3.6, 2.8, 1.3, "Explanation tool", "Which products respond?\n(effects by product)", "#dbe9f6")
box(3.6, 3.6, 2.8, 1.3, "Execution tool", "Live promotion effect\n(as sales arrive)", "#dbe9f6")
box(6.9, 3.6, 2.8, 1.3, "Adaptation tool", "When to retrain?\n(drift detection)", "#dbe9f6")
box(0.3, 1.2, 9.4, 1.0, "Common basis (RQ1)", "One sample, one coding of \u201cpromotion\u201d, explicit weighting of products", "#eeeeee")
box(0.3, 5.2, 3.0, 0.8, "Decision (RQ2)", "Plan by product group", "#fde9d9")
def arrow(a, b, label, xy, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.0, color="#333333", connectionstyle=f"arc3,rad={rad}"))
    ax.text(*xy, label, fontsize=7.6, ha="center", va="center", color="#7a1f1f")
arrow((3.1, 4.25), (3.6, 4.25), "", (0, 0))
ax.text(3.35, 3.35, "Interface 1:\nrankings in a\nlive tracker", fontsize=7.2, ha="center", va="top", color="#7a1f1f")
arrow((6.4, 4.25), (6.9, 4.25), "", (0, 0))
ax.text(6.65, 3.35, "Interface 3 (RQ3):\nkeeping live\nmodels valid", fontsize=7.2, ha="center", va="top", color="#7a1f1f")
arrow((1.7, 4.9), (1.7, 5.2), "", (0, 0)); ax.text(3.5, 5.6, "\u2190 Interface 2 (RQ2): is concentration stable enough to plan on?", fontsize=7.2, ha="left", va="center", color="#7a1f1f")
for x in (1.7, 5.0, 8.3):
    ax.add_patch(FancyArrowPatch((x, 2.2), (x, 3.6), arrowstyle="-|>", mutation_scale=10, lw=0.8, color="#888888", ls="--"))
ax.text(5.0, 0.55, "Evidence at every interface: real data (two grocery chains) \u00b7 null data (sales shuffled within product) \u00b7\nsimulations with a known truth \u00b7 36 hypotheses fixed in advance", ha="center", va="center", fontsize=7.8, style="italic", color="#444444")
fig.savefig(os.path.join(OUT, "Figure_1.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(OUT, "Figure_1.png"), dpi=1000, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: concentration on two chains
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1, 1.6]})
c_top, c_rest = "#1f5a96", "#9fb7d0"
# (a) FreshRetailNet, June (pooled stream; two-way 95% CIs)
a = axs[0]; t = [0.2709, 0.1112]; lo = [0.1716, 0.0816]; hi = [0.3702, 0.1408]
v = [pct(x) for x in t]; el = [pct(x) - pct(l) for x, l in zip(t, lo)]; eh = [pct(h) - pct(x) for x, h in zip(t, hi)]
a.bar([0, 1], v, color=[c_top, c_rest], yerr=[el, eh], capsize=3, width=0.6)
for i, x in enumerate(v): a.text(i, x / 2, f"+{x:.1f}%", ha="center", va="center", color="white" if i == 0 else "black", fontsize=8.5)
a.set_xticks([0, 1]); a.set_xticklabels(["Top 10%\n(51 products)", "Rest"]); a.set_ylabel("Effect of promotion on sales (%)")
a.set_title("(a) Main retailer: June\n(ranked on spring data)", fontsize=9)
# (b) Favorita: ranking period and later period (two-way 95% CIs for the later period)
b = axs[1]; x0 = [0, 1]; w = 0.36
p1 = [pct(0.9515), pct(0.4069)]; p2 = [pct(0.8920), pct(0.4234)]
se = [0.0334, 0.0123]; e2l = [pct(t_) - pct(t_ - 1.96 * s_) for t_, s_ in zip([0.8920, 0.4234], se)]; e2h = [pct(t_ + 1.96 * s_) - pct(t_) for t_, s_ in zip([0.8920, 0.4234], se)]
b.bar([x - w / 2 for x in x0], p1, w, color=["#7f9cbf", "#d3dde9"], label="Jan\u2013Apr (ranking period, in sample)")
b.bar([x + w / 2 for x in x0], p2, w, color=[c_top, c_rest], yerr=[e2l, e2h], capsize=3, label="May\u2013Aug (later period)")
for x, y in zip([x - w / 2 for x in x0], p1): b.text(x, y + 4, f"+{y:.0f}%", ha="center", fontsize=8)
for x, y, e in zip([x + w / 2 for x in x0], p2, e2h): b.text(x, y + e + 4, f"+{y:.0f}%", ha="center", fontsize=8, weight="bold")
b.set_xticks(x0); b.set_xticklabels(["Top 10%\n(75 products)", "Rest\n(671 products)"]); b.set_ylim(0, 190)
b.set_title("(b) Second chain: ranked on Jan\u2013Apr 2017", fontsize=9); b.legend(fontsize=7.5, frameon=False, loc="upper right")
fig.text(0.5, -0.04, "Bars: effect on sales, 100[exp(\u03c4) \u2212 1]. Error bars: 95% CIs clustered by store and product. Panel (a): pooled live tracker; "
         "panel (b): product slopes on fixed-effect residuals.", ha="center", fontsize=7, style="italic", color="#444444")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Figure_2.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(OUT, "Figure_2.png"), dpi=1000, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Figure 3: maintenance policies
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
pol = ["Never retrain", "Retrain when the detector says so", "Retrain weekly", "Validity gate"]
col = ["#b0b0b0", "#c0504d", "#4f81bd", "#2e7d32"]
for a, ch, title in ((axs[0], "FRN", "(a) Main retailer (weeks 2\u201313)"), (axs[1], "Favorita", "(b) Second chain (weeks 2\u201332)")):
    vals = [100 * (MSE[ch][p] / MSE[ch]["Retrain weekly"] - 1) for p in pol]
    a.barh(range(4), vals, color=col, height=0.6); a.axvline(0, color="#333333", lw=0.8)
    for i, x in enumerate(vals): a.text(max(x, 0) + max(vals) * 0.02, i, f"{x:+.1f}%", va="center", ha="left", fontsize=8)
    a.set_yticks(range(4)); a.set_yticklabels(pol if ch == "FRN" else [""] * 4); a.invert_yaxis()
    a.set_xlim(min(min(vals), 0) - max(vals) * 0.05, max(vals) * 1.3); a.set_title(title, fontsize=9)
fig.text(0.62, -0.02, "Next-week sales-model error relative to weekly retraining (%)", ha="center", fontsize=8)
fig.text(0.5, -0.09, "Mean squared error of the sales model on the following week, relative to retraining every week on the latest week.",
         ha="center", fontsize=7, style="italic", color="#444444")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Figure_3.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(OUT, "Figure_3.png"), dpi=1000, bbox_inches="tight"); plt.close(fig)
print("Saved Figure_1.pdf/.png, Figure_2.pdf/.png, Figure_3.pdf/.png in", OUT)