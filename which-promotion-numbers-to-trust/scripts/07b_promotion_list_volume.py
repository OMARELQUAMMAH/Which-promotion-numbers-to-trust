# -*- coding: utf-8 -*-
"""
Created on Sun Oct 25 18:11:46 2026

@author: info
"""

# ch6_07b_decision_explore_v3.py   (version 3, 25 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 07b: EXPLORATORY (post hoc). NOT pre-registered.
#   Requested by Omar on 24 Oct 2026 after seeing script 07's results; reported as exploratory.
#
# Question: in script 07's decision-value result, why does the stale spring ranking (R0) give about twice the
#   extra units of the June-stream rankings (R1 pooled, R2 stratified)? Bigger sellers, or bigger effects?
#
# 1. Reproduce script 07's valuation (15-25 June batch AIPW) and its selected sets exactly
#    (checks against ch6_07_results.json).
# 2. Volume vs effect. For a set S of products:
#       extra_S = B_S x G_S
#       B_S = sum over S of base_p     (predicted units without discount in 15-25 June: volume)
#       G_S = sum g_p base_p / B_S     (g_p = exp(tau_p) - 1: uplift per unit of volume: effect)
#    so the ratio of two rules = volume ratio x effect ratio (exact), and the log of the ratio splits into
#    a volume share and an effect share.
# 3. Reference rules (exploratory):
#       V1   top k by spring sales (28 March - 31 May; information available on 1 June)
#       MAX  top k by valuation extra units (in-sample maximum for k products)
# 4. Ranking reliability: Spearman of each ranking signal with the valuation effect tau_p and with volume;
#    split-half reliability of the June signals (odd vs even days of 4-14 June).
# 5. (new in v2) Concentration of volume: how much of each set's volume B and extra units come from its
#    largest products; each set's B and extra units without its 5 largest products; how skewed volume is
#    across all products. Sections 1-4 are unchanged from v1 and give the same numbers.
# v3 adds only a placebo run (python ch6_07b_decision_explore_v3.py placebo): the same steps on script 07's placebo
#    (sales shuffled within product, seed 42; true effect 0), using script 07's placebo outputs. It gives a null
#    reference for section 3 (how large the ranking correlations are when no product has any effect).
#    The main run of v3 is v2 unchanged (it reproduces every v2 number if v2's ch6_07b_results.json is present).
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN:  python ch6_07b_decision_explore_v3.py placebo     (the main run is not needed again: it equals v2)
# INPUTS (this folder): ch6_sample.parquet, ch6_07_scores.parquet, ch6_07_results.json (script 07, main run);
#     for the placebo run: ch6_07_scores_placebo.parquet, ch6_07_results_placebo.json (script 07, placebo run);
#     C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv
# OUTPUTS (this folder): ch6_07b_products.csv (one row per product), ch6_07b_rules.csv, ch6_07b_results.json,
#     ch6_07b_log.txt  <-- send me this file. The placebo run adds "_placebo" to every name (send ch6_07b_log_placebo.txt).
# CHECK VALUES: extra units of R0, R1, R2, hindsight and random equal script 07's saved results (to 0.5 units);
#   if v1's ch6_07b_results.json is in this folder, every v1 number is reproduced (checked, then overwritten).
#   Placebo run: the same checks against script 07's placebo results.
# Expected run time: about 2-5 minutes; memory about 3.5 GB (close other programs).
# ---------------------------------------------------------------

import os, sys, json, time, platform, gc, math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
import sklearn

VERSION = "ch6_07b_decision_explore_v3.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
EARLY = r"C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv"
EARLY_PRODUCT_COL = None; EARLY_EFFECT_COL = None
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]; EARLY = os.environ["CH6_TEST_EARLY"]
os.chdir(FOLDER)
CLIP = 0.01; RIDGE = 1.0; SEED = 42
SEL_LAST_DAY = 14; MIN_EVENTS_RANK = 30; N_RANDOM = 500        # as script 07
PLACEBO = len(sys.argv) > 1 and sys.argv[1].lower() == "placebo"
SUF = "_placebo" if PLACEBO else ""

LOG = open(f"ch6_07b_log{SUF}.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n"); LOG.flush()
def section(t):
    say(""); say("=" * 78); say(t); say("=" * 78)
CHECKS = []
def check(name, value, expected, tol=None):
    ok = (abs(float(value) - float(expected)) <= tol) if tol is not None else (value == expected)
    CHECKS.append({"check": name, "value": value, "expected": expected, "pass": bool(ok)})
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value}   (expected {expected}{'' if tol is None else f' +/- {tol}'})")
    return ok

RES = {"script": VERSION, "status": "EXPLORATORY (post hoc, not pre-registered)", "run": "placebo" if PLACEBO else "main", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__,
                   "numpy": np.__version__, "sklearn": sklearn.__version__}}
say(f"{VERSION}   EXPLORATORY (post hoc, not pre-registered)   {'PLACEBO RUN (sales shuffled within product)' if PLACEBO else 'main run'}   started {RES['started']}")
T0 = time.time()
R7 = json.load(open(f"ch6_07_results{SUF}.json", encoding="utf-8"))
V1RES = json.load(open(f"ch6_07b_results{SUF}.json", encoding="utf-8")) if os.path.exists(f"ch6_07b_results{SUF}.json") else None
if R7.get("run") != ("placebo" if PLACEBO else "main"): sys.exit(f"ch6_07_results{SUF}.json is not from script 07's {'placebo' if PLACEBO else 'main'} run.")
DV7 = {d["rule"]: d for d in R7["decision_value"]}

# =============================================================================
# 1. REBUILD SCRIPT 07's VALUATION AND SETS (code copied from script 07)
# =============================================================================
section("1. REPRODUCE SCRIPT 07's VALUATION AND SELECTED SETS")
df = pd.read_parquet("ch6_sample.parquet", columns=["order", "dt", "month", "product_id", "store_id", "first_category_id",
                     "second_category_id", "sale_amount", "T", "holiday_flag", "activity_flag", "precpt",
                     "avg_temperature", "avg_humidity", "avg_wind_level"])
N = len(df); check("S6 rows", N, 4_394_583)
if PLACEBO:                                                 # exactly script 07's placebo shuffle (seed 42)
    g_ = df["product_id"].to_numpy(); pos = np.argsort(g_, kind="stable")
    perm = np.lexsort((np.random.default_rng(SEED).random(N), g_))
    v_ = df["sale_amount"].to_numpy().copy(); new = np.empty_like(v_); new[pos] = v_[perm]
    check("placebo: shuffle stays within product", int((g_[pos] != g_[perm]).sum()), 0)
    df["sale_amount"] = new; del g_, pos, perm, v_, new
    say("  PLACEBO: sale_amount shuffled within product as in script 07; true effect 0 for every product")
Yu = df["sale_amount"].to_numpy(float); Yl = np.log1p(np.maximum(Yu, 0.0)); Tall = df["T"].to_numpy().astype(int)
def build_X():
    c1 = pd.factorize(df["first_category_id"], sort=True)[0]; L1 = int(c1.max()) + 1
    dow = pd.to_datetime(df["dt"]).dt.dayofweek.to_numpy()
    k = 6 + (L1 - 1) + 6 + 5
    X = np.empty((N, k), dtype=np.float64)
    for j, c in enumerate(["holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]):
        X[:, j] = df[c].to_numpy(dtype=np.float64)
    col = 6
    for lev in range(1, L1): X[:, col] = (c1 == lev); col += 1
    for d_ in range(1, 7): X[:, col] = (dow == d_); col += 1
    def past_mean(key, v):
        g = pd.Series(v).groupby(key.to_numpy()); return ((g.cumsum() - v) / g.cumcount().replace(0, np.nan)).to_numpy()
    pp = past_mean(df["product_id"], Yu); ps = past_mean(df["store_id"], Yu); pdisc = past_mean(df["product_id"], Tall.astype(float))
    X[:, col] = np.nan_to_num(pp); X[:, col + 1] = np.nan_to_num(ps); X[:, col + 2] = np.nan_to_num(pdisc)
    X[:, col + 3] = ~np.isnan(pp); X[:, col + 4] = ~np.isnan(ps)
    return X
Xall = build_X(); check("covariates (Chapter 4)", Xall.shape[1], 45)
month = df["month"].to_numpy()
J = np.where(month == 6)[0]; check("June rows (1-25 June)", len(J), 1_220_734)
X = Xall[J].copy(); del Xall; gc.collect()
T = Tall[J]; Y = Yl[J]
prod = df["product_id"].to_numpy()[J]; dom = pd.to_datetime(df["dt"]).dt.day.to_numpy()[J]
subcat_of = df.groupby("product_id")["second_category_id"].agg(lambda v: v.mode().iloc[0])
order_J = df["order"].to_numpy()[J]
sp = month < 6                                             # spring rows: 28 March - 31 May
spring_sales = pd.Series(Yu[sp]).groupby(df["product_id"].to_numpy()[sp]).sum()
spring_rows = pd.Series(Yu[sp]).groupby(df["product_id"].to_numpy()[sp]).size()
del df; gc.collect()

e = pd.read_csv(EARLY); cols = {c.lower(): c for c in e.columns}
pc = EARLY_PRODUCT_COL or cols.get("product_id") or next((c for c in e.columns if "product" in c.lower()), None)
ec = EARLY_EFFECT_COL
if ec is None:
    for nm in ["tau", "tau_hat", "effect", "estimate", "uplift_10pct", "uplift"]:
        if nm in cols: ec = cols[nm]; break
if pc is None or ec is None: sys.exit("Set EARLY_PRODUCT_COL / EARLY_EFFECT_COL at the top.")
e = e[[pc, ec]].rename(columns={pc: "product_id", ec: "tau_spring"}).dropna()
nR = len(e); check("Chapter 3 early part: ranked products", nR, 508)
e = e.sort_values("tau_spring", ascending=False).reset_index(drop=True)
kH = int(math.ceil(0.10 * nR))
high_P = set(e["product_id"].head(kH).astype(int))

S7 = pd.read_parquet(f"ch6_07_scores{SUF}.parquet", columns=["order", "day", "product_id", "psi_A1", "psi_A2_persistence"])
check(f"ch6_07_scores{SUF}.parquet rows in June order", int((S7["order"].to_numpy() != order_J).sum()), 0)
P1 = S7["psi_A1"].to_numpy(np.float64); P2 = S7["psi_A2_persistence"].to_numpy(np.float64)
start = int(R7["score_start_day"])

val = dom > SEL_LAST_DAY; iv = np.where(val)[0]
Xv, Tv, Yv = X[iv], T[iv], Y[iv]
pi = np.zeros(len(iv)); mu0 = np.zeros(len(iv)); mu1 = np.zeros(len(iv))
for tr, te in KFold(5, shuffle=True, random_state=SEED).split(Xv):                  # as script 07
    sc = StandardScaler().fit(Xv[tr]); a_, b_ = sc.transform(Xv[tr]), sc.transform(Xv[te])
    pi[te] = LogisticRegression(max_iter=2000).fit(a_, Tv[tr]).predict_proba(b_)[:, 1]
    mu0[te] = Ridge(alpha=RIDGE).fit(a_[Tv[tr] == 0], Yv[tr][Tv[tr] == 0]).predict(b_)
    mu1[te] = Ridge(alpha=RIDGE).fit(a_[Tv[tr] == 1], Yv[tr][Tv[tr] == 1]).predict(b_)
pic = np.clip(pi, CLIP, 1 - CLIP)
psi_v = Tv * (Yv - mu1) / pic - (1 - Tv) * (Yv - mu0) / (1 - pic) + mu1 - mu0
V = pd.DataFrame({"p": prod[iv], "psi": psi_v, "base": np.exp(mu0)}).groupby("p").agg(tau=("psi", "mean"), base=("base", "sum"), n=("psi", "size"))
V["g"] = np.exp(V["tau"]) - 1; V["extra"] = V["g"] * V["base"]
def pick(p, sel_mask):
    ok = ~np.isnan(p) & sel_mask
    s_ = pd.DataFrame({"p": prod[ok], "psi": p[ok]}).groupby("p")["psi"].agg(["mean", "size"])
    s_ = s_[s_["size"] >= MIN_EVENTS_RANK].sort_values("mean", ascending=False)
    return set(s_.index[:kH].astype(int)), s_
selw = (dom >= start) & (dom <= SEL_LAST_DAY)
R1, sel1 = pick(P1, selw); R2, sel2 = pick(P2, selw)
SETS = {"R0 stale spring ranking": set(int(x) for x in high_P), "R1 pooled stream, June": R1, "R2 stratified streams, June": R2,
        "hindsight (top k on the valuation estimates)": set(V.sort_values("tau", ascending=False).index[:kH].astype(int))}
rng = np.random.default_rng(SEED)
RAND = [rng.choice(V.index, size=min(kH, len(V)), replace=False) for _ in range(N_RANDOM)]
rand_extra = np.array([V["extra"].loc[s].sum() for s in RAND])
def extra_of(S): return float(V["extra"].reindex(list(S)).fillna(0).sum())
for name, S in SETS.items():
    check(f"extra units, {name} = script 07", round(extra_of(S), 1), round(DV7[name]["extra_units"], 1), tol=0.5)
check("extra units, random mean = script 07", round(float(rand_extra.mean()), 1), round(DV7["random (mean of 500)"]["extra_units"], 1), tol=0.5)
say(f"  batch ATE in the valuation window {psi_v.mean():+.4f}; {len(V)} products valued")

# =============================================================================
# 2. VOLUME vs EFFECT
# =============================================================================
section("2. VOLUME x EFFECT: extra = B (predicted units without discount, 15-25 June) x G (volume-weighted uplift)")
SETS["V1 top k by spring sales (exploratory)"] = set(spring_sales.sort_values(ascending=False).index[:kH].astype(int))
SETS["MAX top k by valuation extra units (exploratory, in-sample)"] = set(V.sort_values("extra", ascending=False).index[:kH].astype(int))
B_all = float(V["base"].sum()); G_all = float(V["extra"].sum() / B_all)
vol_rank = V["base"].rank(pct=True)
def describe(S):
    q = V.reindex([p for p in S if p in V.index])
    B = float(q["base"].sum()); G = float((q["g"] * q["base"]).sum() / B)
    return {"products_valued": int(len(q)), "B": B, "B_share": B / B_all, "G": G, "extra": B * G,
            "mean_tau_unweighted": float(q["tau"].mean()), "median_volume_percentile": float(vol_rank.reindex(q.index).median()),
            "mean_spring_tau": float(e.set_index("product_id")["tau_spring"].reindex(list(S)).mean())}
RULES = {name: describe(S) for name, S in SETS.items()}
rB = np.array([V["base"].loc[s].sum() for s in RAND]); rG = rand_extra / rB
RULES["random (500 draws, mean)"] = {"products_valued": kH, "B": float(rB.mean()), "B_share": float(rB.mean() / B_all),
                                     "G": float(rG.mean()), "extra": float(rand_extra.mean()), "mean_tau_unweighted": float("nan"),
                                     "median_volume_percentile": float("nan"), "mean_spring_tau": float("nan"),
                                     "B_2_5": float(np.percentile(rB, 2.5)), "B_97_5": float(np.percentile(rB, 97.5)),
                                     "G_2_5": float(np.percentile(rG, 2.5)), "G_97_5": float(np.percentile(rG, 97.5))}
say(f"  all {len(V)} products: B {B_all:,.0f} units, G {100 * G_all:+.2f}% per unit, extra {B_all * G_all:,.0f}")
say(f"  {'rule':58s} {'B (units)':>10s} {'share':>6s} {'G uplift':>8s} {'extra':>9s} {'vol pct':>7s} {'mean tau_p':>10s}")
for name, r in RULES.items():
    vp = "" if np.isnan(r["median_volume_percentile"]) else f"{100 * r['median_volume_percentile']:.0f}"
    mt = "" if np.isnan(r["mean_tau_unweighted"]) else f"{r['mean_tau_unweighted']:+.4f}"
    say(f"  {name:58s} {r['B']:>10,.0f} {100 * r['B_share']:>5.1f}% {100 * r['G']:>+7.2f}% {r['extra']:>9,.0f} {vp:>7s} {mt:>10s}")
r = RULES["random (500 draws, mean)"]
say(f"  random 2.5-97.5%: B [{r['B_2_5']:,.0f}, {r['B_97_5']:,.0f}], G [{100 * r['G_2_5']:+.2f}%, {100 * r['G_97_5']:+.2f}%]")
say("  (G uplift: % more units if the set is discounted, weighted by volume; B share: share of all products' predicted units;")
say("   vol pct: median volume percentile of the set's products;")
say("   mean tau_p: unweighted mean of the products' valuation effects, log scale)")
DECOMP = {}
def split(a, b):
    A, Bq = RULES[a], RULES[b]
    vr, gr = A["B"] / Bq["B"], A["G"] / Bq["G"]; tot = vr * gr
    out = {"ratio": tot, "volume_ratio": vr, "effect_ratio": gr}
    if tot > 0 and vr > 0 and gr > 0:
        lv, lg = math.log(vr), math.log(gr)
        if lv * lg >= 0 and abs(lv + lg) > 1e-12:
            out["volume_share_of_log_ratio"] = lv / (lv + lg); note = f"  (volume {100 * lv / (lv + lg):.0f}% / effect {100 * lg / (lv + lg):.0f}% of the log ratio)"
        else:
            note = f"  (volume and effect pull in opposite directions: {'volume favours ' + a.split(' ')[0] if lv > 0 else 'volume favours ' + b.split(' ')[0]})"
    else:
        note = "  (log split not defined: a ratio is <= 0)"
    say(f"  {a.split(' ')[0]} vs {b.split(' ')[0]}: extra ratio {tot:.2f} = volume ratio {vr:.2f} x effect ratio {gr:.2f}" + note)
    return out
section("2b. RATIOS BETWEEN RULES (exact: extra ratio = volume ratio x effect ratio)")
names = list(RULES)
for a, b in ((names[0], names[1]), (names[0], names[2]), (names[0], "V1 top k by spring sales (exploratory)"),
             (names[1], "random (500 draws, mean)"), (names[0], "random (500 draws, mean)")):
    DECOMP[f"{a} | {b}"] = split(a, b)

# =============================================================================
# 3. RANKING RELIABILITY
# =============================================================================
section("3. RANKING SIGNALS vs VALUATION EFFECT AND VOLUME (products ranked in spring, eligible for R1 and R2, valued)")
P = pd.DataFrame({"tau_spring": e.set_index("product_id")["tau_spring"]})
P["spring_sales"] = spring_sales; P["spring_rows"] = spring_rows
P["sel_A1"] = sel1["mean"]; P["sel_A1_n"] = sel1["size"]; P["sel_A2"] = sel2["mean"]; P["sel_A2_n"] = sel2["size"]
P = P.join(V[["tau", "g", "base", "extra", "n"]].rename(columns={"tau": "tau_val", "n": "val_rows"}), how="outer")
for name, S in SETS.items(): P["in_" + name.split(" ")[0]] = P.index.isin(list(S))
P.index.name = "product_id"; P.to_csv(f"ch6_07b_products{SUF}.csv", encoding="utf-8-sig")
C = P.dropna(subset=["tau_spring", "sel_A1", "sel_A2", "tau_val"])
say(f"  {len(C)} products; median scored selection-window events per product: A1 {C['sel_A1_n'].median():.0f}, A2 {C['sel_A2_n'].median():.0f}")
REL = {"n_products": int(len(C))}
for sig, lab in (("tau_spring", "spring effect (R0's signal)"), ("sel_A1", "June pooled-stream mean (R1)"), ("sel_A2", "June stratified mean (R2)"),
                 ("spring_sales", "spring sales (V1's signal)")):
    r_t = float(stats.spearmanr(C[sig], C["tau_val"])[0]); r_b = float(stats.spearmanr(C[sig], C["base"])[0])
    REL[sig] = {"spearman_with_valuation_effect": r_t, "spearman_with_volume": r_b}
    say(f"  {lab:32s}: Spearman with valuation effect tau_p {r_t:+.3f}; with volume (base) {r_b:+.3f}")
r_tb = float(stats.spearmanr(C["tau_val"], C["base"])[0]); REL["valuation_effect_vs_volume"] = r_tb
say(f"  valuation effect tau_p vs volume: Spearman {r_tb:+.3f}")
# split-half reliability of the June signals (odd vs even days of the selection window)
def half_means(p, parity):
    m = ~np.isnan(p) & selw & (dom % 2 == parity)
    return pd.DataFrame({"p": prod[m], "psi": p[m]}).groupby("p")["psi"].agg(["mean", "size"])
for p_, lab in ((P1, "A1"), (P2, "A2")):
    h0, h1 = half_means(p_, 0), half_means(p_, 1)
    hh = h0.join(h1, lsuffix="_even", rsuffix="_odd", how="inner")
    hh = hh[(hh["size_even"] >= MIN_EVENTS_RANK // 2) & (hh["size_odd"] >= MIN_EVENTS_RANK // 2)]
    rr = float(stats.spearmanr(hh["mean_even"], hh["mean_odd"])[0])
    REL[f"split_half_{lab}"] = {"products": int(len(hh)), "spearman_even_vs_odd_days": rr}
    say(f"  split-half ({lab}, products with >= {MIN_EVENTS_RANK // 2} scored events on even and on odd days): {len(hh)} products, "
        f"Spearman even vs odd days {rr:+.3f}")
section("3b. HOW MANY OF EACH RULE's PRODUCTS ARE IN THE HINDSIGHT AND MAX SETS")
H = SETS["hindsight (top k on the valuation estimates)"]; M = SETS["MAX top k by valuation extra units (exploratory, in-sample)"]
OVL = {}
for name, S in SETS.items():
    OVL[name] = {"with_hindsight": len(S & H), "with_max": len(S & M)}
    say(f"  {name:58s}: in hindsight set {len(S & H):2d}, in MAX set {len(S & M):2d} (of {kH})")

# =============================================================================
# 5. CONCENTRATION OF VOLUME (new in v2)
# =============================================================================
section("5. CONCENTRATION: how much of each set's volume and extra units come from its largest products (by volume B)")
vb = np.sort(V["base"].to_numpy())[::-1]; nP = len(vb)
gini = float(1 - 2 * np.sum(np.cumsum(np.sort(vb)) / vb.sum()) / nP + 1 / nP)
SKEW = {"products": int(nP), "mean": float(vb.mean()), "median": float(np.median(vb)), "max": float(vb.max()),
        "min": float(vb.min()), "top5_share": float(vb[:5].sum() / vb.sum()), "top10pct_share": float(vb[:int(math.ceil(0.1 * nP))].sum() / vb.sum()),
        "gini": gini}
say(f"  all {nP} products: volume per product mean {vb.mean():,.0f}, median {np.median(vb):,.0f}, min {vb.min():,.0f}, max {vb.max():,.0f}; "
    f"Gini {gini:.3f}; largest 5 products hold {100 * SKEW['top5_share']:.1f}% of all volume, largest 10% hold {100 * SKEW['top10pct_share']:.1f}%")
CONC = {}
say(f"  {'rule':58s} {'top1 B':>7s} {'top5 B':>7s} {'top5 extra':>10s} {'B w/o top5':>11s} {'extra w/o top5':>14s}")
for name, S in SETS.items():
    q = V.reindex([p for p in S if p in V.index]).sort_values("base", ascending=False)
    B = q["base"].sum(); X_ = q["extra"].sum(); rest = q.iloc[5:]
    CONC[name] = {"top1_share_B": float(q["base"].iloc[0] / B), "top5_share_B": float(q["base"].head(5).sum() / B),
                  "top5_share_extra": float(q["extra"].head(5).sum() / X_) if X_ != 0 else float("nan"),
                  "B_without_top5": float(rest["base"].sum()), "extra_without_top5": float(rest["extra"].sum()),
                  "top5_products": [int(x) for x in q.index[:5]]}
    c = CONC[name]
    say(f"  {name:58s} {100 * c['top1_share_B']:>6.1f}% {100 * c['top5_share_B']:>6.1f}% {100 * c['top5_share_extra']:>9.1f}% "
        f"{c['B_without_top5']:>11,.0f} {c['extra_without_top5']:>14,.0f}")
rb5 = np.array([V.loc[s].sort_values("base", ascending=False).iloc[5:]["base"].sum() for s in RAND])
rx5 = np.array([V.loc[s].sort_values("base", ascending=False).iloc[5:]["extra"].sum() for s in RAND])
rt5 = np.array([V.loc[s].sort_values("base", ascending=False).head(5)["base"].sum() / V.loc[s]["base"].sum() for s in RAND])
CONC["random (500 draws)"] = {"top5_share_B_mean": float(rt5.mean()), "top5_share_B_2_5": float(np.percentile(rt5, 2.5)),
                              "top5_share_B_97_5": float(np.percentile(rt5, 97.5)), "B_without_top5_mean": float(rb5.mean()),
                              "B_without_top5_2_5": float(np.percentile(rb5, 2.5)), "B_without_top5_97_5": float(np.percentile(rb5, 97.5)),
                              "extra_without_top5_mean": float(rx5.mean()), "extra_without_top5_2_5": float(np.percentile(rx5, 2.5)),
                              "extra_without_top5_97_5": float(np.percentile(rx5, 97.5))}
c = CONC["random (500 draws)"]
say(f"  random (500 draws): top-5 share of B mean {100 * c['top5_share_B_mean']:.1f}% [{100 * c['top5_share_B_2_5']:.1f}, "
    f"{100 * c['top5_share_B_97_5']:.1f}]; B without top 5 mean {c['B_without_top5_mean']:,.0f} [{c['B_without_top5_2_5']:,.0f}, "
    f"{c['B_without_top5_97_5']:,.0f}]; extra without top 5 mean {c['extra_without_top5_mean']:,.0f} [{c['extra_without_top5_2_5']:,.0f}, "
    f"{c['extra_without_top5_97_5']:,.0f}]")
section("5b. R0 vs R1 / R2 WITHOUT EACH SET's 5 LARGEST PRODUCTS (46 products each)")
DROP5 = {}
for b_ in (names[1], names[2]):
    A, Bq = CONC[names[0]], CONC[b_]
    vr = A["B_without_top5"] / Bq["B_without_top5"]; xr = A["extra_without_top5"] / Bq["extra_without_top5"]
    DROP5[b_] = {"volume_ratio": vr, "extra_ratio": xr}
    say(f"  R0 vs {b_.split(' ')[0]}: volume ratio {vr:.2f} (all 51: {RULES[names[0]]['B'] / RULES[b_]['B']:.2f}); "
        f"extra ratio {xr:.2f} (all 51: {RULES[names[0]]['extra'] / RULES[b_]['extra']:.2f})")
if V1RES is not None:
    diffs = []
    for k_, v_ in V1RES["rules"].items():
        for f_ in ("B", "G", "extra"):
            if v_.get(f_) is not None: diffs.append(abs(v_[f_] - RULES[k_][f_]))
    check("v1 numbers reproduced (largest |difference| over B, G, extra of every rule)", round(max(diffs), 6), 0.0, tol=1e-6)

pd.DataFrame([{"rule": k_, **v_} for k_, v_ in RULES.items()]).to_csv(f"ch6_07b_rules{SUF}.csv", index=False, encoding="utf-8-sig")
RES.update({"k": kH, "B_all": B_all, "G_all": G_all, "rules": RULES, "ratios": DECOMP, "reliability": REL, "overlaps": OVL,
            "volume_skew": SKEW, "concentration": CONC, "without_top5": DROP5,
            "checks": CHECKS, "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, float) and np.isnan(o): return None
    return o
json.dump(clean(RES), open(f"ch6_07b_results{SUF}.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min. "
    f"Send ch6_07b_log{SUF}.txt back.")
LOG.close()