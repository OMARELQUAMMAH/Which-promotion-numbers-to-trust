# -*- coding: utf-8 -*-
"""
Created on Sat Oct 24 17:20:41 2026

@author: info
"""

# ch6_07_ablationA_real_v1.py   (version 1, 24 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 07: Ablation A on real data (explanation x execution).
# Pre-registration: claude/ch6-ablationA-prereg.md (v1.2: v1.1 approved 24 Oct 2026 + section 10, added before any run).
#
#   Tiers from spring only: Chapter 3's March-May product effects (persistence: top 10% of all ranked products;
#   secondary: subcategory average, top 20%). June stream (1-25 June), any discount, log(1 + sales).
#   A1 pooled CausalStream (scores averaged by tier)  vs  A2 one CausalStream per tier.
#   All streams learn from 1-3 June and score from 4 June (moved later for all streams if any stream has fewer
#   than 10,000 learning events). Comparisons use the events scored by BOTH arms.
#   Tests (persistence tiers): HA1  Delta_A2 = tau_high - tau_rest > 0, store-clustered CI excluding 0
#                              HA2  Delta_A2 - Delta_A1 > 0, paired store-clustered CI excluding 0
#   Descriptive: separation day; first-half/second-half decomposition of the pooled estimate; staleness;
#   decision value (R0 stale spring ranking vs R1 pooled vs R2 stratified June estimates, valued on 15-25 June).
#   Added in v1.2 (descriptive, before any run): two-way (store and product) clustered CIs next to the registered
#   store-clustered ones; a product permutation reference for the pooled gap (2,000 random sets of k ranked
#   products); a placebo run with sales shuffled within product (true effect 0 for every product).
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN (Anaconda Prompt), two runs, one after the other:
#     cd "C:\Users\info\Desktop\PILLAR 3\chapter6"
#     python ch6_07_ablationA_real_v1.py              (main run)
#     python ch6_07_ablationA_real_v1.py placebo      (placebo run; same steps, sales shuffled within product)
# INPUTS:
#     this folder: ch6_sample.parquet (script 01)
#     C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv   (Chapter 3 A45, early part)
#     C:\Users\info\Desktop\CCPE correction\ccpe_twonode_v1.py   (identity check of the estimator only)
# OUTPUTS (this folder): ch6_07_scores.parquet (June events: tiers, scored flags, scores per stream),
#     ch6_07_daily.csv (running Delta per arm), ch6_07_permutation.csv, ch6_07_decision.csv, ch6_07_results.json,
#     ch6_07_log.txt  <-- send me this file
#     The placebo run writes the same files with "_placebo" added (send ch6_07_log_placebo.txt too).
# CHECK VALUES: S6 4,394,583 rows; June rows 1,220,734; 45 covariates; Chapter 3 early part 508 products;
#   recording copy = original estimator on the first 50,000 June events.
# Expected run time: about 8-12 minutes per run; memory about 3.5 GB (close other programs).
# ---------------------------------------------------------------

import os, sys, json, time, platform, gc, math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
import sklearn

VERSION = "ch6_07_ablationA_real_v1.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
EARLY = r"C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv"
CCPE = r"C:\Users\info\Desktop\CCPE correction"
EARLY_PRODUCT_COL = None; EARLY_EFFECT_COL = None      # detected automatically; set if detection fails
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]; EARLY = os.environ["CH6_TEST_EARLY"]; CCPE = os.environ.get("CH6_TEST_CCPE", CCPE)
os.chdir(FOLDER)
CLIP = 0.01; OVERLAP = 0.10; RIDGE = 1.0; REFRESH = 500; SEED = 42
MIN_LEARN = 10_000; LEARN_LAST_DAY = 3          # learn 1-3 June, score from 4 June (moved later if needed)
SEL_LAST_DAY = 14                               # decision value: select on scoring start-14 June, value on 15-25 June
MIN_EVENTS_RANK = 30; N_RANDOM = 500; N_PERM = 2000
PLACEBO = len(sys.argv) > 1 and sys.argv[1].lower() == "placebo"
SUF = "_placebo" if PLACEBO else ""

LOG = open(f"ch6_07_log{SUF}.txt", "w", encoding="utf-8")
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
def pct(t): return 100.0 * (np.exp(t) - 1.0)

RES = {"script": VERSION, "run": "placebo" if PLACEBO else "main", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__,
                   "numpy": np.__version__, "sklearn": sklearn.__version__, "cpus": os.cpu_count()}}
say(f"{VERSION}   {'PLACEBO RUN (sales shuffled within product)' if PLACEBO else 'main run'}   started {RES['started']}")
T0 = time.time()

# =============================================================================
# 1. DATA AND CHAPTER 4 COVARIATES (history from 28 March)
# =============================================================================
section("1. LOAD S6 AND BUILD CHAPTER 4's 45 COVARIATES (past-only history from 28 March)")
df = pd.read_parquet("ch6_sample.parquet", columns=["order", "dt", "month", "product_id", "store_id", "first_category_id",
                     "second_category_id", "sale_amount", "T", "holiday_flag", "activity_flag", "precpt",
                     "avg_temperature", "avg_humidity", "avg_wind_level"])
N = len(df); check("S6 rows", N, 4_394_583)
if PLACEBO:
    # sales shuffled within product over all S6 days (seed 42): every product keeps its sales distribution, but sales
    # no longer depend on discount, store or day, so the true effect is 0 for every product and every tier.
    g_ = df["product_id"].to_numpy(); pos = np.argsort(g_, kind="stable")
    perm = np.lexsort((np.random.default_rng(SEED).random(N), g_))
    v_ = df["sale_amount"].to_numpy().copy(); new = np.empty_like(v_); new[pos] = v_[perm]
    check("placebo: shuffle stays within product", int((g_[pos] != g_[perm]).sum()), 0)
    df["sale_amount"] = new; del g_, pos, perm, v_, new
    say("  PLACEBO: sale_amount shuffled within product; covariates and outcomes below use the shuffled sales")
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
J = np.where(df["month"].to_numpy() == 6)[0]
check("June rows (1-25 June)", len(J), 1_220_734)
X = Xall[J].copy(); del Xall; gc.collect()
T = Tall[J]; Y = Yl[J]
prod = df["product_id"].to_numpy()[J]; store = df["store_id"].to_numpy()[J]
dom = pd.to_datetime(df["dt"]).dt.day.to_numpy()[J]
subcat_of = df.groupby("product_id")["second_category_id"].agg(lambda v: v.mode().iloc[0])
order_J = df["order"].to_numpy()[J]
sid, scode = np.unique(store, return_inverse=True); G = len(sid)
pcode = np.unique(prod, return_inverse=True)[1]; spcode = np.unique(scode.astype(np.int64) * 100_000 + pcode, return_inverse=True)[1]
NJ = len(J)
say(f"June stream: {NJ:,} events, {len(np.unique(prod))} products, {G} stores, days {dom.min()}-{dom.max()}; share discounted {100 * T.mean():.2f}%")

# =============================================================================
# 2. TIERS FROM SPRING (Chapter 3, March-May)
# =============================================================================
section("2. TIERS FROM CHAPTER 3's MARCH-MAY PRODUCT EFFECTS")
e = pd.read_csv(EARLY)
say(f"Read {EARLY}: {len(e)} rows; columns {list(e.columns)}")
cols = {c.lower(): c for c in e.columns}
pc = EARLY_PRODUCT_COL or cols.get("product_id") or next((c for c in e.columns if "product" in c.lower()), None)
ec = EARLY_EFFECT_COL
if ec is None:
    for nm in ["tau", "tau_hat", "effect", "estimate", "uplift_10pct", "uplift"]:
        if nm in cols: ec = cols[nm]; break
say(f"Columns used: product = {pc}, effect = {ec}")
if pc is None or ec is None:
    sys.exit("Could not identify the product / effect columns: set EARLY_PRODUCT_COL / EARLY_EFFECT_COL at the top.")
e = e[[pc, ec]].rename(columns={pc: "product_id", ec: "tau_spring"}).dropna()
nR = len(e); check("Chapter 3 early part: ranked products", nR, 508)
e = e.sort_values("tau_spring", ascending=False).reset_index(drop=True)
kH = int(math.ceil(0.10 * nR)); kS = int(math.ceil(0.20 * nR))
high_P = set(e["product_id"].head(kH).astype(int))
e["subcat"] = e["product_id"].map(subcat_of)
e["sub_mean"] = e.groupby("subcat")["tau_spring"].transform("mean")
high_S = set(e.sort_values(["sub_mean", "tau_spring"], ascending=[False, False])["product_id"].head(kS).astype(int))
TIERS = {"persistence": np.isin(prod, list(high_P)), "subcategory": np.isin(prod, list(high_S))}
ranked_in_june = np.isin(prod, e["product_id"].astype(int).to_numpy())
say(f"Persistence high tier: top {kH} of {nR} ranked products; {TIERS['persistence'].mean() * 100:.2f}% of June events "
    f"({len(set(prod[TIERS['persistence']]))} of them sold in June)")
say(f"Subcategory high tier: top {kS} of {nR}; {TIERS['subcategory'].mean() * 100:.2f}% of June events")
say(f"June events of products not ranked in spring (in the rest tier): {100 * (1 - ranked_in_june.mean()):.2f}%")
RES["tiers"] = {"n_ranked": nR, "k_persistence": kH, "k_subcategory": kS,
                "share_events_high_persistence": float(TIERS["persistence"].mean()),
                "share_events_high_subcategory": float(TIERS["subcategory"].mean()),
                "share_events_unranked": float(1 - ranked_in_june.mean())}

# common scoring start
start = LEARN_LAST_DAY + 1
masks = {"pooled": np.ones(NJ, bool), "pers_high": TIERS["persistence"], "pers_rest": ~TIERS["persistence"],
         "sub_high": TIERS["subcategory"], "sub_rest": ~TIERS["subcategory"]}
while min(int((m & (dom < start)).sum()) for m in masks.values()) < MIN_LEARN and start < 11:
    start += 1
learn_counts = {k: int((m & (dom < start)).sum()) for k, m in masks.items()}
say(f"Scoring starts on {start} June for every stream; learning events per stream: {learn_counts}")
if min(learn_counts.values()) < MIN_LEARN:
    sys.exit("A stream has fewer than 10,000 learning events even with a 10-day learning period: stop and send me the log.")
can_score = dom >= start
RES["score_start_day"] = start; RES["learning_events"] = learn_counts

# =============================================================================
# 3. STREAMS
# =============================================================================
class CSRec:
    """Chapter 4's CausalStreamState (ccpe_twonode_v1.py), log outcome, recording each score; scoring gated by date."""
    def __init__(s, k, n):
        K = k + 1
        s.n = 0; s.mx = np.zeros(k); s.M2x = np.zeros(k)
        s.wp = np.zeros(K); s.Gp = np.full(K, 1e-8)
        s.A = [np.eye(K) * RIDGE, np.eye(K) * RIDGE]; s.b = [np.zeros(K), np.zeros(K)]
        s.w = [np.zeros(K), np.zeros(K)]
        s.tau = 0.0; s.m = 0; s.M2 = 0.0; s.psi = np.full(n, np.nan)
    def update(s, x, t, y, ok, j):
        if s.n > 1:
            sd = np.sqrt(s.M2x / (s.n - 1)); sd[sd < 1e-8] = 1.0; z = (x - s.mx) / sd
        else:
            z = np.zeros_like(x)
        s.n += 1; d = x - s.mx; s.mx += d / s.n; s.M2x += d * (x - s.mx)
        z = np.append(z, 1.0)
        pr = 1 / (1 + np.exp(-np.clip(z @ s.wp, -30, 30))); pi = min(max(pr, CLIP), 1 - CLIP)
        mu0 = z @ s.w[0]; mu1 = z @ s.w[1]
        if ok and OVERLAP <= pr <= 1 - OVERLAP:
            psi = t * (y - mu1) / pi - (1 - t) * (y - mu0) / (1 - pi) + mu1 - mu0
            s.m += 1; dd = psi - s.tau; s.tau += dd / s.m; s.M2 += dd * (psi - s.tau); s.psi[j] = psi
        g = (t - pr) * z; s.Gp += g * g; s.wp += 0.1 * g / np.sqrt(s.Gp)
        s.A[t] += np.outer(z, z); s.b[t] += y * z
        if s.n % REFRESH == 0:
            for a in (0, 1): s.w[a] = np.linalg.solve(s.A[a], s.b[a])

section("3a. IDENTITY CHECK (first 50,000 June events, Chapter 4's event-count warm-up)")
sys.path.insert(0, CCPE)
try:
    from ccpe_twonode_v1 import CausalStreamState
    n0 = min(50_000, NJ); o = CausalStreamState(X.shape[1]); c = CSRec(X.shape[1], n0)
    for i in range(n0):
        o.update(X[i], int(T[i]), Y[i]); c.update(X[i], int(T[i]), Y[i], i >= 10_000, i)
    check("recording copy = original estimator, |difference|", float(abs(o.result()["ate"] - c.tau)), 0.0, tol=1e-12)
    del o, c
except ImportError:
    say(f"  ccpe_twonode_v1.py not found in {CCPE}: identity check skipped")

def run_stream(mask, label):
    idx = np.where(mask)[0]; est = CSRec(X.shape[1], NJ); t1 = time.perf_counter()
    for j in idx:
        est.update(X[j], int(T[j]), Y[j], can_score[j], j)
    sec = time.perf_counter() - t1
    say(f"  {label:22s}: {len(idx):>9,} events, scored {int((~np.isnan(est.psi)).sum()):>8,}, {len(idx) / sec:,.0f} events/s")
    return est.psi, len(idx) / sec

section("3b. STREAMS (A1 pooled; A2 one stream per tier)")
PSI = {}; SPEED = {}
PSI["pooled"], SPEED["pooled"] = run_stream(masks["pooled"], "A1 pooled")
for r, pre in (("persistence", "pers"), ("subcategory", "sub")):
    ph, sh = run_stream(masks[f"{pre}_high"], f"A2 {r}: high tier")
    pr_, sr = run_stream(masks[f"{pre}_rest"], f"A2 {r}: rest")
    PSI[f"A2_{r}"] = np.where(masks[f"{pre}_high"], ph, pr_); SPEED[f"A2_{r}"] = (sh, sr)
pd.DataFrame({"order": order_J, "day": dom, "product_id": prod, "high_persistence": TIERS["persistence"],
              "high_subcategory": TIERS["subcategory"], "psi_A1": PSI["pooled"].astype(np.float32),
              "psi_A2_persistence": PSI["A2_persistence"].astype(np.float32),
              "psi_A2_subcategory": PSI["A2_subcategory"].astype(np.float32)}).to_parquet(f"ch6_07_scores{SUF}.parquet", index=False)
say(f"  saved ch6_07_scores{SUF}.parquet")

# =============================================================================
# 4. ESTIMATES ON THE COMMON SET; HA1, HA2
# =============================================================================
def cr1(code, infl, sel):
    s_g = np.bincount(code[sel], weights=infl[sel]); used = int(np.count_nonzero(np.bincount(code[sel])))
    return used / (used - 1) * float(np.sum(s_g ** 2))
def ses(infl, sel):
    """store-clustered SE (registered) and two-way store-and-product clustered SE (v1.2, descriptive):
    V = V_store + V_product - V_store x product, never below the larger one-way variance."""
    vs, vp, vsp = cr1(scode, infl, sel), cr1(pcode, infl, sel), cr1(spcode, infl, sel)
    return float(np.sqrt(vs)), float(np.sqrt(max(vs + vp - vsp, vs, vp)))
def tier_est(psi, mask):
    x = psi[mask]; n = len(x); m = float(x.mean()); infl = np.zeros(NJ); infl[mask] = (x - m) / n
    return (m,) + ses(infl, mask)
def delta_est(psi, mH, mR):
    tH = float(psi[mH].mean()); tR = float(psi[mR].mean())
    infl = np.zeros(NJ); infl[mH] = (psi[mH] - tH) / mH.sum(); infl[mR] = -(psi[mR] - tR) / mR.sum()
    return (tH - tR,) + ses(infl, mH | mR)
def did_est(p1, p2, mH, mR):
    return delta_est(p2 - p1, mH, mR)
def show(lbl, t, se, se2):
    lo, hi = t - 1.96 * se, t + 1.96 * se; lo2, hi2 = t - 1.96 * se2, t + 1.96 * se2
    say(f"  {lbl:46s} {t:+.4f} = {pct(t):+6.2f}% | store SE {se:.4f} [{lo:+.4f}, {hi:+.4f}] | two-way SE {se2:.4f} [{lo2:+.4f}, {hi2:+.4f}]")
    return {"tau": t, "se": se, "ci": [lo, hi], "se_twoway": se2, "ci_twoway": [lo2, hi2], "pct": float(pct(t))}

EST = {}; DEC = {}; DEC2 = {}
for r in ("persistence", "subcategory"):
    section(f"4. TIER EFFECTS AND THE GAP, {r.upper()} TIERS ({'main, tested' if r == 'persistence' else 'secondary, not tested'})")
    hi = TIERS[r]; p1 = PSI["pooled"]; p2 = PSI[f"A2_{r}"]
    common = ~np.isnan(p1) & ~np.isnan(p2)
    mH, mR = common & hi, common & ~hi
    say(f"  common scored events: {common.sum():,} (high {mH.sum():,}, rest {mR.sum():,}); A1 own {int((~np.isnan(p1)).sum()):,}; "
        f"A2 own {int((~np.isnan(p2)).sum()):,}")
    out = {"n_common": int(common.sum()), "n_common_high": int(mH.sum()), "n_common_rest": int(mR.sum())}
    for arm, p in (("A1", p1), ("A2", p2)):
        out[arm] = {"high": show(f"{arm} high tier (common set)", *tier_est(p, mH)),
                    "rest": show(f"{arm} rest (common set)", *tier_est(p, mR)),
                    "delta": show(f"{arm} Delta = high - rest (common set)", *delta_est(p, mH, mR))}
        own = ~np.isnan(p)
        out[arm]["own_set"] = {"high": show(f"  ({arm} own scored set) high", *tier_est(p, own & hi)),
                               "rest": show(f"  ({arm} own scored set) rest", *tier_est(p, own & ~hi)),
                               "delta": show(f"  ({arm} own scored set) Delta", *delta_est(p, own & hi, own & ~hi)),
                               "all": show(f"  ({arm} own scored set) all June", *tier_est(p, own))}
    out["DiD"] = show("Delta_A2 - Delta_A1 (paired, common set)", *did_est(p1, p2, mH, mR))
    EST[r] = out
    if r == "persistence":
        DEC["HA1_DeltaA2_gt0"] = out["A2"]["delta"]["ci"][0] > 0
        DEC["HA2_DeltaA2_gt_DeltaA1"] = out["DiD"]["ci"][0] > 0
        DEC2["HA1 with two-way CI"] = out["A2"]["delta"]["ci_twoway"][0] > 0
        DEC2["HA2 with two-way CI"] = out["DiD"]["ci_twoway"][0] > 0

# product permutation reference (v1.2, descriptive): pooled stream, A1's own scored set
section(f"4b. PRODUCT PERMUTATION REFERENCE (descriptive): pooled gap for {N_PERM:,} random sets of ranked products, A1 own scored set")
p1 = PSI["pooled"]; own = ~np.isnan(p1)
pu, pinv = np.unique(prod[own], return_inverse=True)
S_ = np.bincount(pinv, weights=p1[own]); C_ = np.bincount(pinv).astype(float); posn = {int(q): i for i, q in enumerate(pu)}
ranked = e["product_id"].astype(int).to_numpy()
def gap(sel):
    ii = [posn[q] for q in sel if q in posn]; sH, cH = S_[ii].sum(), C_[ii].sum()
    return sH / cH - (S_.sum() - sH) / (C_.sum() - cH)
rngp = np.random.default_rng(SEED); PERM = {}; prow = []
for r, k_ in (("persistence", kH), ("subcategory", kS)):
    obs = gap(set(int(q) for q in (high_P if r == "persistence" else high_S)))
    null = np.array([gap(rngp.choice(ranked, k_, replace=False)) for _ in range(N_PERM)])
    pv = float(((null >= obs).sum() + 1) / (N_PERM + 1))
    PERM[r] = {"observed": float(obs), "null_mean": float(null.mean()), "null_sd": float(null.std()),
               "null_2_5": float(np.quantile(null, 0.025)), "null_97_5": float(np.quantile(null, 0.975)), "p_one_sided": pv}
    prow += [{"rule": r, "draw": i, "gap": float(v)} for i, v in enumerate(null)]
    say(f"  {r:12s} (k = {k_}): observed {obs:+.4f}; random sets: mean {null.mean():+.4f}, SD {null.std():.4f}, "
        f"2.5-97.5% [{np.quantile(null, 0.025):+.4f}, {np.quantile(null, 0.975):+.4f}]; one-sided p = {pv:.3f}")
pd.DataFrame(prow).to_csv(f"ch6_07_permutation{SUF}.csv", index=False)
RES["permutation"] = PERM

# separation day (persistence, common set)
section("5. SEPARATION DAY (persistence tiers, common set): first day from which Delta's 95% CI excludes 0 to 25 June")
hi = TIERS["persistence"]; common = ~np.isnan(PSI["pooled"]) & ~np.isnan(PSI["A2_persistence"])
rows = []; SEP = {}
def first_day(excl):
    for k_ in range(len(excl)):
        if all(excl[k_:]): return start + k_
    return None
for arm, p in (("A1", PSI["pooled"]), ("A2", PSI["A2_persistence"])):
    excl, excl2 = [], []
    for d in range(start, int(dom.max()) + 1):
        c_ = common & (dom <= d); dl, sd, sd2 = delta_est(p, c_ & hi, c_ & ~hi)
        lo, hi_ = dl - 1.96 * sd, dl + 1.96 * sd; lo2, hi2 = dl - 1.96 * sd2, dl + 1.96 * sd2
        excl.append(lo > 0 or hi_ < 0); excl2.append(lo2 > 0 or hi2 < 0)
        rows.append({"arm": arm, "day": d, "events": int(c_.sum()), "delta": dl, "se": sd, "lo": lo, "hi": hi_,
                     "se_twoway": sd2, "lo_twoway": lo2, "hi_twoway": hi2})
    first, first2 = first_day(excl), first_day(excl2)
    SEP[arm] = {"store": first, "twoway": first2}
    say(f"  {arm}: separation day {first if first else 'never'} June"
        + (f" ({int((common & (dom <= first)).sum()):,} common events)" if first else "")
        + f"; with two-way CIs: {first2 if first2 else 'never'}")
pd.DataFrame(rows).to_csv(f"ch6_07_daily{SUF}.csv", index=False)
RES["separation_day"] = SEP

# decomposition (A1 own set, persistence)
section("6. DECOMPOSITION OF THE POOLED ESTIMATE, first half vs second half of June (A1 own scored set, persistence)")
p1 = PSI["pooled"]; own = ~np.isnan(p1); h1 = own & (dom <= SEL_LAST_DAY); h2 = own & (dom > SEL_LAST_DAY)
def half(m):
    sH = (m & hi).sum() / m.sum(); return sH, float(p1[m & hi].mean()), float(p1[m & ~hi].mean()), float(p1[m].mean())
s1, tH1, tR1, a1 = half(h1); s2, tH2, tR2, a2 = half(h2)
within = (1 - s1) * (tR2 - tR1) + s1 * (tH2 - tH1); comp = (s2 - s1) * (tH2 - tR2)
say(f"  first half: pooled {a1:+.4f} (high share {100 * s1:.2f}%, high {tH1:+.4f}, rest {tR1:+.4f}); second half: pooled {a2:+.4f} "
    f"(high share {100 * s2:.2f}%, high {tH2:+.4f}, rest {tR2:+.4f})")
say(f"  change {a2 - a1:+.4f} = within-tier {within:+.4f} + tier mix {comp:+.4f}  (check {within + comp:+.4f})")
RES["decomposition"] = {"first": [a1, s1, tH1, tR1], "second": [a2, s2, tH2, tR2], "change": a2 - a1, "within": within, "mix": comp}

# staleness
section("7. STALENESS: spring effects vs June product means (products with >= 30 scored June events)")
STALE = {}
spring = e.set_index("product_id")["tau_spring"]
for arm, p in (("A1", PSI["pooled"]), ("A2", PSI["A2_persistence"])):
    ok = ~np.isnan(p); s_ = pd.DataFrame({"p": prod[ok], "psi": p[ok]}).groupby("p")["psi"].agg(["mean", "size"])
    s_ = s_[s_["size"] >= MIN_EVENTS_RANK].join(spring, how="inner")
    rho = float(stats.spearmanr(s_["mean"], s_["tau_spring"])[0]) if len(s_) > 2 else float("nan")
    STALE[arm] = {"products": int(len(s_)), "spearman": rho}
    say(f"  {arm}: {len(s_)} products; Spearman(spring effect, June product mean) = {rho:.3f}")
RES["staleness"] = STALE

# =============================================================================
# 8. DECISION VALUE (descriptive)
# =============================================================================
section(f"8. DECISION VALUE: select on {start}-{SEL_LAST_DAY} June, value on {SEL_LAST_DAY + 1}-25 June (persistence tiers, k = {kH})")
val = dom > SEL_LAST_DAY; iv = np.where(val)[0]
Xv, Tv, Yv = X[iv], T[iv], Y[iv]
pi = np.zeros(len(iv)); mu0 = np.zeros(len(iv)); mu1 = np.zeros(len(iv))
for tr, te in KFold(5, shuffle=True, random_state=SEED).split(Xv):                  # Chapter 4 batch_aipw, linear
    sc = StandardScaler().fit(Xv[tr]); a_, b_ = sc.transform(Xv[tr]), sc.transform(Xv[te])
    pi[te] = LogisticRegression(max_iter=2000).fit(a_, Tv[tr]).predict_proba(b_)[:, 1]
    mu0[te] = Ridge(alpha=RIDGE).fit(a_[Tv[tr] == 0], Yv[tr][Tv[tr] == 0]).predict(b_)
    mu1[te] = Ridge(alpha=RIDGE).fit(a_[Tv[tr] == 1], Yv[tr][Tv[tr] == 1]).predict(b_)
pic = np.clip(pi, CLIP, 1 - CLIP)
psi_v = Tv * (Yv - mu1) / pic - (1 - Tv) * (Yv - mu0) / (1 - pic) + mu1 - mu0
V = pd.DataFrame({"p": prod[iv], "psi": psi_v, "base": np.exp(mu0)}).groupby("p").agg(tau=("psi", "mean"), base=("base", "sum"), n=("psi", "size"))
V["extra"] = (np.exp(V["tau"]) - 1) * V["base"]
say(f"  valuation: {len(iv):,} rows, {len(V)} products; batch ATE {psi_v.mean():+.4f}; total extra units if every product is discounted "
    f"{V['extra'].sum():,.0f}")
def pick(p, sel_mask):
    ok = ~np.isnan(p) & sel_mask
    s_ = pd.DataFrame({"p": prod[ok], "psi": p[ok]}).groupby("p")["psi"].agg(["mean", "size"])
    s_ = s_[s_["size"] >= MIN_EVENTS_RANK].sort_values("mean", ascending=False)
    return set(s_.index[:kH].astype(int)), int(len(s_))
selw = (dom >= start) & (dom <= SEL_LAST_DAY)
R1, e1 = pick(PSI["pooled"], selw); R2, e2 = pick(PSI["A2_persistence"], selw)
SETS = {"R0 stale spring ranking": set(int(x) for x in high_P), "R1 pooled stream, June": R1, "R2 stratified streams, June": R2,
        "hindsight (top k on the valuation estimates)": set(V.sort_values("tau", ascending=False).index[:kH].astype(int))}
rng = np.random.default_rng(SEED)
rand = np.array([V["extra"].loc[rng.choice(V.index, size=min(kH, len(V)), replace=False)].sum() for _ in range(N_RANDOM)])
DV = []
for name, S in SETS.items():
    ex = float(V["extra"].reindex(list(S)).fillna(0).sum()); nval = int(V.index.isin(list(S)).sum())
    DV.append({"rule": name, "products": len(S), "valued_products": nval, "extra_units": ex})
    say(f"  {name:46s}: {len(S):3d} products ({nval} sold in the valuation window), extra units {ex:,.0f}")
say(f"  {'random (500 draws)':46s}: mean {rand.mean():,.0f} [2.5-97.5%: {np.percentile(rand, 2.5):,.0f}, {np.percentile(rand, 97.5):,.0f}]")
say(f"  eligible products for R1 / R2 (>= {MIN_EVENTS_RANK} scored events in the selection window): {e1} / {e2}")
say(f"  overlaps: R0-R1 {len(SETS['R0 stale spring ranking'] & R1)}, R0-R2 {len(SETS['R0 stale spring ranking'] & R2)}, R1-R2 {len(R1 & R2)}")
DV.append({"rule": "random (mean of 500)", "products": kH, "valued_products": kH, "extra_units": float(rand.mean()),
           "p2_5": float(np.percentile(rand, 2.5)), "p97_5": float(np.percentile(rand, 97.5))})
pd.DataFrame(DV).to_csv(f"ch6_07_decision{SUF}.csv", index=False, encoding="utf-8-sig")
RES["decision_value"] = DV

# =============================================================================
section("9. PRE-REGISTERED DECISIONS (persistence tiers, common set)"
        + ("  -- PLACEBO RUN: true effect 0, shown for reference only" if PLACEBO else ""))
for k_, v_ in DEC.items():
    say(f"  {k_:26s}: {'SUPPORTED' if v_ else 'NOT SUPPORTED'}   (registered, store-clustered CI)")
for k_, v_ in DEC2.items():
    say(f"  {k_:26s}: {'yes' if v_ else 'no'}   (v1.2, descriptive)")
say(f"  product permutation, persistence: one-sided p = {PERM['persistence']['p_one_sided']:.3f}   (v1.2, descriptive)")
RES.update({"estimates": EST, "decisions": DEC, "decisions_twoway_descriptive": DEC2, "speed": SPEED, "checks": CHECKS,
            "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(RES), open(f"ch6_07_results{SUF}.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min. "
    f"Send ch6_07_log{SUF}.txt back." + ("" if PLACEBO else " Then run:  python ch6_07_ablationA_real_v1.py placebo"))
LOG.close()