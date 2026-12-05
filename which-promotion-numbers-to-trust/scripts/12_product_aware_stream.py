# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 15:00:39 2026

@author: info
"""

# ch6_12_productaware_real_v1.py   (version 1, 26 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 12: product-aware streaming on real data (main run) and on the placebo (placebo run).
# Pre-registration: claude/ch6-productaware-prereg.md (v1.0, approved by Omar 26 Oct 2026), sections 3, 5 and 6.
#
#   Product-aware CausalStream (PA): Chapter 4's CausalStream with three extra inputs in its two outcome models
#   (the propensity model is unchanged): the product's past mean of log(1 + sales) on full-price rows (e0) and on
#   discounted rows (e1), and the store's past mean over all rows (e_s). Past-only (days before the current day,
#   from 28 March), shrunk toward the overall past mean with weight n / (n + 20), standardised online.
#   June stream (1-25 June), persistence tiers, learning 1-3 June, scoring from 4 June, as script 07.
#   Arms: A1 pooled and A2 stratified (re-run; must equal script 07), A1-PA and A2-PA.
#   PLACEBO RUN (sales shuffled within product, seed 42, as script 07): decides HP4
#       HP4  split-half rank correlation of A1-PA's June product means (even vs odd days of 4-14 June, products with
#            >= 15 scored events in each half, as 07b) <= 0.10   (A1 on the same placebo: 0.222)
#   MAIN RUN: NOT BLIND, descriptive only: tier effects and gaps (store and two-way CIs, permutation), split-half
#       reliability, prediction of 15-25 June fixed-effect product slopes (products estimable in 15-25 June: >= 5
#       discounted and >= 5 full-price rows), and the full-sample PA stream on all of S6 against E2.
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN (Anaconda Prompt), two runs, one after the other:
#     cd "C:\Users\info\Desktop\PILLAR 3\chapter6"
#     python ch6_12_productaware_real_v1.py              (main run)
#     python ch6_12_productaware_real_v1.py placebo      (placebo run: decides HP4)
# INPUTS:
#     this folder: ch6_sample.parquet; for checks also ch6_07_scores(_placebo).parquet, ch6_07b_results(_placebo).json,
#         ch6_05_stream_T.parquet and ch6_05_results_stream.json (each check is skipped if its file is absent)
#     C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv   (Chapter 3 A45, early part)
# OUTPUTS (this folder): ch6_12_scores.parquet, ch6_12_products.csv, ch6_12_results.json, ch6_12_log.txt  <-- send me this file
#     The placebo run adds "_placebo" to every name (send ch6_12_log_placebo.txt too).
# CHECK VALUES: as script 07 (rows, June rows, 45 covariates, 508 ranked products, scoring from 4 June); A1 and A2 equal
#     script 07's saved scores; PA arms score exactly the same events; split-half of A1 and A2 equal 07b's; the base
#     CausalStream on the first 200,000 S6 events equals script 05's saved scores (main run).
# Expected run time: main run about 15-30 minutes, placebo run about 10-15 minutes; memory about 4 GB.
# ---------------------------------------------------------------

import os, sys, json, time, platform, gc, math
import numpy as np
import pandas as pd
from scipy import stats

VERSION = "ch6_12_productaware_real_v1.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
EARLY = r"C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv"
EARLY_PRODUCT_COL = None; EARLY_EFFECT_COL = None
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]; EARLY = os.environ["CH6_TEST_EARLY"]
os.chdir(FOLDER)
CLIP = 0.01; OVERLAP = 0.10; RIDGE = 1.0; REFRESH = 500; SEED = 42; WARMUP = 10_000
MIN_LEARN = 10_000; LEARN_LAST_DAY = 3; SEL_LAST_DAY = 14
MIN_EVENTS_RANK = 30; N_PERM = 2000; SHRINK = 20.0; MIN_ARM = 5; HP4_MAX = 0.10
EXO = ["holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
FULL_N = int(os.environ.get("CH6_TEST_FULLN", 0)) or None          # test only: shorten the full-sample stream
PLACEBO = len(sys.argv) > 1 and sys.argv[1].lower() == "placebo"
SUF = "_placebo" if PLACEBO else ""

LOG = open(f"ch6_12_log{SUF}.txt", "w", encoding="utf-8")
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
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__}}
say(f"{VERSION}   {'PLACEBO RUN (sales shuffled within product)' if PLACEBO else 'main run (NOT BLIND: descriptive)'}   started {RES['started']}")
T0 = time.time()

# =============================================================================
# 1. DATA, COVARIATES, TIERS (as script 07)
# =============================================================================
section("1. LOAD S6, CHAPTER 4's 45 COVARIATES AND THE TIERS (as script 07)")
df = pd.read_parquet("ch6_sample.parquet", columns=["order", "dt", "month", "product_id", "store_id", "first_category_id",
                     "second_category_id", "sale_amount", "T"] + EXO)
N = len(df); check("S6 rows", N, 4_394_583)
if PLACEBO:                                                 # exactly script 07's placebo shuffle
    g_ = df["product_id"].to_numpy(); pos = np.argsort(g_, kind="stable")
    perm = np.lexsort((np.random.default_rng(SEED).random(N), g_))
    v_ = df["sale_amount"].to_numpy().copy(); new = np.empty_like(v_); new[pos] = v_[perm]
    check("placebo: shuffle stays within product", int((g_[pos] != g_[perm]).sum()), 0)
    df["sale_amount"] = new; del g_, pos, perm, v_, new
    say("  PLACEBO: sale_amount shuffled within product; covariates, encodings and outcomes below use the shuffled sales")
Yu = df["sale_amount"].to_numpy(float); Yl = np.log1p(np.maximum(Yu, 0.0)); Tall = df["T"].to_numpy().astype(int)
def build_X():
    c1 = pd.factorize(df["first_category_id"], sort=True)[0]; L1 = int(c1.max()) + 1
    dow = pd.to_datetime(df["dt"]).dt.dayofweek.to_numpy()
    X = np.empty((N, 6 + (L1 - 1) + 6 + 5), dtype=np.float64)
    for j, c in enumerate(EXO): X[:, j] = df[c].to_numpy(dtype=np.float64)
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
dts = pd.to_datetime(df["dt"]); DAYI = pd.factorize(df["dt"], sort=True)[0]; D = int(DAYI.max()) + 1
gpid, GP = np.unique(df["product_id"].to_numpy(), return_inverse=True); gsid, GS = np.unique(df["store_id"].to_numpy(), return_inverse=True)
XC_all = Xall[:, :6].copy()
J = np.where(df["month"].to_numpy() == 6)[0]; check("June rows (1-25 June)", len(J), 1_220_734)
T = Tall[J]; Y = Yl[J]; prod = df["product_id"].to_numpy()[J]; store = df["store_id"].to_numpy()[J]
dom = dts.dt.day.to_numpy()[J]; order_J = df["order"].to_numpy()[J]; NJ = len(J)
subcat_of = df.groupby("product_id")["second_category_id"].agg(lambda v: v.mode().iloc[0])
order_all = df["order"].to_numpy()
sid, scode = np.unique(store, return_inverse=True); G = len(sid)
pcode = np.unique(prod, return_inverse=True)[1]; spcode = np.unique(scode.astype(np.int64) * 100_000 + pcode, return_inverse=True)[1]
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
kH = int(math.ceil(0.10 * nR)); kS = int(math.ceil(0.20 * nR))
high_P = set(e["product_id"].head(kH).astype(int))
e["subcat"] = e["product_id"].map(subcat_of); e["sub_mean"] = e.groupby("subcat")["tau_spring"].transform("mean")
high_S = set(e.sort_values(["sub_mean", "tau_spring"], ascending=[False, False])["product_id"].head(kS).astype(int))
hi = np.isin(prod, list(high_P)); hiS = np.isin(prod, list(high_S))
start = LEARN_LAST_DAY + 1                                  # script 07's rule (all five of its streams)
while min(int((m & (dom < start)).sum()) for m in (np.ones(NJ, bool), hi, ~hi, hiS, ~hiS)) < MIN_LEARN and start < 11: start += 1
check("scoring starts on (June day)", start, 4)
can_score = dom >= start
say(f"  June stream {NJ:,} events; persistence high tier: top {kH} of {nR} ranked products, {100 * hi.mean():.2f}% of June events")

# =============================================================================
# 2. PRODUCT AND STORE ENCODINGS (past-only, shrunk, log scale)
# =============================================================================
section(f"2. ENCODINGS: product past mean of log(1 + sales) on full-price rows (e0) and on discounted rows (e1), store past mean (e_s); "
        f"days before the current day from 28 March; shrinkage n / (n + {SHRINK:.0f})")
def encodings(Yv, Tv, gp, gs, dI, P_, G_, D_):
    def agg(code, n_, w): return np.bincount(code * D_ + dI, w, n_ * D_).reshape(n_, D_)
    S0, C0 = agg(gp, P_, Yv * (Tv == 0)), agg(gp, P_, (Tv == 0).astype(float))
    S1, C1 = agg(gp, P_, Yv * (Tv == 1)), agg(gp, P_, (Tv == 1).astype(float))
    SS, CS = agg(gs, G_, Yv), agg(gs, G_, np.ones_like(Yv))
    def excl(M): c = np.cumsum(M, axis=1); return np.concatenate([np.zeros((M.shape[0], 1)), c[:, :-1]], axis=1)
    out = []
    for S_, C_, code in ((S0, C0, gp), (S1, C1, gp), (SS, CS, gs)):
        cS, cC = excl(S_), excl(C_); tot = cC.sum(0); M = np.where(tot > 0, cS.sum(0) / np.maximum(tot, 1), 0.0)
        E_ = (cS + SHRINK * M[None, :]) / (cC + SHRINK); out.append(E_[code, dI])
    return np.column_stack(out)
ENC = encodings(Yl, Tall.astype(float), GP, GS, DAYI, len(gpid), len(gsid), D)
EJ = ENC[J]
say(f"  June events: e0 mean {EJ[:, 0].mean():.3f} (SD {EJ[:, 0].std():.3f}), e1 mean {EJ[:, 1].mean():.3f} (SD {EJ[:, 1].std():.3f}), "
    f"e_s mean {EJ[:, 2].mean():.3f} (SD {EJ[:, 2].std():.3f})")
# check: past-only (an encoding on day d does not change if day d's outcomes change)
d_test = int(DAYI[J[0]]); Ych = Yl.copy(); Ych[DAYI == d_test] += 1.0
E2_ = encodings(Ych, Tall.astype(float), GP, GS, DAYI, len(gpid), len(gsid), D)
check("encodings are past-only (changing the first June day's outcomes leaves that day's encodings unchanged; |difference|)",
      float(np.abs(E2_[DAYI == d_test] - ENC[DAYI == d_test]).max()), 0.0, tol=1e-12)
del E2_, Ych; gc.collect()
X = Xall[J].copy()

# =============================================================================
# 3. STREAMS
# =============================================================================
class CS:
    """Chapter 4's CausalStream (script 07's recording copy), log outcome; with ke > 0 the outcome models also get
    ke extra inputs (standardised online), the propensity model is unchanged (product-aware variant)."""
    def __init__(s, k, ke, n):
        K = k + 1; KE = K + ke; s.ke = ke
        s.n = 0; s.mx = np.zeros(k); s.M2x = np.zeros(k); s.me = np.zeros(ke); s.M2e = np.zeros(ke)
        s.wp = np.zeros(K); s.Gp = np.full(K, 1e-8)
        s.A = [np.eye(KE) * RIDGE, np.eye(KE) * RIDGE]; s.b = [np.zeros(KE), np.zeros(KE)]; s.w = [np.zeros(KE), np.zeros(KE)]
        s.psi = np.full(n, np.nan); s.tau = 0.0; s.m = 0; s.M2 = 0.0
    def update(s, x, ev, t, y, ok, j):
        if s.n > 1:
            sd = np.sqrt(s.M2x / (s.n - 1)); sd[sd < 1e-8] = 1.0; z = (x - s.mx) / sd
            if s.ke:
                sde = np.sqrt(s.M2e / (s.n - 1)); sde[sde < 1e-8] = 1.0; ze = (ev - s.me) / sde
        else:
            z = np.zeros_like(x); ze = np.zeros(s.ke)
        s.n += 1; d = x - s.mx; s.mx += d / s.n; s.M2x += d * (x - s.mx)
        if s.ke: de = ev - s.me; s.me += de / s.n; s.M2e += de * (ev - s.me)
        z = np.append(z, 1.0); u = np.concatenate([z, ze]) if s.ke else z
        pr = 1 / (1 + np.exp(-np.clip(z @ s.wp, -30, 30))); pi = min(max(pr, CLIP), 1 - CLIP)
        mu0 = u @ s.w[0]; mu1 = u @ s.w[1]
        if ok and OVERLAP <= pr <= 1 - OVERLAP:
            psi = t * (y - mu1) / pi - (1 - t) * (y - mu0) / (1 - pi) + mu1 - mu0
            s.m += 1; dd = psi - s.tau; s.tau += dd / s.m; s.M2 += dd * (psi - s.tau); s.psi[j] = psi
        g = (t - pr) * z; s.Gp += g * g; s.wp += 0.1 * g / np.sqrt(s.Gp)
        s.A[t] += np.outer(u, u); s.b[t] += y * u
        if s.n % REFRESH == 0:
            for a in (0, 1): s.w[a] = np.linalg.solve(s.A[a], s.b[a])

def run_stream(mask, label, pa):
    idx = np.where(mask)[0]; est = CS(X.shape[1], 3 if pa else 0, NJ); t1 = time.perf_counter(); z3 = np.zeros(3)
    for j in idx: est.update(X[j], EJ[j] if pa else z3, int(T[j]), Y[j], can_score[j], j)
    sec = time.perf_counter() - t1
    say(f"  {label:22s}: {len(idx):>9,} events, scored {int((~np.isnan(est.psi)).sum()):>8,}, {len(idx) / sec:,.0f} events/s")
    return est.psi
section("3. JUNE STREAMS: A1 and A2 (as script 07), A1-PA and A2-PA")
PSI = {}
PSI["A1"] = run_stream(np.ones(NJ, bool), "A1 pooled", False)
PSI["A2"] = np.where(hi, run_stream(hi, "A2 high tier", False), run_stream(~hi, "A2 rest", False))
PSI["A1-PA"] = run_stream(np.ones(NJ, bool), "A1-PA pooled", True)
PSI["A2-PA"] = np.where(hi, run_stream(hi, "A2-PA high tier", True), run_stream(~hi, "A2-PA rest", True))
f7 = f"ch6_07_scores{SUF}.parquet"
if os.path.exists(f7):
    s7 = pd.read_parquet(f7, columns=["order", "psi_A1", "psi_A2_persistence"])
    if len(s7) == NJ and (s7["order"].to_numpy() == order_J).all():
        for arm, c7 in (("A1", "psi_A1"), ("A2", "psi_A2_persistence")):
            a_, b_ = s7[c7].to_numpy(np.float64), PSI[arm].astype(np.float32).astype(np.float64)
            check(f"{arm} scored events = script 07's", int((np.isnan(a_) != np.isnan(b_)).sum()), 0)
            ok_ = ~np.isnan(a_) & ~np.isnan(b_)
            check(f"{arm} scores = script 07's (largest |difference|, float32 storage)", float(np.abs(a_[ok_] - b_[ok_]).max()), 0.0, tol=1e-6)
    del s7
else:
    say(f"  {f7} not in this folder: check against script 07 skipped")
for arm in ("A1", "A2"):
    check(f"{arm}-PA scores exactly the events {arm} scores (same propensity model)",
          int((np.isnan(PSI[arm]) != np.isnan(PSI[f"{arm}-PA"])).sum()), 0)
pd.DataFrame({"order": order_J, "day": dom, "product_id": prod, "high_persistence": hi,
              **{f"psi_{k.replace('-', '_')}": v.astype(np.float32) for k, v in PSI.items()}}).to_parquet(f"ch6_12_scores{SUF}.parquet", index=False)

# =============================================================================
# 4. TIER EFFECTS AND GAPS ON THE COMMON SET
# =============================================================================
def cr1(code, infl, sel):
    s_g = np.bincount(code[sel], weights=infl[sel]); used = int(np.count_nonzero(np.bincount(code[sel])))
    return used / (used - 1) * float(np.sum(s_g ** 2))
def ses(infl, sel):
    vs, vp, vsp = cr1(scode, infl, sel), cr1(pcode, infl, sel), cr1(spcode, infl, sel)
    return float(np.sqrt(vs)), float(np.sqrt(max(vs + vp - vsp, vs, vp)))
def tier_est(psi, mask):
    x = psi[mask]; n = len(x); m = float(x.mean()); infl = np.zeros(NJ); infl[mask] = (x - m) / n
    return (m,) + ses(infl, mask)
def delta_est(psi, mH, mR):
    tH = float(psi[mH].mean()); tR = float(psi[mR].mean())
    infl = np.zeros(NJ); infl[mH] = (psi[mH] - tH) / mH.sum(); infl[mR] = -(psi[mR] - tR) / mR.sum()
    return (tH - tR,) + ses(infl, mH | mR)
def show(lbl, t, se, se2):
    lo, hi_ = t - 1.96 * se, t + 1.96 * se; lo2, hi2 = t - 1.96 * se2, t + 1.96 * se2
    say(f"  {lbl:44s} {t:+.4f} = {pct(t):+6.2f}% | store SE {se:.4f} [{lo:+.4f}, {hi_:+.4f}] | two-way SE {se2:.4f} [{lo2:+.4f}, {hi2:+.4f}]")
    return {"tau": t, "se": se, "ci": [lo, hi_], "se_twoway": se2, "ci_twoway": [lo2, hi2], "pct": float(pct(t))}
section("4. TIER EFFECTS AND GAPS (persistence tiers, events scored by every arm)")
common = ~np.isnan(PSI["A1"]) & ~np.isnan(PSI["A2"]); mH, mR = common & hi, common & ~hi
say(f"  common scored events {common.sum():,} (high {mH.sum():,}, rest {mR.sum():,})")
EST = {}
for arm, p in PSI.items():
    EST[arm] = {"high": show(f"{arm} high tier", *tier_est(p, mH)), "rest": show(f"{arm} rest", *tier_est(p, mR)),
                "delta": show(f"{arm} Delta = high - rest", *delta_est(p, mH, mR)),
                "all_own": show(f"{arm} all June (own scored set)", *tier_est(p, ~np.isnan(p)))}
EST["DiD_PA"] = show("Delta(A2-PA) - Delta(A1-PA), paired", *delta_est(PSI["A2-PA"] - PSI["A1-PA"], mH, mR))
EST["A1-PA_minus_A1_delta"] = show("Delta(A1-PA) - Delta(A1), paired", *delta_est(PSI["A1-PA"] - PSI["A1"], mH, mR))
EST["A2-PA_minus_A2_delta"] = show("Delta(A2-PA) - Delta(A2), paired", *delta_est(PSI["A2-PA"] - PSI["A2"], mH, mR))
DES = {"HA1_rule_on_A2-PA (Delta store CI excludes 0)": EST["A2-PA"]["delta"]["ci"][0] > 0,
       "HA2_rule_on_PA (DiD store CI excludes 0)": EST["DiD_PA"]["ci"][0] > 0,
       "HA1_rule_on_A2-PA, two-way": EST["A2-PA"]["delta"]["ci_twoway"][0] > 0, "HA2_rule_on_PA, two-way": EST["DiD_PA"]["ci_twoway"][0] > 0}
for k_, v_ in DES.items(): say(f"  (descriptive) {k_}: {'yes' if v_ else 'no'}")
section(f"4b. PRODUCT PERMUTATION REFERENCE (descriptive): pooled gap for {N_PERM:,} random sets of {kH} ranked products, own scored set")
ranked = e["product_id"].astype(int).to_numpy(); PERM = {}
for arm in ("A1", "A1-PA"):
    p = PSI[arm]; own = ~np.isnan(p); pu, pinv = np.unique(prod[own], return_inverse=True)
    S_ = np.bincount(pinv, weights=p[own]); C_ = np.bincount(pinv).astype(float); posn = {int(q): i for i, q in enumerate(pu)}
    def gap(sel):
        ii = [posn[q] for q in sel if q in posn]; sH, cH = S_[ii].sum(), C_[ii].sum(); return sH / cH - (S_.sum() - sH) / (C_.sum() - cH)
    rngp = np.random.default_rng(SEED); obs = gap(set(high_P)); null = np.array([gap(rngp.choice(ranked, kH, replace=False)) for _ in range(N_PERM)])
    pv = float(((null >= obs).sum() + 1) / (N_PERM + 1))
    PERM[arm] = {"observed": float(obs), "null_mean": float(null.mean()), "null_sd": float(null.std()), "null_2_5": float(np.quantile(null, 0.025)),
                 "null_97_5": float(np.quantile(null, 0.975)), "p_one_sided": pv}
    say(f"  {arm:6s}: observed {obs:+.4f}; random sets mean {null.mean():+.4f}, SD {null.std():.4f}, 2.5-97.5% "
        f"[{np.quantile(null, 0.025):+.4f}, {np.quantile(null, 0.975):+.4f}]; one-sided p = {pv:.3f}")

# =============================================================================
# 5. SPLIT-HALF RELIABILITY OF PRODUCT MEANS (as 07b): HP4 in the placebo run
# =============================================================================
section("5. SPLIT-HALF RELIABILITY of June product means (even vs odd days of the selection window, >= 15 scored events in each half)")
selw = (dom >= start) & (dom <= SEL_LAST_DAY)
def half_means(p, parity):
    m = ~np.isnan(p) & selw & (dom % 2 == parity)
    return pd.DataFrame({"p": prod[m], "psi": p[m]}).groupby("p")["psi"].agg(["mean", "size"])
SPLIT = {}
for arm, p in PSI.items():
    hh = half_means(p, 0).join(half_means(p, 1), lsuffix="_even", rsuffix="_odd", how="inner")
    hh = hh[(hh["size_even"] >= MIN_EVENTS_RANK // 2) & (hh["size_odd"] >= MIN_EVENTS_RANK // 2)]
    SPLIT[arm] = {"products": int(len(hh)), "spearman": float(stats.spearmanr(hh["mean_even"], hh["mean_odd"])[0])}
    say(f"  {arm:6s}: {len(hh)} products, Spearman even vs odd days {SPLIT[arm]['spearman']:+.3f}")
f7b = f"ch6_07b_results{SUF}.json"
if os.path.exists(f7b):
    R7b = json.load(open(f7b, encoding="utf-8"))
    for arm, key in (("A1", "split_half_A1"), ("A2", "split_half_A2")):
        check(f"split-half of {arm} = 07b's", round(SPLIT[arm]["spearman"], 6), round(R7b["reliability"][key]["spearman_even_vs_odd_days"], 6), tol=1e-6)
else:
    say(f"  {f7b} not in this folder: check against 07b skipped")

# =============================================================================
# 6. PREDICTION OF 15-25 JUNE FIXED-EFFECT PRODUCT SLOPES (descriptive)
# =============================================================================
section("6. PREDICTION: each signal (spring ranking; arms' product means over the selection window) vs the 15-25 June fixed-effect product slopes")
def demean(M, facs, tol=1e-8, maxit=2000):
    M = np.array(M, dtype=np.float64); m = M.shape[1]; ar = np.arange(m); cnts = [np.maximum(np.bincount(f), 1).astype(float) for f in facs]
    for k in range(maxit):
        mx = 0.0
        for f, c in zip(facs, cnts):
            mm = np.bincount((f[:, None] * m + ar).ravel(), M.ravel(), len(c) * m).reshape(len(c), m) / c[:, None]; M -= mm[f]; mx = max(mx, float(np.abs(mm).max()))
        if mx < tol: break
    return M, k + 1
vm = (dom > SEL_LAST_DAY); iv = np.where(vm)[0]
facs = [pcode[iv], scode[iv], (dom[iv] - dom[iv].min())]
Dm, its = demean(np.column_stack([Y[iv], T[iv], XC_all[J][iv]]), facs)
check("fixed-effect demeaning (15-25 June) converged", int(its < 2000), 1)
Xd = Dm[:, 2:]; Xd = Xd[:, Xd.std(0) > 1e-10]; Q = np.linalg.qr(Xd)[0]
rY = Dm[:, 0] - Q @ (Q.T @ Dm[:, 0]); rT = Dm[:, 1] - Q @ (Q.T @ Dm[:, 1])
P_ = int(pcode.max()) + 1; pv_ = pcode[iv]
sxy = np.bincount(pv_, rT * rY, P_); sxx = np.bincount(pv_, rT * rT, P_)
nt = np.bincount(pv_, T[iv].astype(float), P_); nn = np.bincount(pv_, None, P_)
upid = np.unique(prod)
FEV = pd.DataFrame({"fe_slope": np.where(sxx > 1e-9, sxy / np.where(sxx > 1e-9, sxx, 1), np.nan), "rows": nn, "discounted": nt, "full_price": nn - nt},
                   index=pd.Index(upid, name="product_id"))
FEV["estimable"] = (FEV["discounted"] >= MIN_ARM) & (FEV["full_price"] >= MIN_ARM)
say(f"  15-25 June: {int((nn > 0).sum())} products, {int(FEV['estimable'].sum())} estimable (>= {MIN_ARM} discounted and >= {MIN_ARM} full-price rows); "
    f"pooled fixed-effect slope {sxy.sum() / sxx.sum():+.4f}")
SIG = pd.DataFrame({"spring": e.set_index("product_id")["tau_spring"]})
for arm, p in PSI.items():
    ok = ~np.isnan(p) & selw; s_ = pd.DataFrame({"p": prod[ok], "psi": p[ok]}).groupby("p")["psi"].agg(["mean", "size"])
    SIG[arm] = s_.loc[s_["size"] >= MIN_EVENTS_RANK, "mean"]
PRODS = SIG.join(FEV, how="outer"); PRODS.index.name = "product_id"; PRODS.to_csv(f"ch6_12_products{SUF}.csv")
C = PRODS[PRODS["estimable"].fillna(False).astype(bool)].dropna(subset=["spring", "A1", "A2", "A1-PA", "A2-PA", "fe_slope"])
PRED = {"products": int(len(C))}
for sig in ("spring", "A1", "A2", "A1-PA", "A2-PA"):
    PRED[sig] = float(stats.spearmanr(C[sig], C["fe_slope"])[0])
    say(f"  {sig:7s}: Spearman with the 15-25 June fixed-effect slope {PRED[sig]:+.3f}  ({len(C)} products with every signal, estimable)")

# =============================================================================
# 7. FULL-SAMPLE PRODUCT-AWARE STREAM (main run only, descriptive)
# =============================================================================
FULL = {}
if not PLACEBO:
    section("7. FULL-SAMPLE STREAM: CausalStream-PA on all S6 rows in date order (any discount, log scale), against E2")
    del X; gc.collect()
    gsc = GS; GG = len(gsid)
    def cr1_mean(psi_sub, sc_sub):
        n = len(psi_sub); m = float(psi_sub.mean()); s_g = np.bincount(sc_sub, weights=(psi_sub - m) / n, minlength=GG)
        return m, float(np.sqrt(GG / (GG - 1) * np.sum(s_g ** 2)))
    fs = "ch6_05_stream_T.parquet"
    if os.path.exists(fs):                                  # check the base estimator's setup against script 05's saved scores
        st = pd.read_parquet(fs, columns=["order", "psi_log"])
        if len(st) == N and (st["order"].to_numpy() == order_all).all():
            n0 = 200_000; b0 = CS(Xall.shape[1], 0, n0); z3 = np.zeros(3)
            for i in range(n0): b0.update(Xall[i], z3, int(Tall[i]), Yl[i], i >= WARMUP, i)
            a_ = st["psi_log"].to_numpy(np.float64)[:n0]; b_ = b0.psi.astype(np.float32).astype(np.float64)
            check("base CausalStream on the first 200,000 S6 events: scored events = script 05's", int((np.isnan(a_) != np.isnan(b_)).sum()), 0)
            okk = ~np.isnan(a_) & ~np.isnan(b_)
            check("base CausalStream on the first 200,000 S6 events: scores = script 05's (largest |difference|)", float(np.abs(a_[okk] - b_[okk]).max()), 0.0, tol=1e-6)
            del b0
        del st
    else:
        say(f"  {fs} not in this folder: check against script 05 skipped")
    nF = FULL_N or N
    est = CS(Xall.shape[1], 3, nF); t1 = time.perf_counter()
    for i in range(nF):
        est.update(Xall[i], ENC[i], int(Tall[i]), Yl[i], i >= WARMUP, i)
        if (i + 1) % 1_000_000 == 0: say(f"  {i + 1:,}/{nF:,}  running estimate {est.tau:+.4f}  scored {est.m:,}  ({time.perf_counter() - t1:.0f} s)")
    sec = time.perf_counter() - t1; sc_ = ~np.isnan(est.psi)
    m_, se_ = cr1_mean(est.psi[sc_], gsc[:nF][sc_]); se_stream = float(np.sqrt(est.M2 / (est.m - 1)) / np.sqrt(est.m))
    FULL = {"events": nF, "scored": int(sc_.sum()), "tau": m_, "pct": float(pct(m_)), "se_store": se_, "se_streaming": se_stream,
            "ci": [m_ - 1.96 * se_, m_ + 1.96 * se_], "minutes": round(sec / 60, 1)}
    say(f"  E2-PA (any discount, log scale): {m_:+.4f} = {pct(m_):+.2f}% | store-clustered SE {se_:.4f} [{m_ - 1.96 * se_:+.4f}, {m_ + 1.96 * se_:+.4f}] | "
        f"scored {sc_.sum():,} of {nF:,} | {nF / sec:,.0f} events/s, {sec / 60:.1f} min")
    for fn in ("ch6_05_results_stream.json", "ch6_05_results.json"):
        if os.path.exists(fn):
            r5 = json.load(open(fn, encoding="utf-8"))
            try:
                e2 = r5["E2"]["T"]["log"]; FULL["E2"] = {"tau": e2["ate"], "se_store": e2["se_store_clustered"], "n_scored": r5["E2"]["T"]["n_scored"]}
                say(f"  E2 (script 05, base CausalStream): {e2['ate']:+.4f} = {pct(e2['ate']):+.2f}% (store-clustered SE {e2['se_store_clustered']:.4f}); "
                    f"difference E2-PA - E2 {m_ - e2['ate']:+.4f}; scored events {sc_.sum():,} vs {r5['E2']['T']['n_scored']:,}")
            except KeyError:
                pass
            break

# =============================================================================
# 8. DECISIONS
# =============================================================================
section("8. PRE-REGISTERED DECISION" + (" (placebo run: HP4)" if PLACEBO else "S: none in the main run (NOT BLIND, descriptive); HP4 is decided by the placebo run"))
DEC = {}
if PLACEBO:
    DEC["HP4_split_half_A1-PA_le_0.10"] = bool(SPLIT["A1-PA"]["spearman"] <= HP4_MAX)
    say(f"  HP4: split-half Spearman of A1-PA's product means on the placebo {SPLIT['A1-PA']['spearman']:+.3f} (limit {HP4_MAX:.2f}; A1 "
        f"{SPLIT['A1']['spearman']:+.3f}) -> {'SUPPORTED' if DEC['HP4_split_half_A1-PA_le_0.10'] else 'NOT SUPPORTED'}")
RES.update({"score_start_day": start, "n_common": int(common.sum()), "estimates": EST, "descriptive_rules": DES, "permutation": PERM,
            "split_half": SPLIT, "prediction": PRED, "full_sample": FULL, "decisions": DEC, "checks": CHECKS,
            "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(RES), open(f"ch6_12_results{SUF}.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min. "
    f"Send ch6_12_log{SUF}.txt back." + ("" if PLACEBO else " Then run:  python ch6_12_productaware_real_v1.py placebo"))
LOG.close()