# -*- coding: utf-8 -*-
"""
Created on Sat Oct 24 17:21:16 2026

@author: info
"""

# ch6_08_ablationA_semisynth_v1.py   (version 1, 24 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 08: Ablation A, semi-synthetic (ground truth).
# Pre-registration: claude/ch6-ablationA-prereg.md (v1.2), section 5, with section 10 (changes before any run).
#
#   Real June covariates (Chapter 4's 45, history from 28 March), real treatment, products, stores and order;
#   persistence tiers from Chapter 3's March-May effects (as script 07). Synthetic outcome:
#       Y = f(product, store, X) + tau(tier, day) * T + e
#       f: product and store effects + linear covariate effect, fitted on real June control rows
#       e: real control residuals, resampled with replacement in every replication
#       truth: rest 0.10; high 0.30 on 1-12 June, 0.15 from 13 June (log scale)
#   A1 pooled CausalStream (scores averaged by tier) vs A2 one CausalStream per tier; same learning days and
#   scoring start as script 07; comparisons on the events scored by both arms (each arm's own set: secondary).
#   Truth on a set of events = mean of tau(tier, day) over those events.
#   Tests: HA3  RMSE(A2, tau_high) < RMSE(A1, tau_high), and A2's 95% CI covers tau_high's truth in >= 90% of reps
#          HA4  median detection delay of A2 < that of A1 (windowed high-tier estimate over the last 10,000 scored
#               events falls below the midpoint 0.225 and stays below for 1,000 scored events, counted from 13 June)
#
# REPLICATIONS: 100. Within a stream the propensity model and the scored set depend only on (X, T), which are the
#   same in every replication, so all replications run in ONE pass with a vector of outcomes (each replication's
#   outcome models are exactly those of a separate run; checked below against the single-outcome estimator).
#   The pre-registration said 30; with the vectorised pass 100 cost about the same (amendment before any run).
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN:  python ch6_08_ablationA_semisynth_v1.py
# INPUTS: ch6_sample.parquet (this folder); C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv
# OUTPUTS (this folder): ch6_08_reps.csv (one row per replication and arm), ch6_08_results.json,
#   ch6_08_log.txt  <-- send me this file
# CHECK VALUES: as script 07 (rows, June rows, 45 covariates, 508 ranked products); vectorised estimator =
#   single-outcome estimator on the first 50,000 events (3 replications); if ch6_07_scores.parquet is in this folder,
#   the scored events equal script 07's (they depend only on X and T, not on the outcome).
# Expected run time: about 8-12 minutes; memory about 4 GB (close other programs).
# ---------------------------------------------------------------

import os, sys, json, time, platform, gc, math
import numpy as np
import pandas as pd
import sklearn

VERSION = "ch6_08_ablationA_semisynth_v1.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
EARLY = r"C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv"
EARLY_PRODUCT_COL = None; EARLY_EFFECT_COL = None
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]; EARLY = os.environ["CH6_TEST_EARLY"]
os.chdir(FOLDER)
R_REPS = int(os.environ.get("CH6_TEST_REPS", 100))
CLIP = 0.01; OVERLAP = 0.10; RIDGE = 1.0; REFRESH = 500; SEED = 42
MIN_LEARN = 10_000; LEARN_LAST_DAY = 3
TAU_REST, TAU_HIGH_1, TAU_HIGH_2, CHANGE_DAY = 0.10, 0.30, 0.15, 13
MID = (TAU_HIGH_1 + TAU_HIGH_2) / 2; WINDOW = 10_000; STAY = 1_000

LOG = open("ch6_08_log.txt", "w", encoding="utf-8")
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

RES = {"script": VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "replications": R_REPS,
       "truth": {"rest": TAU_REST, "high_1_12": TAU_HIGH_1, "high_13_25": TAU_HIGH_2, "change_day": CHANGE_DAY},
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "numpy": np.__version__}}
say(f"{VERSION}   started {RES['started']}   replications {R_REPS}")
T0 = time.time()

# =============================================================================
# 1. DATA, COVARIATES, TIERS (as script 07)
# =============================================================================
section("1. DATA, COVARIATES AND TIERS (as script 07)")
df = pd.read_parquet("ch6_sample.parquet", columns=["order", "dt", "month", "product_id", "store_id", "first_category_id",
                     "second_category_id", "sale_amount", "T", "holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity",
                     "avg_wind_level"])
N = len(df); check("S6 rows", N, 4_394_583)
Yu = df["sale_amount"].to_numpy(float); Yl = np.log1p(np.maximum(Yu, 0.0)); Tall = df["T"].to_numpy().astype(int)
def build_X():
    c1 = pd.factorize(df["first_category_id"], sort=True)[0]; L1 = int(c1.max()) + 1
    dow = pd.to_datetime(df["dt"]).dt.dayofweek.to_numpy()
    X = np.empty((N, 6 + (L1 - 1) + 6 + 5), dtype=np.float64)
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
J = np.where(df["month"].to_numpy() == 6)[0]; check("June rows", len(J), 1_220_734)
X = Xall[J].copy(); del Xall; gc.collect()
T = Tall[J]; Yreal = Yl[J]; prod = df["product_id"].to_numpy()[J]; store = df["store_id"].to_numpy()[J]
dom = pd.to_datetime(df["dt"]).dt.day.to_numpy()[J]; NJ = len(J); order_J = df["order"].to_numpy()[J]
subcat_of = df.groupby("product_id")["second_category_id"].agg(lambda v: v.mode().iloc[0])
sid, scode = np.unique(store, return_inverse=True); G = len(sid)
pid, pcode = np.unique(prod, return_inverse=True); P = len(pid)
spcode = np.unique(scode.astype(np.int64) * 100_000 + pcode, return_inverse=True)[1]
del df; gc.collect()

e = pd.read_csv(EARLY); cols = {c.lower(): c for c in e.columns}
pc = EARLY_PRODUCT_COL or cols.get("product_id") or next((c for c in e.columns if "product" in c.lower()), None)
ec = EARLY_EFFECT_COL
if ec is None:
    for nm in ["tau", "tau_hat", "effect", "estimate", "uplift_10pct", "uplift"]:
        if nm in cols: ec = cols[nm]; break
if pc is None or ec is None: sys.exit("Set EARLY_PRODUCT_COL / EARLY_EFFECT_COL at the top.")
e = e[[pc, ec]].rename(columns={pc: "product_id", ec: "tau_spring"}).dropna()          # tiers exactly as script 07
nR = len(e); check("Chapter 3 early part: ranked products", nR, 508)
e = e.sort_values("tau_spring", ascending=False).reset_index(drop=True)
kH = int(math.ceil(0.10 * nR)); kS = int(math.ceil(0.20 * nR))
high_P = set(e["product_id"].head(kH).astype(int))
e["subcat"] = e["product_id"].map(subcat_of); e["sub_mean"] = e.groupby("subcat")["tau_spring"].transform("mean")
high_S = set(e.sort_values(["sub_mean", "tau_spring"], ascending=[False, False])["product_id"].head(kS).astype(int))
hi = np.isin(prod, list(high_P)); hiS = np.isin(prod, list(high_S))
say(f"Persistence high tier: top {kH} of {nR}; {100 * hi.mean():.2f}% of June events")
start = LEARN_LAST_DAY + 1                        # same rule as script 07 (all five of its streams)
while min(int((m & (dom < start)).sum()) for m in (np.ones(NJ, bool), hi, ~hi, hiS, ~hiS)) < MIN_LEARN and start < 11: start += 1
can_score = dom >= start
say(f"Scoring starts on {start} June (learning events: pooled {int((dom < start).sum()):,}, high {int((hi & (dom < start)).sum()):,}, "
    f"rest {int((~hi & (dom < start)).sum()):,})")
RES["score_start_day"] = start; RES["k_high"] = kH

# =============================================================================
# 2. OUTCOME MODEL f FITTED ON REAL JUNE CONTROL ROWS
# =============================================================================
section("2. SYNTHETIC OUTCOME: f = product + store effects + linear covariates, fitted on real June control rows")
ctrl = T == 0
def demean2(M, pc_, sc_, tol=1e-8, maxit=500):
    M = np.array(M, dtype=np.float64, copy=True); M = M[:, None] if M.ndim == 1 else M
    npc = np.bincount(pc_).astype(float); nsc = np.bincount(sc_).astype(float)
    for j in range(M.shape[1]):
        v = M[:, j]
        for _ in range(maxit):
            v -= (np.bincount(pc_, weights=v, minlength=len(npc)) / np.maximum(npc, 1))[pc_]
            v -= (np.bincount(sc_, weights=v, minlength=len(nsc)) / np.maximum(nsc, 1))[sc_]
            if np.abs(np.bincount(pc_, weights=v, minlength=len(npc)) / np.maximum(npc, 1)).max() < tol: break
        M[:, j] = v
    return M
pcC, scC = pcode[ctrl], scode[ctrl]
Xc, Yc = X[ctrl], Yreal[ctrl]
keep = np.where(Xc.std(0) > 1e-10)[0]
Xd = demean2(Xc[:, keep], pcC, scC); Yd = demean2(Yc, pcC, scC)[:, 0]
ok_ = Xd.std(0) > 1e-6 * Xc[:, keep].std(0)          # drop columns absorbed by the product effects (e.g. category dummies)
keep, Xd = keep[ok_], Xd[:, ok_]
beta = np.zeros(X.shape[1]); beta[keep] = np.linalg.lstsq(Xd, Yd, rcond=None)[0]
say(f"  covariates in f: {len(keep)} of {X.shape[1]} (the rest are constant or absorbed by product effects)")
r = Yc - Xc @ beta
a = np.zeros(P); d = np.zeros(G); c0 = r.mean(); rr = r - c0
for _ in range(500):
    a_new = np.bincount(pcC, weights=rr - d[scC], minlength=P) / np.maximum(np.bincount(pcC, minlength=P), 1)
    d_new = np.bincount(scC, weights=rr - a_new[pcC], minlength=G) / np.maximum(np.bincount(scC, minlength=G), 1)
    ch = max(np.abs(a_new - a).max(), np.abs(d_new - d).max()); a, d = a_new, d_new
    if ch < 1e-9: break
f = c0 + X @ beta + a[pcode] + d[scode]
resid = Yc - f[ctrl]
say(f"  control rows {ctrl.sum():,}; R2 of f on control rows {1 - resid.var() / Yc.var():.3f}; residual SD {resid.std():.3f}")
say(f"  products / stores never seen at full price in June get effect 0: {int((np.bincount(pcC, minlength=P) == 0).sum())} products, "
    f"{int((np.bincount(scC, minlength=G) == 0).sum())} stores")
tau_true = np.where(hi, np.where(dom < CHANGE_DAY, TAU_HIGH_1, TAU_HIGH_2), TAU_REST)
rng = np.random.default_rng(SEED)
Ysyn = (f + tau_true * T)[:, None] + resid[rng.integers(0, len(resid), size=(NJ, R_REPS))]
say(f"  synthetic outcomes: {NJ:,} x {R_REPS} ({Ysyn.nbytes / 1e9:.2f} GB)")
del Xd, Yd, Xc, Yc; gc.collect()

# =============================================================================
# 3. VECTORISED CAUSALSTREAM
# =============================================================================
class CSMulti:
    """Chapter 4's CausalStreamState with a vector of R outcomes: propensity, standardiser and scored set are shared
    (they depend only on X and T); each column has its own ridge outcome models and score."""
    def __init__(s, k, n, R):
        K = k + 1; s.R = R
        s.n = 0; s.mx = np.zeros(k); s.M2x = np.zeros(k)
        s.wp = np.zeros(K); s.Gp = np.full(K, 1e-8)
        s.A = [np.eye(K) * RIDGE, np.eye(K) * RIDGE]; s.b = [np.zeros((K, R)), np.zeros((K, R))]
        s.w = [np.zeros((K, R)), np.zeros((K, R))]
        s.psi = np.full((n, R), np.nan, dtype=np.float32); s.scored = np.zeros(n, bool)      # n = this stream's events
    def update(s, x, t, y, ok, j):
        if s.n > 1:
            sd = np.sqrt(s.M2x / (s.n - 1)); sd[sd < 1e-8] = 1.0; z = (x - s.mx) / sd
        else:
            z = np.zeros_like(x)
        s.n += 1; dl = x - s.mx; s.mx += dl / s.n; s.M2x += dl * (x - s.mx)
        z = np.append(z, 1.0)
        pr = 1 / (1 + np.exp(-np.clip(z @ s.wp, -30, 30))); pi = min(max(pr, CLIP), 1 - CLIP)
        if ok and OVERLAP <= pr <= 1 - OVERLAP:
            mu0 = z @ s.w[0]; mu1 = z @ s.w[1]
            s.psi[j] = t * (y - mu1) / pi - (1 - t) * (y - mu0) / (1 - pi) + mu1 - mu0; s.scored[j] = True
        g = (t - pr) * z; s.Gp += g * g; s.wp += 0.1 * g / np.sqrt(s.Gp)
        s.A[t] += np.outer(z, z); s.b[t] += np.outer(z, y)
        if s.n % REFRESH == 0:
            for a_ in (0, 1): s.w[a_] = np.linalg.solve(s.A[a_], s.b[a_])

class CSOne:
    """Single-outcome reference (identical arithmetic to Chapter 4's CausalStreamState)."""
    def __init__(s, k):
        K = k + 1; s.n = 0; s.mx = np.zeros(k); s.M2x = np.zeros(k); s.wp = np.zeros(K); s.Gp = np.full(K, 1e-8)
        s.A = [np.eye(K) * RIDGE, np.eye(K) * RIDGE]; s.b = [np.zeros(K), np.zeros(K)]; s.w = [np.zeros(K), np.zeros(K)]; s.sum = 0.0; s.m = 0
    def update(s, x, t, y, ok):
        if s.n > 1:
            sd = np.sqrt(s.M2x / (s.n - 1)); sd[sd < 1e-8] = 1.0; z = (x - s.mx) / sd
        else:
            z = np.zeros_like(x)
        s.n += 1; dl = x - s.mx; s.mx += dl / s.n; s.M2x += dl * (x - s.mx); z = np.append(z, 1.0)
        pr = 1 / (1 + np.exp(-np.clip(z @ s.wp, -30, 30))); pi = min(max(pr, CLIP), 1 - CLIP)
        if ok and OVERLAP <= pr <= 1 - OVERLAP:
            mu0 = z @ s.w[0]; mu1 = z @ s.w[1]
            s.sum += t * (y - mu1) / pi - (1 - t) * (y - mu0) / (1 - pi) + mu1 - mu0; s.m += 1
        g = (t - pr) * z; s.Gp += g * g; s.wp += 0.1 * g / np.sqrt(s.Gp)
        s.A[t] += np.outer(z, z); s.b[t] += y * z
        if s.n % REFRESH == 0:
            for a_ in (0, 1): s.w[a_] = np.linalg.solve(s.A[a_], s.b[a_])

section("3a. CHECK: vectorised estimator = single-outcome estimator (first 50,000 events, 3 replications)")
n0 = min(50_000, NJ); mv = CSMulti(X.shape[1], n0, 3)
for i in range(n0): mv.update(X[i], int(T[i]), Ysyn[i, :3], i >= 10_000, i)
worst = 0.0
for rcol in range(3):
    o = CSOne(X.shape[1])
    for i in range(n0): o.update(X[i], int(T[i]), float(Ysyn[i, rcol]), i >= 10_000)
    worst = max(worst, abs(o.sum / o.m - float(np.nanmean(mv.psi[:, rcol].astype(np.float64)))))
check("vectorised = single-outcome (largest |difference| of the means, float32 storage)", round(worst, 6), 0.0, tol=1e-5)
del mv

section(f"3b. STREAMS ({R_REPS} replications in one pass per stream)")
def run(mask, label, psi_out, sc_out):
    idx = np.where(mask)[0]; est = CSMulti(X.shape[1], len(idx), R_REPS); t1 = time.perf_counter()
    for i, j in enumerate(idx): est.update(X[j], int(T[j]), Ysyn[j], can_score[j], i)
    sec = time.perf_counter() - t1
    psi_out[idx] = est.psi; sc_out[idx] = est.scored
    say(f"  {label:18s}: {len(idx):>9,} events, scored {int(est.scored.sum()):>8,}, {sec / 60:.1f} min ({len(idx) / sec:,.0f} events/s)")
    SPEED[label] = len(idx) / sec
SPEED = {}
psiA1 = np.empty((NJ, R_REPS), np.float32); scA1 = np.zeros(NJ, bool); run(np.ones(NJ, bool), "A1 pooled", psiA1, scA1)
psiA2 = np.empty((NJ, R_REPS), np.float32); scA2 = np.zeros(NJ, bool)
run(hi, "A2 high tier", psiA2, scA2); run(~hi, "A2 rest", psiA2, scA2); gc.collect()
if os.path.exists("ch6_07_scores.parquet"):
    s7 = pd.read_parquet("ch6_07_scores.parquet", columns=["order", "psi_A1", "psi_A2_persistence"])
    if len(s7) == NJ and (s7["order"].to_numpy() == order_J).all():
        check("scored events = script 07's (pooled stream)", int((s7["psi_A1"].notna().to_numpy() != scA1).sum()), 0)
        check("scored events = script 07's (stratified streams)", int((s7["psi_A2_persistence"].notna().to_numpy() != scA2).sum()), 0)
    del s7
else:
    say("  ch6_07_scores.parquet not in this folder: cross-check with script 07 skipped")

# =============================================================================
# 4. METRICS
# =============================================================================
section("4. METRICS ON THE COMMON SCORED SET")
common = scA1 & scA2
mH, mR = common & hi, common & ~hi
truth_H = float(tau_true[mH].mean()); truth_R = float(tau_true[mR].mean()); truth_D = truth_H - truth_R
say(f"  common scored events {common.sum():,} (high {mH.sum():,}, rest {mR.sum():,}); truth on the common set: high {truth_H:.4f}, "
    f"rest {truth_R:.4f}, Delta {truth_D:.4f}")
def cr1(code, w):
    s_ = np.bincount(code, weights=w); g_ = int(np.count_nonzero(np.bincount(code))); return g_ / (g_ - 1) * float(np.sum(s_ ** 2))
def est_se(psi_col, m):
    """mean of the scores on m; store-clustered SE (registered) and two-way store-and-product SE (v1.2, descriptive)"""
    x = psi_col[m].astype(np.float64); n = len(x); mu = x.mean(); w = (x - mu) / n
    vs, vp, vsp = cr1(scode[m], w), cr1(pcode[m], w), cr1(spcode[m], w)
    return mu, float(np.sqrt(vs)), float(np.sqrt(max(vs + vp - vsp, vs, vp)))
hi_idx = np.where(mH)[0]; post = dom[hi_idx] >= CHANGE_DAY
def delay(psi_col):
    x = psi_col[hi_idx].astype(np.float64); cs = np.concatenate([[0.0], np.cumsum(x)])
    k_ = np.arange(1, len(x) + 1); lo = np.maximum(0, k_ - WINDOW); wmean = (cs[k_] - cs[lo]) / (k_ - lo)
    first_post = int(np.argmax(post)) if post.any() else None
    if first_post is None: return np.nan, np.nan
    above_at_change = bool(wmean[first_post - 1] > MID) if first_post > 0 else False
    below = wmean < MID
    run_ = 0
    for k2 in range(first_post, len(x)):
        run_ = run_ + 1 if below[k2] else 0
        if run_ >= STAY: return float(k2 - STAY + 1 - first_post), above_at_change
    return np.nan, above_at_change
rows = []
for arm, psi, sc_ in (("A1", psiA1, scA1), ("A2", psiA2, scA2)):
    oH, oR = sc_ & hi, sc_ & ~hi; tHo_true = float(tau_true[oH].mean()); tRo_true = float(tau_true[oR].mean())
    for rcol in range(R_REPS):
        tH, sH, sH2 = est_se(psi[:, rcol], mH); tR, sR, sR2 = est_se(psi[:, rcol], mR)
        tHo, sHo, _ = est_se(psi[:, rcol], oH)
        dly, above = delay(psi[:, rcol])
        rows.append({"arm": arm, "rep": rcol, "tau_high": tH, "se_high": sH, "se2_high": sH2, "tau_rest": tR, "se_rest": sR,
                     "cover_high": abs(tH - truth_H) <= 1.96 * sH, "cover_rest": abs(tR - truth_R) <= 1.96 * sR,
                     "cover2_high": abs(tH - truth_H) <= 1.96 * sH2, "cover2_rest": abs(tR - truth_R) <= 1.96 * sR2,
                     "delta": tH - tR, "delay_events": dly, "above_mid_at_change": above,
                     "own_tau_high": tHo, "own_truth_high": tHo_true, "own_cover_high": abs(tHo - tHo_true) <= 1.96 * sHo})
reps = pd.DataFrame(rows); reps.to_csv("ch6_08_reps.csv", index=False)
SUM = {}
for arm in ("A1", "A2"):
    q = reps[reps["arm"] == arm]
    SUM[arm] = {"bias_high": float(q["tau_high"].mean() - truth_H), "rmse_high": float(np.sqrt(((q["tau_high"] - truth_H) ** 2).mean())),
                "coverage_high": float(q["cover_high"].mean()), "bias_rest": float(q["tau_rest"].mean() - truth_R),
                "rmse_rest": float(np.sqrt(((q["tau_rest"] - truth_R) ** 2).mean())), "coverage_rest": float(q["cover_rest"].mean()),
                "bias_delta": float(q["delta"].mean() - truth_D), "rmse_delta": float(np.sqrt(((q["delta"] - truth_D) ** 2).mean())),
                "median_delay": float(q["delay_events"].median()), "share_detected": float(q["delay_events"].notna().mean()),
                "share_above_mid_at_change": float(q["above_mid_at_change"].mean()),
                "coverage2_high": float(q["cover2_high"].mean()), "coverage2_rest": float(q["cover2_rest"].mean()),
                "mean_se_high": float(q["se_high"].mean()), "sd_tau_high": float(q["tau_high"].std()),
                "own_rmse_high": float(np.sqrt(((q["own_tau_high"] - q["own_truth_high"]) ** 2).mean())),
                "own_coverage_high": float(q["own_cover_high"].mean())}
    s_ = SUM[arm]
    say(f"  {arm}: high bias {s_['bias_high']:+.4f}, RMSE {s_['rmse_high']:.4f}, coverage {100 * s_['coverage_high']:.0f}% | rest bias "
        f"{s_['bias_rest']:+.4f}, RMSE {s_['rmse_rest']:.4f}, coverage {100 * s_['coverage_rest']:.0f}% | Delta bias {s_['bias_delta']:+.4f}, "
        f"RMSE {s_['rmse_delta']:.4f}")
    say(f"      two-way CI coverage: high {100 * s_['coverage2_high']:.0f}%, rest {100 * s_['coverage2_rest']:.0f}% | mean store SE (high) "
        f"{s_['mean_se_high']:.4f} vs SD over replications {s_['sd_tau_high']:.4f} | own scored set: high RMSE {s_['own_rmse_high']:.4f}, "
        f"coverage {100 * s_['own_coverage_high']:.0f}%")
    say(f"      detection: median delay {s_['median_delay']:,.0f} scored high-tier events after 13 June; detected in "
        f"{100 * s_['share_detected']:.0f}% of reps; windowed estimate above the midpoint at the change in {100 * s_['share_above_mid_at_change']:.0f}%")

pv = reps.pivot(index="rep", columns="arm")
d_delay = pv["delay_events"]["A2"] - pv["delay_events"]["A1"]; err = (pv["tau_high"] - truth_H).abs()
PAIR = {"median_delay_A2_minus_A1": float(d_delay.median()), "share_A2_earlier": float((d_delay < 0).mean()),
        "share_A2_smaller_error_high": float((err["A2"] < err["A1"]).mean())}
say(f"  paired over replications (same noise in both arms): delay A2 - A1 median {PAIR['median_delay_A2_minus_A1']:+,.0f} events, "
    f"A2 earlier in {100 * PAIR['share_A2_earlier']:.0f}% of reps; A2's high-tier error smaller in {100 * PAIR['share_A2_smaller_error_high']:.0f}%")
say("  note: X, T and the order are fixed across replications (only the noise changes), so the SD over replications is the noise part")
say("  of the sampling variance; the clustered SEs also include the design part.")

section("5. PRE-REGISTERED DECISIONS")
D = {"HA3_rmse_A2_lt_A1": SUM["A2"]["rmse_high"] < SUM["A1"]["rmse_high"],
     "HA3_coverage_A2_ge_90": SUM["A2"]["coverage_high"] >= 0.90,
     "HA4_median_delay_A2_lt_A1": bool(SUM["A2"]["median_delay"] < SUM["A1"]["median_delay"])}
for k_, v_ in D.items(): say(f"  {k_:28s}: {'SUPPORTED' if v_ else 'NOT SUPPORTED'}")
RES.update({"speed": SPEED, "truth_common": {"high": truth_H, "rest": truth_R, "delta": truth_D}, "n_common": int(common.sum()),
            "summary": SUM, "paired": PAIR, "decisions": D, "checks": CHECKS, "minutes": round((time.time() - T0) / 60, 1),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(RES), open("ch6_08_results.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min. "
    "Send ch6_08_log.txt back.")
LOG.close()