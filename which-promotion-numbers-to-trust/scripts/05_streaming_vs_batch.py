# -*- coding: utf-8 -*-
"""
Created on Sat Oct 24 14:37:32 2026

@author: info
"""

# ch6_05_stream_v1.py   (version 1, 24 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 05: streaming versus batch on one sample and one coding.
#   E2   CausalStream (CS-RLS, Chapter 4 estimator and settings) on the 522-product sample S6, date order,
#        any discount T (main) and markdown >= 10% T10 (sensitivity); per-event scores saved, so the
#        standard error can be clustered by store (Chapter 4's full-sample SEs were not clustered).
#   E1d  batch cross-fitted AIPW with Chapter 4's covariates and Chapter 4's batch code (linear and boosted),
#        averaged over exactly the rows that E2 scored (T only).
# Test: H2 |E2 - E1d(boosted)| <= delta = 0.01 (log scale); also the v1 rule (gap within the half-width of
#   E1d's 95% CI). Completes H1 (E1d, E2 positive with CI excluding 0). Design: claude/ch6-design-v2.md.
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# NEEDS: C:\Users\info\Desktop\CCPE correction\ccpe_twonode_v1.py  (only for the identity check of the estimator)
# RUN (Anaconda Prompt):
#     cd "C:\Users\info\Desktop\PILLAR 3\chapter6"
#     python ch6_05_stream_v1.py            everything (about 70-80 min on your laptop), or in two parts, IN THIS ORDER:
#     python ch6_05_stream_v1.py stream     E2 for T and T10, positivity diagnostic   (about 30 min)
#     python ch6_05_stream_v1.py batch      E1d on E2's scored rows, H2             (about 40-50 min)
#
# MEMORY: stream part about 3 GB; batch part about 5.2 GB at its peak (Chapter 4's default boosted learner keeps a
#   validation copy of the training rows). Close other programs before the batch part. If Windows reports a
#   MemoryError, tell me: there is a lower-memory variant (early stopping off), which would be recorded as a change.
# INPUTS (this folder): ch6_sample.parquet (script 01); ch6_04_scores_main.parquet (script 04, diagnostic only)
# OUTPUTS (this folder):
#     ch6_05_stream_T.parquet, ch6_05_stream_T10.parquet  per event (key "order"): scored flag, online
#                                     propensity, scores psi (log and units)   [written by the stream part]
#     ch6_05_trajectory_T.csv, ch6_05_trajectory_T10.csv   running estimate every 100,000 events
#     ch6_05_results[_<part>].json, ch6_05_log[_<part>].txt   <-- send me the log(s)
#
# ESTIMATOR: the CausalStreamState class of ccpe_twonode_v1.py, copied unchanged except that each event's
#   score and scored flag are recorded. Check: on the first 200,000 events the copy and the original give the
#   same estimate to 1e-12. Settings as Chapter 4: warm-up 10,000; scored only if 0.1 <= online propensity <= 0.9;
#   propensity clipped to [0.01, 0.99]; ridge 1; refresh every 500 events.
# COVARIATES (as Chapter 4's full-sample run, ch4_fulldata_v1.py): weather (4), holiday, activity, first-category
#   and day-of-week dummies, past-only product and store mean sales (units), past-only product share of the
#   contrast's treatment, two "seen before" flags. Expected 45 covariates.
# BATCH (E1d): Chapter 4's batch_aipw code (ccpe_rerun_main_v2.py): 5 random row folds (seed 42); linear =
#   standardised logistic + ridge (alpha 1); boosted = sklearn HistGradientBoosting with default settings;
#   propensity clipped to [0.01, 0.99]. Scores are averaged over E2's scored rows.
# CHECK VALUES: S6 4,394,583 rows; 45 covariates (Chapter 4 full sample); copy = original estimator.
#   For reference only (different sample by 368 rows of product 267): Chapter 4 full-sample run, any discount,
#   log +0.1241, 1,732,728 scored; T10 log +0.0768, 852,252 scored.
# ---------------------------------------------------------------

import os, sys, json, time, platform, gc
import numpy as np
import pandas as pd

VERSION = "ch6_05_stream_v1.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
CCPE = r"C:\Users\info\Desktop\CCPE correction"
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]; CCPE = os.environ.get("CH6_TEST_CCPE", CCPE)
os.chdir(FOLDER)
PART = sys.argv[1].lower() if len(sys.argv) > 1 else "all"
if PART not in ("all", "stream", "batch"):
    sys.exit("Use:  python ch6_05_stream_v1.py   (or 'stream', then 'batch')")
SUFFIX = "" if PART == "all" else f"_{PART}"
DELTA = 0.01
WARMUP = 10_000; CLIP = 0.01; OVERLAP = 0.10; RIDGE = 1.0; REFRESH = 500; SEED = 42
TRAJ_EVERY = 100_000

LOG = open(f"ch6_05_log{SUFFIX}.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n"); LOG.flush()
def section(t):
    say(""); say("=" * 78); say(t); say("=" * 78)
CHECKS = []
def check(name, value, expected, tol=None):
    ok = (abs(value - expected) <= tol) if tol is not None else (value == expected)
    CHECKS.append({"check": name, "value": value, "expected": expected, "pass": bool(ok)})
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value}   (expected {expected}{'' if tol is None else f' +/- {tol}'})")
def pct(t): return 100.0 * (np.exp(t) - 1.0)

import sklearn
RES = {"script": VERSION, "part": PART, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__,
                   "numpy": np.__version__, "sklearn": sklearn.__version__, "cpus": os.cpu_count()},
       "settings": {"warmup": WARMUP, "clip": CLIP, "overlap": OVERLAP, "ridge": RIDGE, "refresh": REFRESH, "delta": DELTA}}
say(f"{VERSION}   started {RES['started']}   part: {PART}")
T0 = time.time()

# =============================================================================
# CausalStream (copy of ccpe_twonode_v1.CausalStreamState; records each score)
# =============================================================================
class CausalStreamRec:
    def __init__(s, k, n_events):
        K = k + 1
        s.n = 0; s.mx = np.zeros(k); s.M2x = np.zeros(k)
        s.wp = np.zeros(K); s.Gp = np.full(K, 1e-8)
        s.A = [np.eye(K) * RIDGE, np.eye(K) * RIDGE]; s.b = [np.zeros(K), np.zeros(K)]
        s.w = [np.zeros(K), np.zeros(K)]
        s.tau = 0.0; s.m = 0; s.M2 = 0.0
        s.psi = np.full(n_events, np.nan, dtype=np.float64); s.pr = np.empty(n_events, dtype=np.float32)
    def update(s, x, t, y):
        i = s.n
        if s.n > 1:
            sd = np.sqrt(s.M2x / (s.n - 1)); sd[sd < 1e-8] = 1.0; z = (x - s.mx) / sd
        else:
            z = np.zeros_like(x)
        s.n += 1; d = x - s.mx; s.mx += d / s.n; s.M2x += d * (x - s.mx)
        z = np.append(z, 1.0)
        pr = 1 / (1 + np.exp(-np.clip(z @ s.wp, -30, 30))); pi = min(max(pr, CLIP), 1 - CLIP)
        mu0 = z @ s.w[0]; mu1 = z @ s.w[1]
        s.pr[i] = pr
        if i >= WARMUP and OVERLAP <= pr <= 1 - OVERLAP:
            psi = t * (y - mu1) / pi - (1 - t) * (y - mu0) / (1 - pi) + mu1 - mu0
            s.m += 1; dd = psi - s.tau; s.tau += dd / s.m; s.M2 += dd * (psi - s.tau)
            s.psi[i] = psi
        g = (t - pr) * z; s.Gp += g * g; s.wp += 0.1 * g / np.sqrt(s.Gp)
        s.A[t] += np.outer(z, z); s.b[t] += y * z
        if s.n % REFRESH == 0:
            for a in (0, 1): s.w[a] = np.linalg.solve(s.A[a], s.b[a])
    def result(s):
        se = float(np.sqrt(s.M2 / (s.m - 1)) / np.sqrt(s.m)) if s.m > 1 else float("nan")
        return {"ate": float(s.tau), "se": se, "events_seen": int(s.n), "events_scored": int(s.m)}

class PairRec:
    """Two recording estimators on the same events: sales units and log(1 + sales), as ccpe_twonode_v1.Pair."""
    def __init__(s, k, n): s.raw = CausalStreamRec(k, n); s.log = CausalStreamRec(k, n)
    def update(s, x, t, y):
        t = int(t); s.raw.update(x, t, y); s.log.update(x, t, float(np.log1p(max(y, 0.0))))

# =============================================================================
# 1. LOAD AND BUILD CHAPTER 4 COVARIATES
# =============================================================================
section("1. LOAD")
df = pd.read_parquet("ch6_sample.parquet", columns=["order", "dt", "product_id", "store_id", "first_category_id",
                     "sale_amount", "T", "T10", "holiday_flag", "activity_flag", "precpt", "avg_temperature",
                     "avg_humidity", "avg_wind_level"])
N = len(df)
check("S6 rows", N, 4_394_583)
order = df["order"].to_numpy(); store = df["store_id"].to_numpy()
sid, scode = np.unique(store, return_inverse=True); G = len(sid)
Yu = df["sale_amount"].to_numpy(dtype=float); Yl = np.log1p(np.maximum(Yu, 0.0))

def build_X(tname, dtype=np.float64):
    """Chapter 4 covariates (ch4_fulldata_v1.build), on S6 in stream order, filled into one preallocated array
    (same columns and order as Chapter 4: 6 numeric, first-category dummies, day-of-week dummies, 5 history)."""
    T = df[tname].to_numpy().astype(int)
    c1 = pd.factorize(df["first_category_id"], sort=True)[0]; L1 = int(c1.max()) + 1
    dow = pd.to_datetime(df["dt"]).dt.dayofweek.to_numpy()
    k = 6 + (L1 - 1) + 6 + 5
    X = np.empty((N, k), dtype=dtype)
    for j, c in enumerate(["holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]):
        X[:, j] = df[c].to_numpy(dtype=np.float64)
    col = 6
    for lev in range(1, L1):                      # get_dummies(..., drop_first=True): lowest category dropped
        X[:, col] = (c1 == lev); col += 1
    for d_ in range(1, 7):                        # day of week 1..6 (Monday dropped)
        X[:, col] = (dow == d_); col += 1
    def past_mean(key, v):
        g = pd.Series(v).groupby(key.to_numpy()); return ((g.cumsum() - v) / g.cumcount().replace(0, np.nan)).to_numpy()
    pp = past_mean(df["product_id"], Yu); ps = past_mean(df["store_id"], Yu); pdisc = past_mean(df["product_id"], T.astype(float))
    X[:, col] = np.nan_to_num(pp); X[:, col + 1] = np.nan_to_num(ps); X[:, col + 2] = np.nan_to_num(pdisc)
    X[:, col + 3] = ~np.isnan(pp); X[:, col + 4] = ~np.isnan(ps)
    del pp, ps, pdisc, c1, dow; gc.collect()
    return X, T

def cr1_mean(psi_sub, scode_sub):
    n = len(psi_sub); m = float(psi_sub.mean())
    s_g = np.bincount(scode_sub, weights=(psi_sub - m) / n, minlength=G)
    return m, float(np.sqrt(G / (G - 1) * np.sum(s_g ** 2)))

def fmt(lbl, t, se):
    lo, hi = t - 1.96 * se, t + 1.96 * se
    say(f"  {lbl:52s} {t:+.4f} (SE {se:.4f}) [{lo:+.4f}, {hi:+.4f}] = {pct(t):+.2f}% [{pct(lo):+.2f}, {pct(hi):+.2f}]")
    return {"tau": float(t), "se": float(se), "ci": [float(lo), float(hi)], "pct": float(pct(t)),
            "pct_ci": [float(pct(lo)), float(pct(hi))]}

# =============================================================================
# 2. STREAM PART
# =============================================================================
if PART in ("all", "stream"):
    section("2a. POSITIVITY DIAGNOSTIC OF SCRIPT 04's MAIN PROPENSITY (activity flag)")
    act = df["activity_flag"].to_numpy(); Tm = df["T"].to_numpy()
    DG = {"share_activity_days": float(act.mean()),
          "share_T_on_activity_days": float(Tm[act == 1].mean()), "share_T_on_other_days": float(Tm[act == 0].mean())}
    say(f"  share of rows on activity days {100 * DG['share_activity_days']:.2f}%; discounted on activity days "
        f"{100 * DG['share_T_on_activity_days']:.2f}%, on other days {100 * DG['share_T_on_other_days']:.2f}%")
    if os.path.exists("ch6_04_scores_main.parquet"):
        sc = pd.read_parquet("ch6_04_scores_main.parquet", columns=["order", "pi"])
        check("script 04 scores aligned with sample", bool((sc["order"].to_numpy() == order).all()), True)
        pi4 = sc["pi"].to_numpy()
        for a, lab in ((1, "activity days"), (0, "other days")):
            m = act == a
            DG[f"{lab}: pi>0.99"] = float(np.mean(pi4[m] > 0.99)); DG[f"{lab}: pi<0.01"] = float(np.mean(pi4[m] < 0.01))
            DG[f"{lab}: in overlap"] = float(np.mean((pi4[m] >= 0.1) & (pi4[m] <= 0.9)))
            say(f"  {lab:13s}: propensity > 0.99 {100 * DG[f'{lab}: pi>0.99']:.2f}%; < 0.01 {100 * DG[f'{lab}: pi<0.01']:.2f}%; "
                f"in overlap [0.1, 0.9] {100 * DG[f'{lab}: in overlap']:.2f}%")
        DG["all: pi>0.99"] = float(np.mean(pi4 > 0.99)); DG["all: pi<0.01"] = float(np.mean(pi4 < 0.01))
        say(f"  all rows     : propensity > 0.99 {100 * DG['all: pi>0.99']:.2f}%; < 0.01 {100 * DG['all: pi<0.01']:.2f}%")
        del sc, pi4
    else:
        say("  ch6_04_scores_main.parquet not found: propensity part of the diagnostic skipped")
    RES["positivity_diagnostic"] = DG

    section("2b. IDENTITY CHECK: recording copy vs Chapter 4's original estimator (first 200,000 events)")
    X, T = build_X("T")
    check("covariates (as Chapter 4 full sample)", X.shape[1], 45)
    sys.path.insert(0, CCPE)
    try:
        from ccpe_twonode_v1 import Pair
        n0 = min(200_000, N)
        o = Pair(X.shape[1]); c = PairRec(X.shape[1], n0)
        for i in range(n0):
            o.update(X[i], T[i], Yu[i]); c.update(X[i], T[i], Yu[i])
        ro = o.result()
        d_log = abs(ro["log1p_sales"]["ate"] - c.log.result()["ate"]); d_raw = abs(ro["sales_units"]["ate"] - c.raw.result()["ate"])
        say(f"  original: log {ro['log1p_sales']['ate']:+.6f}, units {ro['sales_units']['ate']:+.6f}; copy: log "
            f"{c.log.result()['ate']:+.6f}, units {c.raw.result()['ate']:+.6f}")
        check("copy = original (log), |difference|", float(d_log), 0.0, tol=1e-12)
        check("copy = original (units), |difference|", float(d_raw), 0.0, tol=1e-12)
        check("copy = original: scored events", c.log.result()["events_scored"], ro["log1p_sales"]["events_scored"])
        del o, c
    except ImportError:
        say(f"  ccpe_twonode_v1.py not found in {CCPE}: identity check skipped (the copy is unchanged code)")

    STREAM = {}
    for tname in ("T", "T10"):
        section(f"2c. E2 CAUSALSTREAM ON S6, {'any discount T (main)' if tname == 'T' else 'markdown >= 10% T10 (sensitivity)'}")
        if tname != "T":
            X, T = build_X(tname)
        say(f"  {N:,} events, {X.shape[1]} covariates, treated share {100 * T.mean():.2f}%")
        est = PairRec(X.shape[1], N); traj = []
        t1 = time.perf_counter()
        for i in range(N):
            est.update(X[i], T[i], Yu[i])
            if (i + 1) % TRAJ_EVERY == 0 or i + 1 == N:
                rl, ru = est.log.result(), est.raw.result()
                traj.append({"events": i + 1, "log_ate": rl["ate"], "log_se": rl["se"], "units_ate": ru["ate"], "units_se": ru["se"],
                             "scored": rl["events_scored"]})
                if (i + 1) % 500_000 == 0 or i + 1 == N:
                    say(f"  {i + 1:,}/{N:,}  log {rl['ate']:+.4f}  units {ru['ate']:+.4f}  scored {rl['events_scored']:,}  "
                        f"({time.perf_counter() - t1:.0f} s)")
        sec = time.perf_counter() - t1
        scored = ~np.isnan(est.log.psi)
        check(f"{tname}: scored set identical for log and units", bool((scored == ~np.isnan(est.raw.psi)).all()), True)
        R = {"events": N, "covariates": int(X.shape[1]), "treated_share": float(T.mean()), "seconds": round(sec, 1),
             "events_per_sec": round(N / sec, 1), "n_scored": int(scored.sum()), "share_scored": float(scored.mean())}
        for out, st in (("log", est.log), ("units", est.raw)):
            r = st.result(); m, se_cl = cr1_mean(st.psi[scored], scode[scored])
            R[out] = {"ate": r["ate"], "se_streaming": r["se"], "se_store_clustered": se_cl,
                      "check_mean_of_saved_scores": m}
        R["log"]["summary"] = fmt(f"E2 {tname}, log scale, store-clustered SE", R["log"]["ate"], R["log"]["se_store_clustered"])
        say(f"  {'':52s} streaming (Welford) SE {R['log']['se_streaming']:.4f}; clustering multiplies it by "
            f"{R['log']['se_store_clustered'] / R['log']['se_streaming']:.2f}")
        say(f"  E2 {tname}, units: {R['units']['ate']:+.4f} (streaming SE {R['units']['se_streaming']:.4f}; "
            f"store-clustered {R['units']['se_store_clustered']:.4f})")
        say(f"  scored {R['n_scored']:,} of {N:,} events ({100 * R['share_scored']:.1f}%); {N / sec:,.0f} events/s; {sec / 60:.1f} min")
        check(f"{tname}: mean of saved scores = running estimate", abs(R["log"]["check_mean_of_saved_scores"] - R["log"]["ate"]), 0.0, tol=1e-9)
        pd.DataFrame({"order": order, "scored": scored, "pr_online": est.log.pr,
                      "psi_log": est.log.psi.astype(np.float32), "psi_units": est.raw.psi.astype(np.float32)}).to_parquet(
            f"ch6_05_stream_{tname}.parquet", index=False)
        pd.DataFrame(traj).to_csv(f"ch6_05_trajectory_{tname}.csv", index=False)
        say(f"  saved ch6_05_stream_{tname}.parquet and ch6_05_trajectory_{tname}.csv")
        STREAM[tname] = R
        del est; gc.collect()
    RES["E2"] = STREAM
    del X, T; gc.collect()

# =============================================================================
# 3. BATCH PART: E1d on E2's scored rows, H2
# =============================================================================
if PART in ("all", "batch"):
    section("3. E1d BATCH AIPW (Chapter 4 code and covariates) ON E2's SCORED ROWS, any discount T")
    if not os.path.exists("ch6_05_stream_T.parquet"):
        sys.exit("ch6_05_stream_T.parquet not found: run  python ch6_05_stream_v1.py stream  first.")
    st = pd.read_parquet("ch6_05_stream_T.parquet")
    check("stream file aligned with sample", bool((st["order"].to_numpy() == order).all()), True)
    keep = st["scored"].to_numpy(); psi_s = st["psi_log"].to_numpy(dtype=np.float64)
    e2, e2se = cr1_mean(psi_s[keep], scode[keep])
    say(f"  E2 (from the stream file): {e2:+.4f} (store-clustered SE {e2se:.4f}), {keep.sum():,} scored rows")
    X, T = build_X("T", dtype=np.float32)    # stored as float32; each fold's rows are copied once, as float64
    say(f"  covariate matrix {X.shape[0]:,} x {X.shape[1]} (float32, {X.nbytes / 1e9:.2f} GB)")
    del df; gc.collect()
    def rows64(idx, chunk=500_000):
        out = np.empty((len(idx), X.shape[1]), dtype=np.float64)
        for a_ in range(0, len(idx), chunk):
            out[a_:a_ + chunk] = X[idx[a_:a_ + chunk]]
        return out
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    BATCH = {}
    for kind in ("linear", "boosted"):
        t1 = time.time()
        pi = np.zeros(N); mu0 = np.zeros(N); mu1 = np.zeros(N)
        for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X), 1):   # Chapter 4 batch_aipw
            Xtr, Xte = rows64(tr), rows64(te)
            if kind == "linear":
                sc_ = StandardScaler(copy=False).fit(Xtr); Xtr = sc_.transform(Xtr); Xte = sc_.transform(Xte)   # in place
                pm = LogisticRegression(max_iter=2000); m0 = Ridge(alpha=RIDGE); m1 = Ridge(alpha=RIDGE)
            else:
                pm = HistGradientBoostingClassifier(random_state=SEED)
                m0 = HistGradientBoostingRegressor(random_state=SEED); m1 = HistGradientBoostingRegressor(random_state=SEED)
            Ttr, Ytr = T[tr], Yl[tr]
            pm.fit(Xtr, Ttr); pi[te] = pm.predict_proba(Xte)[:, 1]; del pm; gc.collect()
            c0 = Ttr == 0
            m0.fit(Xtr[c0], Ytr[c0]); mu0[te] = m0.predict(Xte); del m0; gc.collect()
            m1.fit(Xtr[~c0], Ytr[~c0]); mu1[te] = m1.predict(Xte); del m1, Xtr, Xte; gc.collect()
            say(f"  [{kind}] fold {k}/5  {time.time() - t1:.0f} s")
        pic = np.clip(pi, CLIP, 1 - CLIP)
        psi = T * (Yl - mu1) / pic - (1 - T) * (Yl - mu0) / (1 - pic) + mu1 - mu0
        m, se = cr1_mean(psi[keep], scode[keep])
        own = (pi >= OVERLAP) & (pi <= 1 - OVERLAP); m2, se2 = cr1_mean(psi[own], scode[own])
        BATCH[kind] = {"on_E2_rows": fmt(f"E1d batch {kind}, on E2's scored rows", m, se),
                       "own_overlap": fmt(f"(info) batch {kind}, its own overlap rows", m2, se2),
                       "own_overlap_rows": int(own.sum()), "share_outside_clip": float(((pi < CLIP) | (pi > 1 - CLIP)).mean()),
                       "minutes": round((time.time() - t1) / 60, 1)}
        say(f"  [{kind}] own overlap rows {own.sum():,}; propensity outside clip {100 * BATCH[kind]['share_outside_clip']:.2f}%; "
            f"{BATCH[kind]['minutes']} min")
    RES["E1d"] = BATCH
    RES["E2_from_file"] = {"tau": e2, "se_store_clustered": e2se, "n_scored": int(keep.sum())}

    section("4. PRE-REGISTERED DECISIONS (H1 completion, H2; design v2.1)")
    b = BATCH["boosted"]["on_E2_rows"]; gap = e2 - b["tau"]; half = 1.96 * b["se"]
    D = {"H1_E2": (e2 - 1.96 * e2se) > 0, "H1_E1d_boosted": b["ci"][0] > 0, "H1_E1d_linear": BATCH["linear"]["on_E2_rows"]["ci"][0] > 0,
         "H2_abs_gap_le_delta": abs(gap) <= DELTA, "H2_v1_rule_gap_within_E1d_halfwidth": abs(gap) < half}
    for k_, v_ in D.items():
        say(f"  {k_:38s}: {'SUPPORTED' if v_ else 'NOT SUPPORTED'}")
    say(f"  H2 detail: E2 {e2:+.4f} - E1d(boosted) {b['tau']:+.4f} = {gap:+.4f} (delta {DELTA}; E1d half-width {half:.4f}); "
        f"E2 - E1d(linear) = {e2 - BATCH['linear']['on_E2_rows']['tau']:+.4f}")
    RES["decisions"] = D; RES["H2_gap"] = gap

section("SAVE")
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
RES.update({"checks": CHECKS, "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
json.dump(clean(RES), open(f"ch6_05_results{SUFFIX}.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min.")
say(f"Saved ch6_05_results{SUFFIX}.json and ch6_05_log{SUFFIX}.txt. Send the log back.")
LOG.close()