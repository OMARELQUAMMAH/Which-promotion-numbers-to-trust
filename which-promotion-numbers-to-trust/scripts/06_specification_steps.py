# -*- coding: utf-8 -*-
"""
Created on Sat Oct 24 15:46:02 2026

@author: info
"""

# ch6_06_ch5_ladders_v1.py   (version 1, 24 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 06: why Chapter 5's retail estimates differ from Chapters 3 and 4.
# Two ladders, each step changing ONE element, in the order fixed in claude/ch6-design-v2.md (v2.1-v2.4):
#
#   E5x  extensive margin (any discount), 7-day evaluation split:
#        S0  reproduce Chapter 5 (rows with sales > 0, 7 confounders incl. same-day stock, Chapter 5's AIPW:
#            in-sample logistic propensity, one ridge outcome model on [X, T], propensity clipped [0.05, 0.95])
#        S0b drop the 1,300 zero-price rows (Chapter 5 counted them as 100% discounts)
#        S1  drop same-day stock (post-treatment)
#        S2  include rows with zero sales (= Chapter 4's evaluation sample, 348,700 rows)
#        S3  add Chapter 4's covariates (first category, day of week, past-only product/store sales and product
#            discount share): 48 covariates
#        S4  Chapter 4's overlap rule (score only 0.1 <= propensity <= 0.9)
#        S5  Chapter 4's batch estimator (5-fold cross-fitted AIPW, separate outcome models per arm, clip 0.01),
#            linear and boosted
#   E5i  intensive margin (depth among discounted rows), contrast from depth 0.008 to 0.375 (Chapter 5's 5th and
#        95th percentiles), the SAME two points at every step:
#        I0  reproduce Chapter 5 (cubic B-spline, 6 uniform knots; linear specification alongside)
#        I0b drop the zero-price rows (depth 1.0)
#        I1  + product fixed effects
#        I2  + store and date fixed effects
#        I3  as I2 on the 90-day sample S6 (discounted rows with sales > 0)
#
# Tests: H5a (gate: S0 within 0.5 pp of +19.7%); H5b (S0b -> S2 moves the estimate by more than 0.01 log points;
#   predicted downward); H5c (S5 reported next to Chapter 4's +0.1366, no test); H5d (I1 contrast positive, CI
#   excluding 0). Gate for E5i (v2.4): I0 within 0.5 pp of -26.7%. A failed gate stops that ladder.
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN (Anaconda Prompt):
#     cd "C:\Users\info\Desktop\PILLAR 3\chapter6"
#     python ch6_06_ch5_ladders_v1.py          both ladders (about 10-20 min on your laptop)
#     python ch6_06_ch5_ladders_v1.py ext      extensive ladder only
#     python ch6_06_ch5_ladders_v1.py int      intensive ladder only
# INPUTS:
#     C:\Users\info\Desktop\CCPE correction\eval_cache.pkl  (evaluation split; or the .xlsx on the Desktop)
#     this folder: ch6_sample.parquet (script 01; only for step I3)
# OUTPUTS (this folder): ch6_06_ladder_ext.csv, ch6_06_ladder_int.csv, ch6_06_spline_curves.csv,
#     ch6_06_results[_<part>].json, ch6_06_log[_<part>].txt   <-- send me the log
#
# SEs: Chapter 5's own SE is printed at S0 / I0 (analytic iid for the AIPW; Chapter 5's spline CI was a 300-draw
#   bootstrap, quoted from its results file). Every step also gets a store-clustered SE (influence function).
# CHECK VALUES (from PILLAR 3\retail_FINAL_two_part_spline_results.txt, written by
#   PILLAR 3\synthetic new\detector_fpr_power_robustness_v2.py on 21 Sep 2026):
#   335,437 rows / 167,284 discounted / 168,153 not; depth range [0.0010, 1.0000]; +19.7% [19.2, 20.2];
#   linear slope +1.2103; contrast 0.0080 -> 0.3750 = -26.7%; curve at the 11 grid points.
#   Chapter 4 batch AIPW on the evaluation split (units, overlap): linear +0.2626, boosted +0.2762 (ccpe-code-audit).
# Memory: under 3 GB.
# ---------------------------------------------------------------

import os, sys, json, time, platform, gc
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
import sklearn

VERSION = "ch6_06_ch5_ladders_v1.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
EVAL_CACHE = r"C:\Users\info\Desktop\CCPE correction\eval_cache.pkl"
EVAL_XLSX = r"C:\Users\info\Desktop\eval_split FreshRetailNet-50K.xlsx"
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]; EVAL_CACHE = os.environ["CH6_TEST_EVAL"]; EVAL_XLSX = ""
os.chdir(FOLDER)
PART = sys.argv[1].lower() if len(sys.argv) > 1 else "all"
if PART not in ("all", "ext", "int"):
    sys.exit("Use:  python ch6_06_ch5_ladders_v1.py   (or 'ext' or 'int')")
SUFFIX = "" if PART == "all" else f"_{PART}"
DELTA = 0.01; SEED = 42
W_LO, W_HI = 0.008, 0.375                       # Chapter 5's 5th and 95th percentiles, fixed for every step
CH5_GRID = np.array([0.0030, 0.0543, 0.1055, 0.1568, 0.2080, 0.2593, 0.3105, 0.3618, 0.4130, 0.4643, 0.5155])
CH5_CURVE = np.array([43.6, -6.3, -15.8, -10.0, -0.8, 2.1, 0.5, -1.0, 2.1, 11.1, 19.2])
CH5_FEATURES = ["stock_hour6_22_cnt", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level",
                "holiday_flag", "activity_flag"]

LOG = open(f"ch6_06_log{SUFFIX}.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n"); LOG.flush()
def section(t):
    say(""); say("=" * 78); say(t); say("=" * 78)
CHECKS = []
def check(name, value, expected, tol=None):
    ok = (abs(float(value) - float(expected)) <= tol) if tol is not None else (value == expected)
    CHECKS.append({"check": name, "value": value, "expected": expected, "tol": tol, "pass": bool(ok)})
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value}   (expected {expected}{'' if tol is None else f' +/- {tol}'})")
    return ok
def pct(t): return 100.0 * (np.exp(t) - 1.0)

RES = {"script": VERSION, "part": PART, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__,
                   "numpy": np.__version__, "sklearn": sklearn.__version__, "cpus": os.cpu_count()},
       "settings": {"delta": DELTA, "contrast_points": [W_LO, W_HI]}}
say(f"{VERSION}   started {RES['started']}   part: {PART}   (sklearn {sklearn.__version__})")
T0 = time.time()

# =============================================================================
# helpers
# =============================================================================
def cluster_se(infl, codes):
    """CR1 standard error of a statistic whose influence contributions (already scaled) are infl."""
    G = int(codes.max()) + 1
    s = np.bincount(codes, weights=infl, minlength=G)
    used = int((np.bincount(codes, minlength=G) > 0).sum())
    return float(np.sqrt(used / (used - 1) * np.sum(s ** 2)))

def mean_with_se(psi, codes):
    n = len(psi); m = float(psi.mean())
    return m, float(psi.std(ddof=1) / np.sqrt(n)), cluster_se((psi - m) / n, codes)

def ch5_X(d, cols):
    """Chapter 5's covariate handling: numeric coercion, fillna(0), StandardScaler on the step's rows."""
    M = np.column_stack([pd.to_numeric(d[c], errors="coerce").fillna(0).to_numpy(float) for c in cols])
    return StandardScaler().fit_transform(M)

def aipw_ch5(X, T, Y):
    """Chapter 5's aipw_binary (detector_fpr_power_robustness_v2.py), returning per-row scores and propensity."""
    n = len(X)
    pm = LogisticRegression(max_iter=2000, C=1.0, random_state=42).fit(X, T)
    om = Ridge(alpha=1.0).fit(np.column_stack([X, T]), Y)
    pr = pm.predict_proba(X)[:, 1]; e = np.clip(pr, 0.05, 0.95)
    mu1 = om.predict(np.column_stack([X, np.ones(n)])); mu0 = om.predict(np.column_stack([X, np.zeros(n)]))
    psi = mu1 - mu0 + T * (Y - mu1) / e - (1 - T) * (Y - mu0) / (1 - e)
    return psi, pr

def aipw_ch4(X, T, Y, kind):
    """Chapter 4's batch_aipw (ccpe_rerun_main_v2.py): 5 random folds, per-arm outcome models, clip 0.01."""
    n = len(Y); pi = np.zeros(n); mu0 = np.zeros(n); mu1 = np.zeros(n)
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
        if kind == "linear":
            sc = StandardScaler().fit(X[tr]); Xtr = sc.transform(X[tr]); Xte = sc.transform(X[te])
            pm = LogisticRegression(max_iter=2000); m0 = Ridge(alpha=1.0); m1 = Ridge(alpha=1.0)
        else:
            Xtr, Xte = X[tr], X[te]
            pm = HistGradientBoostingClassifier(random_state=SEED)
            m0 = HistGradientBoostingRegressor(random_state=SEED); m1 = HistGradientBoostingRegressor(random_state=SEED)
        pm.fit(Xtr, T[tr]); pi[te] = pm.predict_proba(Xte)[:, 1]
        m0.fit(Xtr[T[tr] == 0], Y[tr][T[tr] == 0]); mu0[te] = m0.predict(Xte)
        m1.fit(Xtr[T[tr] == 1], Y[tr][T[tr] == 1]); mu1[te] = m1.predict(Xte)
    pic = np.clip(pi, 0.01, 0.99)
    psi = T * (Y - mu1) / pic - (1 - T) * (Y - mu0) / (1 - pic) + mu1 - mu0
    return psi, pi

def fe_resid(M, codes_list, tol=1e-9, maxit=5000):
    """Remove group means for each set of codes (one set: exact; several: alternating projections)."""
    M = np.array(M, dtype=np.float64, copy=True)
    if M.ndim == 1: M = M[:, None]
    sizes = [np.bincount(c).astype(float) for c in codes_list]
    for j in range(M.shape[1]):
        v = M[:, j]; scale = 1.0 + float(np.std(v))
        for it in range(maxit):
            for c, n in zip(codes_list, sizes):
                v -= (np.bincount(c, weights=v, minlength=len(n)) / np.maximum(n, 1))[c]
            if len(codes_list) == 1: break
            mx = max(np.abs(np.bincount(c, weights=v, minlength=len(n)) / np.maximum(n, 1)).max()
                     for c, n in zip(codes_list, sizes))
            if mx < tol * scale: break
        M[:, j] = v
    return M

def partial_on(X, *arrs):
    """Residuals of each array after OLS (with intercept) on X, as Chapter 5's LinearRegression partialling."""
    out = []
    for a in arrs:
        lr = LinearRegression().fit(X, a); out.append(a - lr.predict(X))
    return out

def codes_of(v):
    return pd.factorize(pd.Series(v), sort=True)[0].astype(np.int64)

# =============================================================================
# load the evaluation split
# =============================================================================
section("1. LOAD THE EVALUATION SPLIT")
if EVAL_CACHE and os.path.exists(EVAL_CACHE):
    ev = pd.read_pickle(EVAL_CACHE); say(f"Read {EVAL_CACHE}")
elif EVAL_XLSX and os.path.exists(EVAL_XLSX):
    say(f"Reading {EVAL_XLSX} (about 2 minutes)"); ev = pd.read_excel(EVAL_XLSX)
else:
    sys.exit("Evaluation split not found (eval_cache.pkl or the .xlsx).")
ev = ev.reset_index(drop=True)
ev["_row"] = np.arange(len(ev))
R = ev["discount"].astype(float).to_numpy(); S = ev["sale_amount"].astype(float).to_numpy()
check("eval rows", len(ev), 350_000)
base0 = S > 0                                                   # Chapter 5: sales > 0, all price ratios
W0 = 1.0 - R
T0all = (W0 > 1e-9).astype(int)
check("Ch 5 sample: rows with sales > 0", int(base0.sum()), 335_437)
check("Ch 5 sample: discounted (incl. zero-price rows)", int((base0 & (T0all == 1)).sum()), 167_284)
check("Ch 5 sample: zero-price rows among them", int((base0 & (R == 0)).sum()), 1_300)
RES["samples"] = {"eval_rows": int(len(ev)), "ch5_rows": int(base0.sum()), "ch5_discounted": int((base0 & (T0all == 1)).sum()),
                  "zero_price_with_sales": int((base0 & (R == 0)).sum())}

# =============================================================================
# 2. EXTENSIVE-MARGIN LADDER
# =============================================================================
EXT = []
def ext_row(step, change, d_rows, psi, store_codes, extra=None):
    m, se_iid, se_cl = mean_with_se(psi, store_codes)
    r = {"step": step, "change": change, "rows": int(d_rows), "tau": m, "se_iid": se_iid, "se_store": se_cl,
         "pct": float(pct(m)), "pct_ci_store": [float(pct(m - 1.96 * se_cl)), float(pct(m + 1.96 * se_cl))],
         "pct_ci_iid": [float(pct(m - 1.96 * se_iid)), float(pct(m + 1.96 * se_iid))]}
    if extra: r.update(extra)
    say(f"  {step:4s} {change:62s} n {d_rows:>9,}  tau {m:+.4f}  = {pct(m):+.2f}%  store-cl. [{r['pct_ci_store'][0]:+.2f}, "
        f"{r['pct_ci_store'][1]:+.2f}]  (iid [{r['pct_ci_iid'][0]:+.2f}, {r['pct_ci_iid'][1]:+.2f}])")
    EXT.append(r); return r

def ch4_covariates(d):
    """Chapter 4's 48 covariates on the evaluation split (ccpe_rerun_main_v2.py), d already in stream order."""
    Yu = d["sale_amount"].astype(float).to_numpy()
    parts = [d[["holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]].astype(float),
             pd.get_dummies(d["first_category_id"], prefix="cat1", drop_first=True).astype(float),
             pd.get_dummies(pd.to_datetime(d["dt"]).dt.dayofweek, prefix="dow", drop_first=True).astype(float)]
    def past_mean(key, v):
        g = pd.Series(v).groupby(key.to_numpy()); return ((g.cumsum() - v) / g.cumcount().replace(0, np.nan)).to_numpy()
    disc_share = (d["discount"] < 1).astype(float).to_numpy()
    h = pd.DataFrame({"prod_past_sales": past_mean(d["product_id"], Yu), "store_past_sales": past_mean(d["store_id"], Yu),
                      "prod_past_disc": past_mean(d["product_id"], disc_share)})
    h["prod_seen"] = (~h["prod_past_sales"].isna()).astype(float); h["store_seen"] = (~h["store_past_sales"].isna()).astype(float)
    parts.append(h.fillna(0.0))
    return pd.concat([p.reset_index(drop=True) for p in parts], axis=1).to_numpy(dtype=float)

GATE_EXT = None
if PART in ("all", "ext"):
    section("2. EXTENSIVE-MARGIN LADDER (any discount; log(1 + sales))")
    # S0
    d = ev[base0]; X = ch5_X(d, CH5_FEATURES); T = T0all[base0]; Y = np.log1p(d["sale_amount"].astype(float).to_numpy())
    sc = codes_of(d["store_id"])
    psi, pr = aipw_ch5(X, T, Y)
    r0 = ext_row("S0", "reproduce Chapter 5 (sales > 0, 7 confounders incl. stock, Ch 5 AIPW)", len(d), psi, sc)
    say(f"       Chapter 5 reported +19.7% [19.2, 20.2]; this run, Chapter 5's own (iid) CI: "
        f"[{r0['pct_ci_iid'][0]:.1f}, {r0['pct_ci_iid'][1]:.1f}]")
    GATE_EXT = check("H5a gate: S0 reproduces Chapter 5 within 0.5 pp", round(r0["pct"], 2), 19.7, tol=0.5)
    if os.environ.get("CH6_TEST_NOGATE"): GATE_EXT = True          # Claude's synthetic test only
    check("S0 iid CI lower bound (Ch 5: 19.2)", round(r0["pct_ci_iid"][0], 1), 19.2, tol=0.05)
    check("S0 iid CI upper bound (Ch 5: 20.2)", round(r0["pct_ci_iid"][1], 1), 20.2, tol=0.05)
    if not GATE_EXT:
        say("  H5a GATE FAILED: the extensive ladder stops here, as pre-registered. Send me the log.")
    else:
        # S0b drop zero-price rows
        b = base0 & (R > 0); d = ev[b]
        X = ch5_X(d, CH5_FEATURES); T = T0all[b]; Y = np.log1p(d["sale_amount"].astype(float).to_numpy()); sc = codes_of(d["store_id"])
        psi, _ = aipw_ch5(X, T, Y); r0b = ext_row("S0b", "drop the 1,300 zero-price rows", len(d), psi, sc)
        # S1 drop stock
        F6 = CH5_FEATURES[1:]
        X = ch5_X(d, F6); psi, _ = aipw_ch5(X, T, Y); r1 = ext_row("S1", "drop same-day stock", len(d), psi, sc)
        # S2 include zero-sales rows  (= Chapter 4's evaluation sample, R > 0)
        b = R > 0; d = ev[b].copy()
        d["dt_"] = pd.to_datetime(d["dt"]); d = d.sort_values(["dt_", "_row"], kind="mergesort").reset_index(drop=True)
        X = ch5_X(d, F6); T = (d["discount"].astype(float).to_numpy() < 1).astype(int)
        Y = np.log1p(d["sale_amount"].astype(float).to_numpy()); sc = codes_of(d["store_id"])
        check("S2 rows = Chapter 4 evaluation events", len(d), 348_700)
        psi, _ = aipw_ch5(X, T, Y); r2 = ext_row("S2", "include rows with zero sales (Ch 4 sample)", len(d), psi, sc)
        # S3 Chapter 4 covariates
        X4 = ch4_covariates(d); check("S3 covariates (Chapter 4: 48)", X4.shape[1], 48)
        X = StandardScaler().fit_transform(X4)
        psi, pr = aipw_ch5(X, T, Y); r3 = ext_row("S3", "add Chapter 4's covariates (48)", len(d), psi, sc)
        # S4 overlap rule
        ov = (pr >= 0.1) & (pr <= 0.9)
        r4 = ext_row("S4", "Chapter 4's overlap rule (0.1-0.9)", int(ov.sum()), psi[ov], sc[ov])
        # S5 Chapter 4 batch estimator
        S5 = {}
        Yu = d["sale_amount"].astype(float).to_numpy()
        for kind in ("linear", "boosted"):
            t1 = time.time()
            psi_l, pi = aipw_ch4(X4, T, Y, kind); ov = (pi >= 0.1) & (pi <= 0.9)
            S5[kind] = ext_row(f"S5{kind[0]}", f"Chapter 4's batch AIPW, {kind} (cross-fitted, per-arm, overlap)",
                               int(ov.sum()), psi_l[ov], sc[ov], {"minutes": round((time.time() - t1) / 60, 1)})
            psi_u, pi_u = aipw_ch4(X4, T, Yu, kind); ov_u = (pi_u >= 0.1) & (pi_u <= 0.9)
            mu, _, _ = mean_with_se(psi_u[ov_u], sc[ov_u])
            S5[kind]["units_check"] = mu
            check(f"S5 {kind} on sales units reproduces Chapter 4's batch estimate", round(mu, 4),
                  0.2626 if kind == "linear" else 0.2762, tol=0.0002)
        # decisions
        section("2b. EXTENSIVE LADDER: PRE-REGISTERED DECISIONS")
        gap_b = r2["tau"] - r0b["tau"]
        H5b = abs(gap_b) > DELTA
        say(f"  H5b (S0b -> S2 moves the estimate by more than {DELTA}): {'SUPPORTED' if H5b else 'NOT SUPPORTED'}; "
            f"change {gap_b:+.4f} log points ({'downward' if gap_b < 0 else 'upward'}; predicted downward)")
        say(f"     contributions: zero-price rows (S0 -> S0b) {r0b['tau'] - r0['tau']:+.4f}; stock (S0b -> S1) "
            f"{r1['tau'] - r0b['tau']:+.4f}; zero-sales rows (S1 -> S2) {r2['tau'] - r1['tau']:+.4f}; covariates (S2 -> S3) "
            f"{r3['tau'] - r2['tau']:+.4f}; overlap (S3 -> S4) {r4['tau'] - r3['tau']:+.4f}; estimator (S4 -> S5 linear / boosted) "
            f"{S5['linear']['tau'] - r4['tau']:+.4f} / {S5['boosted']['tau'] - r4['tau']:+.4f}")
        say(f"  H5c (report only): S5 linear {S5['linear']['tau']:+.4f}, boosted {S5['boosted']['tau']:+.4f} vs Chapter 4's "
            f"CausalStream on the same split +0.1366 (log scale)")
        RES["H5"] = {"H5a_gate": bool(GATE_EXT), "H5b": bool(H5b), "H5b_change": gap_b, "H5b_direction": "down" if gap_b < 0 else "up"}
    pd.DataFrame(EXT).to_csv("ch6_06_ladder_ext.csv", index=False, encoding="utf-8-sig")
    RES["ext"] = EXT

# =============================================================================
# 3. INTENSIVE-MARGIN LADDER
# =============================================================================
INT = []; CURVES = {}
def spline_step(step, change, Y, X, W, store_codes, fe_codes=None, grid=CH5_GRID):
    """Chapter 5's spline_curve (Robinson partialling + B-spline, 6 uniform knots, degree 3) and the linear
    specification, optionally after removing fixed effects. Contrast at the fixed points W_LO -> W_HI."""
    spl = SplineTransformer(n_knots=6, degree=3, include_bias=False)
    B = spl.fit_transform(W.reshape(-1, 1)); Bmean = B.mean(axis=0, keepdims=True)
    knots = np.linspace(W.min(), W.max(), 6)
    if fe_codes:
        Yf = fe_resid(Y, fe_codes)[:, 0]; Xf = fe_resid(X, fe_codes); Bf = fe_resid(B, fe_codes); Wf = fe_resid(W, fe_codes)[:, 0]
    else:
        Yf, Xf, Bf, Wf = Y, X, B, W
    Yr, Wr = partial_on(Xf, Yf, Wf)
    Br = np.column_stack(partial_on(Xf, *[Bf[:, j] for j in range(Bf.shape[1])]))
    coef, *_ = np.linalg.lstsq(Br, Yr, rcond=None)
    a = (spl.transform(np.array([[W_HI]])) - spl.transform(np.array([[W_LO]])))[0]
    c = float(a @ coef)
    e = Yr - Br @ coef
    g = np.linalg.solve(Br.T @ Br, a)
    infl = (Br @ g) * e
    se_cl = cluster_se(infl, store_codes); se_iid = float(np.sqrt(len(e) / (len(e) - 1) * np.sum(infl ** 2)))
    curve = (spl.transform(grid.reshape(-1, 1)) - Bmean) @ coef
    beta = float((Wr @ Yr) / (Wr @ Wr)); eb = Yr - beta * Wr
    infl_b = Wr * eb / (Wr @ Wr); se_b = cluster_se(infl_b, store_codes)
    dW = W_HI - W_LO
    r = {"step": step, "change": change, "rows": int(len(Y)), "w_min": float(W.min()), "w_max": float(W.max()),
         "w_p5": float(np.percentile(W, 5)), "w_p95": float(np.percentile(W, 95)), "knots": knots.round(4).tolist(),
         "spline_contrast_log": c, "spline_se_store": se_cl, "spline_se_iid": se_iid, "spline_pct": float(pct(c)),
         "spline_pct_ci_store": [float(pct(c - 1.96 * se_cl)), float(pct(c + 1.96 * se_cl))],
         "linear_slope": beta, "linear_slope_se_store": se_b, "linear_pct": float(pct(beta * dW)),
         "linear_pct_ci_store": [float(pct((beta - 1.96 * se_b) * dW)), float(pct((beta + 1.96 * se_b) * dW))]}
    say(f"  {step:4s} {change:44s} n {len(Y):>9,}  depth range [{W.min():.4f}, {W.max():.4f}]  knots {r['knots']}")
    say(f"       spline 0.008 -> 0.375: {r['spline_pct']:+.2f}%  store-cl. [{r['spline_pct_ci_store'][0]:+.2f}, "
        f"{r['spline_pct_ci_store'][1]:+.2f}]   |   linear slope {beta:+.4f} (SE {se_b:.4f}) -> {r['linear_pct']:+.2f}% "
        f"[{r['linear_pct_ci_store'][0]:+.2f}, {r['linear_pct_ci_store'][1]:+.2f}]")
    INT.append(r); CURVES[step] = pct(curve)
    return r

GATE_INT = None
if PART in ("all", "int"):
    section("3. INTENSIVE-MARGIN LADDER (depth among discounted rows; contrast 0.008 -> 0.375)")
    # I0: Chapter 5 discounted subsample of the sales > 0 sample; X standardised on the whole sales > 0 sample
    d_all = ev[base0]; X_all = ch5_X(d_all, CH5_FEATURES); Y_all = np.log1p(d_all["sale_amount"].astype(float).to_numpy())
    W_all = W0[base0]; m = T0all[base0] == 1
    di = d_all[m]; sc = codes_of(di["store_id"])
    r = spline_step("I0", "reproduce Chapter 5", Y_all[m], X_all[m], W_all[m], sc)
    check("I0 discounted rows", r["rows"], 167_284)
    check("I0 depth range max (Ch 5: 1.0000)", round(r["w_max"], 4), 1.0)
    check("I0 linear slope (Ch 5 placebo section: +1.2103)", round(r["linear_slope"], 4), 1.2103, tol=0.00005)
    GATE_INT = check("I0 gate: spline contrast reproduces Chapter 5 -26.7% within 0.5 pp", round(r["spline_pct"], 2), -26.7, tol=0.5)
    if os.environ.get("CH6_TEST_NOGATE"): GATE_INT = True          # Claude's synthetic test only
    say("       curve at Chapter 5's grid (this run vs results file):  " +
        "  ".join(f"{w:.4f}: {v:+.1f}/{e:+.1f}" for w, v, e in zip(CH5_GRID, CURVES["I0"], CH5_CURVE)))
    check("I0 curve: largest difference from the Chapter 5 results file (pp)", round(float(np.max(np.abs(CURVES['I0'] - CH5_CURVE))), 2), 0.0, tol=0.15)
    if not GATE_INT:
        say("  I0 GATE FAILED: the intensive ladder stops here. Send me the log.")
    else:
        # I0b drop zero-price rows
        keep = R[base0][m] > 0
        r0b = spline_step("I0b", "drop the zero-price rows (depth 1.0)", Y_all[m][keep], X_all[m][keep], W_all[m][keep], sc[keep])
        di2 = di.iloc[np.where(keep)[0]]
        pc = codes_of(di2["product_id"]); sc2 = codes_of(di2["store_id"]); dc = codes_of(pd.to_datetime(di2["dt"]))
        Yk, Xk, Wk = Y_all[m][keep], X_all[m][keep], W_all[m][keep]
        r1 = spline_step("I1", "+ product fixed effects", Yk, Xk, Wk, sc2, [pc])
        r2 = spline_step("I2", "+ store and date fixed effects", Yk, Xk, Wk, sc2, [pc, sc2, dc])
        # I3 on the 90-day sample
        if os.path.exists("ch6_sample.parquet"):
            s6 = pd.read_parquet("ch6_sample.parquet", columns=["product_id", "store_id", "day", "sale_amount", "D"] + CH5_FEATURES)
            s6 = s6[(s6["D"] > 0) & (s6["sale_amount"] > 0)].reset_index(drop=True)
            X6 = ch5_X(s6, CH5_FEATURES); Y6 = np.log1p(s6["sale_amount"].to_numpy(float)); W6 = s6["D"].to_numpy(float)
            r3 = spline_step("I3", "as I2 on the 90-day sample S6", Y6, X6, W6, codes_of(s6["store_id"]),
                             [codes_of(s6["product_id"]), codes_of(s6["store_id"]), codes_of(s6["day"])])
            del s6, X6, Y6, W6; gc.collect()
        else:
            say("  ch6_sample.parquet not found: I3 skipped")
        section("3b. INTENSIVE LADDER: PRE-REGISTERED DECISION")
        H5d = r1["spline_pct_ci_store"][0] > 0
        say(f"  H5d (with product FE, the 0.008 -> 0.375 contrast is positive, CI excluding 0): "
            f"{'SUPPORTED' if H5d else 'NOT SUPPORTED'}  ({r1['spline_pct']:+.2f}% [{r1['spline_pct_ci_store'][0]:+.2f}, "
            f"{r1['spline_pct_ci_store'][1]:+.2f}])")
        RES.setdefault("H5", {}).update({"I0_gate": bool(GATE_INT), "H5d": bool(H5d)})
    pd.DataFrame(INT).to_csv("ch6_06_ladder_int.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"depth": CH5_GRID, "ch5_results_file": CH5_CURVE, **{k: v for k, v in CURVES.items()}}).to_csv(
        "ch6_06_spline_curves.csv", index=False, encoding="utf-8-sig")
    RES["int"] = INT

section("SAVE")
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return clean(o.tolist())
    return o
RES.update({"checks": CHECKS, "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
json.dump(clean(RES), open(f"ch6_06_results{SUFFIX}.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min.")
say(f"Saved ch6_06_ladder_ext.csv / _int.csv, ch6_06_spline_curves.csv, ch6_06_results{SUFFIX}.json, ch6_06_log{SUFFIX}.txt. "
    "Send the log back.")
LOG.close()