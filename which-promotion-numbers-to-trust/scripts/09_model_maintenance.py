# -*- coding: utf-8 -*-
"""
Created on Sun Oct 25 18:10:04 2026

@author: info
"""

# ch6_09_ablationB_real_v2.py   (version 2, 25 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 09: Ablation B on the real date-ordered stream (execution x adaptation).
# Pre-registration: claude/ch6-ablationB-prereg.md (v1.3; section 12 adds P4, the validity-gated policy).
# Version 2 = version 1 + P4. Every version 1 number is reproduced (checked against ch6_09_results.json if present).
#   P4: refit a component only if a refit on a random half of the newest window lowers the held-out loss on the
#   other half by more than 1%. HB11 (real data, NOT BLIND: script 09's results have been seen): P4's mean next-window
#   outcome MSE and propensity log-loss are each at most 1% above P2's.
#
#   13 windows of 7 days from 28 March (W13 = 20-25 June, 6 days). Any discount T, log(1 + sales),
#   Chapter 4's 45 covariates (past-only history from 28 March), standardised once with W1's means and SDs.
#   Chapter 5's learners and detector (Algorithm 5.1) and adaptation rule (Algorithm 5.2), copied from
#   causalpipe_synthetic_extended.py; part 0 checks the copy reproduces Chapter 5's Table 5.4.
#   Policies (models for W_{w+1} decided at the end of W_w):
#     P0 source-only (W1) | P1 expanding (W1..W_w) | P2 rolling (W_w) | P3 component-aware (Ch. 5)
#     P3s = P3 driven by the most frequent diagnosis over 200 subsamples of Chapter 5's window sizes
#   Tests: HB1 (detector on the 12 consecutive full-size comparisons), HB2 (updating beats source-only),
#          HB3 (keeping a component the detector calls valid costs <= 1%), HB4 (P3 within 0.01 of the
#          in-window cross-fitted estimate on average).
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN (Anaconda Prompt):
#     cd "C:\Users\info\Desktop\PILLAR 3\chapter6"
#     python ch6_09_ablationB_real_v1.py
# INPUT (this folder): ch6_sample.parquet (script 01)
# OUTPUTS (this folder; version 1's files are kept): ch6_09_windows_v2.csv, ch6_09_policies_v2.csv, ch6_09_detector_v2.csv,
#     ch6_09_subsample_v2.csv, ch6_09_p4_v2.csv, ch6_09_results_v2.json, ch6_09_log_v2.txt  <-- send me this file
# CHECK VALUES: part 0 reproduces Chapter 5 Table 5.4 (label 45/50, covariate 50/50, mechanism 45/50, mixed 50/50,
#   gradual 49 mixed; stationary: covariate signal 9, label 0, mechanism 4 of 100); S6 4,394,583 rows; 13 windows;
#   closed-form ridge = scikit-learn Ridge.
# Expected run time: about 10-15 minutes (version 1 took 9.3 min on your laptop; P4 adds about 1-2 min); memory about 3.5 GB.
# ---------------------------------------------------------------

import os, sys, json, time, platform, gc, math, collections, warnings
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, ttest_ind
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import log_loss
import sklearn
warnings.filterwarnings("ignore", category=UserWarning)

VERSION = "ch6_09_ablationB_real_v2.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]
os.chdir(FOLDER)
SEED = 42; ALPHA = 0.05; CLIP = (0.05, 0.95); OVL = (0.10, 0.90)
N_SUB = int(os.environ.get("CH6_TEST_NSUB", 200)); SUB_REF, SUB_TEST = 2000, 3000; KF = 5
DELTA_MSE = 0.01; DELTA_TAU = 0.01

V1RES = json.load(open("ch6_09_results.json", encoding="utf-8")) if os.path.exists("ch6_09_results.json") else None
GATE = 0.01
LOG = open("ch6_09_log_v2.txt", "w", encoding="utf-8")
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
RES = {"script": VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__,
                   "numpy": np.__version__, "sklearn": sklearn.__version__, "cpus": os.cpu_count()}}
say(f"{VERSION}   started {RES['started']}")
T0 = time.time()

# =============================================================================
# 0. DETECTOR COPY = CHAPTER 5 (code copied from causalpipe_synthetic_extended.py)
# =============================================================================
section("0. DETECTOR COPY = CHAPTER 5: reproduce Table 5.4 on the Chapter 5 benchmark")
def ch5_stream(n, shift, sp, seed, gw=500, P=5, ate=5.0):
    rng = np.random.default_rng(seed)
    alpha = rng.normal(0, 0.5, P); beta = np.ones(P) * 0.5
    X_, A_, Y_ = [], [], []
    for i in range(n):
        w = np.clip((i - (sp - gw / 2)) / gw, 0, 1) if shift == "gradual" else (1.0 if i >= sp else 0.0)
        mu = w * 4.0 if shift in ("covariate", "mixed", "gradual") else 0.0
        x = rng.normal(mu, 1.0, P)
        a = int(rng.random() < 1 / (1 + np.exp(-float(np.clip(x @ alpha, -6, 6)))))
        b = -beta if (shift == "mechanism" and i >= sp) else (beta * (1 - w) - beta * w if shift == "gradual" else beta)
        ym = ate * a + float(x @ b)
        if shift in ("label", "mixed") and i >= sp: ym += 10.0
        elif shift == "gradual": ym += w * 6.0
        X_.append(x); A_.append(a); Y_.append(ym + rng.normal(0, 1.0))
    return np.array(X_), np.array(A_), np.array(Y_)
def ch5_fit_g(X_, A_): return LogisticRegression(max_iter=1000, C=1.0, random_state=42).fit(X_, A_)
def ch5_fit_f(X_, A_, Y_): return Ridge(alpha=1.0).fit(np.column_stack([X_, A_]), Y_)
def diagnose(cov, lbl, mec):
    if cov and lbl: return "mixed"
    if cov: return "covariate"
    if lbl: return "label"
    if mec: return "mechanism"
    return "label"                                         # Chapter 5's fallback
def ch5_detect(Xs, As, Ys, Xt, At, Yt, alpha=ALPHA):     # Algorithm 5.1, as in Chapter 5's code
    g = ch5_fit_g(Xs, As)
    cov = ks_2samp(g.predict_proba(Xs)[:, 1], g.predict_proba(Xt)[:, 1])[1] < alpha
    f = ch5_fit_f(Xs, As, Ys)
    rs = Ys - f.predict(np.column_stack([Xs, As])); rt = Yt - f.predict(np.column_stack([Xt, At]))
    lbl = (ttest_ind(rs, rt, equal_var=False)[1] < alpha) and (abs(rt.mean() - rs.mean()) > 2 * rs.std())
    mec = (not cov and not lbl) and ks_2samp(rs, rt)[1] < alpha
    return diagnose(cov, lbl, mec), (cov, lbl, mec)
t0 = time.time()
EXP = {"label": {"label": 45, "mixed": 5}, "covariate": {"covariate": 50}, "mechanism": {"mechanism": 45, "covariate": 5},
       "mixed": {"mixed": 50}, "gradual": {"mixed": 49, "label": 1}}
for shift, exp in EXP.items():
    c = collections.Counter()
    for s in range(50):
        Xs_, As_, Ys_ = ch5_stream(5000, shift, 2000, s)
        c[ch5_detect(Xs_[:2000], As_[:2000], Ys_[:2000], Xs_[2000:], As_[2000:], Ys_[2000:])[0]] += 1
    check(f"Table 5.4, {shift} shift (50 seeds): diagnoses", dict(sorted(c.items())), dict(sorted(exp.items())))
sig = np.zeros(3, int)
for s in range(100):
    Xs_, As_, Ys_ = ch5_stream(5000, "none", 2000, s)
    sig += np.array(ch5_detect(Xs_[:2000], As_[:2000], Ys_[:2000], Xs_[2000:], As_[2000:], Ys_[2000:])[1], int)
check("stationary streams (100): covariate / label / mechanism signal fired", [int(v) for v in sig], [9, 0, 4])
say(f"  part 0: {time.time() - t0:.0f} s")

# =============================================================================
# 1. DATA, COVARIATES, WINDOWS
# =============================================================================
section("1. LOAD S6, BUILD CHAPTER 4's 45 COVARIATES, 7-DAY WINDOWS")
df = pd.read_parquet("ch6_sample.parquet", columns=["order", "dt", "product_id", "store_id", "first_category_id",
                     "sale_amount", "T", "holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity",
                     "avg_wind_level"])
N = len(df); check("S6 rows", N, 4_394_583)
Yu = df["sale_amount"].to_numpy(float); Y = np.log1p(np.maximum(Yu, 0.0)); T = df["T"].to_numpy().astype(int)
def build_X():                                              # as scripts 05 and 07
    c1 = pd.factorize(df["first_category_id"], sort=True)[0]; L1 = int(c1.max()) + 1
    dow = pd.to_datetime(df["dt"]).dt.dayofweek.to_numpy()
    X_ = np.empty((N, 6 + (L1 - 1) + 6 + 5), dtype=np.float64)
    for j, c in enumerate(["holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]):
        X_[:, j] = df[c].to_numpy(dtype=np.float64)
    col = 6
    for lev in range(1, L1): X_[:, col] = (c1 == lev); col += 1
    for d_ in range(1, 7): X_[:, col] = (dow == d_); col += 1
    def past_mean(key, v):
        g = pd.Series(v).groupby(key.to_numpy()); return ((g.cumsum() - v) / g.cumcount().replace(0, np.nan)).to_numpy()
    pp = past_mean(df["product_id"], Yu); ps = past_mean(df["store_id"], Yu); pdisc = past_mean(df["product_id"], T.astype(float))
    X_[:, col] = np.nan_to_num(pp); X_[:, col + 1] = np.nan_to_num(ps); X_[:, col + 2] = np.nan_to_num(pdisc)
    X_[:, col + 3] = ~np.isnan(pp); X_[:, col + 4] = ~np.isnan(ps)
    return X_
X = build_X(); K = X.shape[1]; check("covariates (Chapter 4)", K, 45)
dt = pd.to_datetime(df["dt"]); d0 = dt.min()
win = ((dt - d0).dt.days // 7 + 1).to_numpy()
check("first day", str(d0.date()), "2024-03-28"); check("last day", str(dt.max().date()), "2024-06-25")
NW = int(win.max()); check("windows", NW, 13)
check("windows are contiguous in stream order", int((np.diff(win) < 0).sum()), 0)
START = {w: int(np.searchsorted(win, w, "left")) for w in range(1, NW + 1)}
END = {w: int(np.searchsorted(win, w, "right")) for w in range(1, NW + 1)}
def rows(w): return slice(START[w], END[w])
act = df["activity_flag"].to_numpy(float); hol = df["holiday_flag"].to_numpy(float)
store = df["store_id"].to_numpy(); prod = df["product_id"].to_numpy()
scode = np.unique(store, return_inverse=True)[1]; pcode = np.unique(prod, return_inverse=True)[1]
spcode = np.unique(scode.astype(np.int64) * 100_000 + pcode, return_inverse=True)[1]
WIN = []
for w in range(1, NW + 1):
    r = rows(w); days = int((dt.iloc[END[w] - 1] - dt.iloc[START[w]]).days) + 1
    WIN.append({"window": w, "first": str(dt.iloc[START[w]].date()), "last": str(dt.iloc[END[w] - 1].date()), "days": days,
                "events": END[w] - START[w], "share_T": float(T[r].mean()), "share_activity": float(act[r].mean()),
                "share_holiday": float(hol[r].mean())})
    say(f"  W{w:<2d} {WIN[-1]['first']} to {WIN[-1]['last']} ({days} days): {WIN[-1]['events']:>7,} events; discounted "
        f"{100 * WIN[-1]['share_T']:.1f}%, activity {100 * WIN[-1]['share_activity']:.1f}%, holiday {100 * WIN[-1]['share_holiday']:.1f}%")
check("last window has 6 days", WIN[-1]["days"], 6)
del df, dt, Yu; gc.collect()
mu_ = X[rows(1)].mean(0); sd_ = X[rows(1)].std(0); sd_[sd_ < 1e-12] = 1.0
X -= mu_; X /= sd_                                          # standardised once with W1's means and SDs
say(f"  covariates standardised with W1's means and SDs ({int((X[rows(1)].std(0) < 1e-12).sum())} constant in W1)")

# =============================================================================
# 2. LEARNERS (Chapter 5's settings)
# =============================================================================
class RidgeF:
    """Chapter 5's outcome model: Ridge(alpha=1.0) on [X, A], fitted in closed form from sums over row chunks
    (same solution as scikit-learn's Ridge with an intercept; avoids copying the 4-million-row matrix)."""
    def __init__(s, r):
        idx = np.arange(r.start, r.stop) if isinstance(r, slice) else np.asarray(r)
        Kp = K + 1; S = np.zeros(Kp); M = np.zeros((Kp, Kp)); Sy = 0.0; Mzy = np.zeros(Kp); n = 0
        for c0 in range(0, len(idx), 500_000):
            ii = idx[c0:c0 + 500_000]
            if isinstance(r, slice): Z = np.empty((len(ii), Kp)); Z[:, :K] = X[ii[0]:ii[-1] + 1]
            else: Z = np.empty((len(ii), Kp)); Z[:, :K] = X[ii]
            Z[:, K] = T[ii]; y = Y[ii]
            S += Z.sum(0); M += Z.T @ Z; Sy += y.sum(); Mzy += Z.T @ y; n += len(ii)
        zb = S / n; yb = Sy / n
        s.coef = np.linalg.solve(M - n * np.outer(zb, zb) + 1.0 * np.eye(Kp), Mzy - n * zb * yb)
        s.icpt = yb - zb @ s.coef
    def mu(s, r, a=None):
        a_ = T[r] if a is None else a
        return X[r] @ s.coef[:K] + s.coef[K] * a_ + s.icpt
def fit_g(r):
    return LogisticRegression(max_iter=1000, C=1.0, random_state=42).fit(X[r], T[r])
def prob(g, r): return g.predict_proba(X[r])[:, 1]
FITS = collections.Counter(); FIT_SEC = collections.Counter()
def timed(kind, fn, *a):
    t1 = time.perf_counter(); out = fn(*a); FIT_SEC[kind] += time.perf_counter() - t1; FITS[kind] += 1; return out

section("2. CHECK: closed-form ridge = scikit-learn Ridge(alpha=1.0) on [X, A] (first 200,000 rows of W1)")
rr = slice(START[1], START[1] + 200_000)
sk = Ridge(alpha=1.0).fit(np.column_stack([X[rr], T[rr]]), Y[rr]); mine = RidgeF(rr)
check("ridge coefficients and intercept, largest |difference|", float(np.abs(np.append(sk.coef_, sk.intercept_) - np.append(mine.coef, mine.icpt)).max()), 0.0, tol=1e-6)

# =============================================================================
# 3. DETECTOR ON REAL WINDOWS
# =============================================================================
def detect(g, rg, f, rf, rt):
    """Algorithm 5.1 with fitted models g (fitted on rows rg) and f (fitted on rows rf), test rows rt."""
    ps, pt = prob(g, rg), prob(g, rt)
    k1 = ks_2samp(ps, pt)
    rs = Y[rg if rf is None else rf] - f.mu(rg if rf is None else rf); rt_ = Y[rt] - f.mu(rt)
    tt = ttest_ind(rs, rt_, equal_var=False); dm = float(rt_.mean() - rs.mean()); thr = float(2 * rs.std())
    k3 = ks_2samp(rs, rt_)
    cov = k1.pvalue < ALPHA; lbl = (tt.pvalue < ALPHA) and (abs(dm) > thr); mec = (not cov and not lbl) and k3.pvalue < ALPHA
    return {"diagnosis": diagnose(cov, lbl, mec), "cov": bool(cov), "lbl": bool(lbl), "mec": bool(mec),
            "ks1_stat": float(k1.statistic), "ks1_p": float(k1.pvalue), "t_p": float(tt.pvalue), "resid_mean_change": dm,
            "label_threshold": thr, "ks3_stat": float(k3.statistic), "ks3_p": float(k3.pvalue)}
def detect_fit(rg, rf, rt):
    return detect(fit_g(rg), rg, RidgeF(rf), rf, rt)
ORDER = ["mixed", "covariate", "label", "mechanism"]
def detect_sub(wg, wf, wt, rng):
    """N_SUB subsample runs at Chapter 5's sizes: 2,000 reference events (g's and f's reference windows), 3,000 test events."""
    out = []
    for _ in range(N_SUB):
        sg = np.sort(rng.choice(np.arange(START[wg], END[wg]), SUB_REF, replace=False))
        sf = sg if wf == wg else np.sort(rng.choice(np.arange(START[wf], END[wf]), SUB_REF, replace=False))
        st = np.sort(rng.choice(np.arange(START[wt], END[wt]), SUB_TEST, replace=False))
        out.append(detect_fit(sg, sf, st))
    c = collections.Counter(o["diagnosis"] for o in out); top = max(c.values())
    mode = next(d for d in ORDER if c.get(d, 0) == top)
    return {"rate_cov": float(np.mean([o["cov"] for o in out])), "rate_lbl": float(np.mean([o["lbl"] for o in out])),
            "rate_mec": float(np.mean([o["mec"] for o in out])), **{f"share_{d}": c.get(d, 0) / N_SUB for d in ORDER}, "mode": mode}
DET = []; SUB = []
G_W, F_W = {}, {}                                           # models fitted on each single window (used by P2 and the detector)
section("3a. DETECTOR ON THE 12 CONSECUTIVE FULL-SIZE COMPARISONS (W_w as reference, W_{w+1} as test)")
for w in range(1, NW + 1):
    G_W[w] = timed("g, one window", fit_g, rows(w)); F_W[w] = timed("f, one window", RidgeF, rows(w))
for w in range(1, NW):
    d = detect(G_W[w], rows(w), F_W[w], rows(w), rows(w + 1)); DET.append({"kind": "consecutive", "reference": w, "test": w + 1, **d})
    say(f"  W{w:<2d} -> W{w + 1:<2d}: {d['diagnosis']:9s} | KS(propensity) {d['ks1_stat']:.4f} p={d['ks1_p']:.1e} | residual mean change "
        f"{d['resid_mean_change']:+.4f} (threshold {d['label_threshold']:.3f}, t-test p={d['t_p']:.1e}) | KS(residuals) {d['ks3_stat']:.4f} p={d['ks3_p']:.1e}")
section("3b. NULL REFERENCE: each window split at random into two halves (no shift by construction), full size")
rng = np.random.default_rng(SEED)
for w in range(1, NW + 1):
    idx = rng.permutation(np.arange(START[w], END[w])); h = len(idx) // 2
    a_, b_ = np.sort(idx[:h]), np.sort(idx[h:])
    d = detect_fit(a_, a_, b_); DET.append({"kind": "null", "reference": w, "test": w, **d})
    say(f"  W{w:<2d} half vs half: {d['diagnosis']:9s} | KS(propensity) {d['ks1_stat']:.4f} p={d['ks1_p']:.2f} | residual mean change "
        f"{d['resid_mean_change']:+.4f}, t-test p={d['t_p']:.2f} | KS(residuals) p={d['ks3_p']:.2f}")
section(f"3c. SENSITIVITY: {N_SUB} subsamples of Chapter 5's sizes (2,000 reference, 3,000 test) per consecutive comparison")
rngs = np.random.default_rng(SEED + 1); t1 = time.time()
for w in range(1, NW):
    s_ = detect_sub(w, w, w + 1, rngs); SUB.append({"kind": "consecutive", "reference": w, "test": w + 1, **s_})
    say(f"  W{w:<2d} -> W{w + 1:<2d}: firing rate covariate {100 * s_['rate_cov']:5.1f}%, label {100 * s_['rate_lbl']:5.1f}%, mechanism "
        f"{100 * s_['rate_mec']:5.1f}% | diagnoses mixed {100 * s_['share_mixed']:.0f}% covariate {100 * s_['share_covariate']:.0f}% "
        f"label {100 * s_['share_label']:.0f}% mechanism {100 * s_['share_mechanism']:.0f}% -> mode {s_['mode']}")
say(f"  ({time.time() - t1:.0f} s)")

# =============================================================================
# 4. POLICIES
# =============================================================================
section("4. POLICIES: models for W_{w+1} decided at the end of W_w")
MODELS = {p: {} for p in ("P0", "P1", "P2", "P3", "P3s", "P4")}   # MODELS[p][v] = (g, f) used in window v
REF = {}
for p in MODELS: MODELS[p][2] = (G_W[1], F_W[1])
st3 = {"g": (G_W[1], 1), "f": (F_W[1], 1)}; st3s = {"g": (G_W[1], 1), "f": (F_W[1], 1)}
P3LOG = []; P4LOG = []; st4 = {"g": (G_W[1], 1), "f": (F_W[1], 1)}
for w in range(2, NW):                                      # end of W_w -> models for W_{w+1}
    v = w + 1
    MODELS["P0"][v] = (G_W[1], F_W[1])
    MODELS["P2"][v] = (G_W[w], F_W[w])
    MODELS["P1"][v] = (timed("g, expanding", fit_g, slice(0, END[w])), timed("f, expanding", RidgeF, slice(0, END[w])))
    for name, st, use_sub in (("P3", st3, False), ("P3s", st3s, True)):
        (g, wg), (f, wf) = st["g"], st["f"]
        if use_sub:
            s_ = detect_sub(wg, wf, w, rngs); diag = s_["mode"]; SUB.append({"kind": name, "reference": f"g W{wg} / f W{wf}", "test": w, **s_})
            d = {"diagnosis": diag}
        else:
            d = detect(g, rows(wg), f, rows(wf), rows(w)); diag = d["diagnosis"]
            DET.append({"kind": name, "reference": f"g W{wg} / f W{wf}", "test": w, **d})
        new_g = diag in ("covariate", "mixed"); new_f = diag in ("label", "mechanism", "mixed")
        if new_g: st["g"] = (G_W[w], w); FITS[f"g, {name}"] += 1
        if new_f: st["f"] = (F_W[w], w); FITS[f"f, {name}"] += 1
        MODELS[name][v] = (st["g"][0], st["f"][0])
        P3LOG.append({"policy": name, "end_of": w, "g_reference": wg, "f_reference": wf, "diagnosis": diag,
                      "refit_g": new_g, "refit_f": new_f, "g_window_used_in_next": st["g"][1], "f_window_used_in_next": st["f"][1]})
        say(f"  end of W{w:<2d} {name:3s}: reference g W{wg}, f W{wf} vs W{w}: {diag:9s} -> refit g: {'yes' if new_g else 'no '}, "
            f"refit f: {'yes' if new_f else 'no '}  (W{v} uses g from W{st['g'][1]}, f from W{st['f'][1]})")
    # P4: validity gate on held-out loss (random halves of W_w, seed 42 + w)
    idx = np.random.default_rng(SEED + w).permutation(np.arange(START[w], END[w])); h = len(idx) // 2
    A_, B_ = np.sort(idx[:h]), np.sort(idx[h:])
    (g4, wg4), (f4, wf4) = st4["g"], st4["f"]
    gn = timed("g, P4 half-window", fit_g, A_); fn = timed("f, P4 half-window", RidgeF, A_)
    lg_old = log_loss(T[B_], prob(g4, B_), labels=[0, 1]); lg_new = log_loss(T[B_], prob(gn, B_), labels=[0, 1])
    lf_old = float(np.mean((Y[B_] - f4.mu(B_)) ** 2)); lf_new = float(np.mean((Y[B_] - fn.mu(B_)) ** 2))
    rg = (lg_old - lg_new) / lg_old > GATE; rf = (lf_old - lf_new) / lf_old > GATE
    if rg: st4["g"] = (G_W[w], w); FITS["g, P4"] += 1
    if rf: st4["f"] = (F_W[w], w); FITS["f, P4"] += 1
    MODELS["P4"][v] = (st4["g"][0], st4["f"][0])
    P4LOG.append({"end_of": w, "g_reference": wg4, "f_reference": wf4, "logloss_old": lg_old, "logloss_new": lg_new, "refit_g": bool(rg),
                  "mse_old": lf_old, "mse_new": lf_new, "refit_f": bool(rf), "g_window_used_in_next": st4["g"][1], "f_window_used_in_next": st4["f"][1]})
    P3LOG.append({"policy": "P4", "end_of": w, "g_reference": wg4, "f_reference": wf4, "diagnosis": "validity gate",
                  "refit_g": bool(rg), "refit_f": bool(rf), "g_window_used_in_next": st4["g"][1], "f_window_used_in_next": st4["f"][1]})
    say(f"  end of W{w:<2d} P4 : held-out log-loss g (W{wg4}) {lg_old:.5f} vs refit {lg_new:.5f} ({100 * (lg_old - lg_new) / lg_old:+.2f}%) -> "
        f"{'refit' if rg else 'keep '}; held-out MSE f (W{wf4}) {lf_old:.6f} vs refit {lf_new:.6f} ({100 * (lf_old - lf_new) / lf_old:+.2f}%) -> "
        f"{'refit' if rf else 'keep'}")
F_AGE = {name: {2: 1} for name in ("P3", "P3s", "P4")}
for r_ in P3LOG: F_AGE[r_["policy"]][r_["end_of"] + 1] = r_["f_window_used_in_next"]
G_AGE = {name: {2: 1} for name in ("P3", "P3s", "P4")}
for r_ in P3LOG: G_AGE[r_["policy"]][r_["end_of"] + 1] = r_["g_window_used_in_next"]

# =============================================================================
# 5. EVALUATION ON EACH TARGET WINDOW
# =============================================================================
section("5. EVALUATION ON W2-W13: next-window losses (all events); effect on the common overlap set")
def cr1(code, w_):
    s_ = np.bincount(code, weights=w_); g_ = int(np.count_nonzero(np.bincount(code))); return g_ / (g_ - 1) * float(np.sum(s_ ** 2))
def ses(psi_, m, codes):
    x = psi_[m]; n = len(x); w_ = (x - x.mean()) / n
    vs, vp, vsp = (cr1(c_[m], w_) for c_ in codes)
    return float(np.sqrt(vs)), float(np.sqrt(max(vs + vp - vsp, vs, vp)))
def aipw_scores(pi, mu1, mu0, t, y):
    pc = np.clip(pi, *CLIP); return mu1 - mu0 + t * (y - mu1) / pc - (1 - t) * (y - mu0) / (1 - pc)
POL = []
for v in range(2, NW + 1):
    r = rows(v); n = END[v] - START[v]; tv, yv = T[r], Y[r]
    codes = (scode[r], pcode[r], spcode[r])
    pi_cf = np.zeros(n); mu1_cf = np.zeros(n); mu0_cf = np.zeros(n); mua_cf = np.zeros(n)
    base = START[v]
    for tr, te in KFold(KF, shuffle=True, random_state=SEED).split(np.arange(n)):
        g_ = timed("g, in-window cross-fit", fit_g, base + tr); f_ = timed("f, in-window cross-fit", RidgeF, base + tr)
        pi_cf[te] = prob(g_, base + te); mu1_cf[te] = f_.mu(base + te, 1); mu0_cf[te] = f_.mu(base + te, 0); mua_cf[te] = f_.mu(base + te)
    common = (pi_cf >= OVL[0]) & (pi_cf <= OVL[1])
    psi_in = aipw_scores(pi_cf, mu1_cf, mu0_cf, tv, yv); tau_in = float(psi_in[common].mean())
    se_in, se2_in = ses(psi_in, common, codes)
    WIN[v - 1].update({"common_share": float(common.mean()), "tau_in": tau_in, "se_in": se_in, "se2_in": se2_in,
                       "logloss_in": float(log_loss(tv, pi_cf, labels=[0, 1])), "mse_in": float(np.mean((yv - mua_cf) ** 2))})
    for p in MODELS:
        g, f = MODELS[p][v]
        pi = prob(g, r); m1 = f.mu(r, 1); m0 = f.mu(r, 0); ma = f.mu(r)
        psi = aipw_scores(pi, m1, m0, tv, yv); tau = float(psi[common].mean()); se, se2 = ses(psi, common, codes)
        POL.append({"window": v, "policy": p, "logloss_g": float(log_loss(tv, pi, labels=[0, 1])), "mse_f": float(np.mean((yv - ma) ** 2)),
                    "tau": tau, "se": se, "se_twoway": se2, "dev_from_in_window": tau - tau_in,
                    "g_from_window": G_AGE.get(p, {}).get(v, {"P0": 1, "P1": v - 1, "P2": v - 1}.get(p)),
                    "f_from_window": F_AGE.get(p, {}).get(v, {"P0": 1, "P1": v - 1, "P2": v - 1}.get(p))})
    q = {d["policy"]: d for d in POL if d["window"] == v}
    say(f"  W{v:<2d} common set {100 * common.mean():.1f}% | in-window tau {tau_in:+.4f} (SE {se_in:.4f}) | "
        + " | ".join(f"{p} {q[p]['tau']:+.4f}" for p in MODELS))
    say(f"       log-loss g: in-window {WIN[v - 1]['logloss_in']:.5f}, " + ", ".join(f"{p} {q[p]['logloss_g']:.5f}" for p in MODELS))
    say(f"       MSE f:      in-window {WIN[v - 1]['mse_in']:.6f}, " + ", ".join(f"{p} {q[p]['mse_f']:.6f}" for p in MODELS))
PD = pd.DataFrame(POL)

# =============================================================================
# 6. SUMMARY AND PRE-REGISTERED DECISIONS
# =============================================================================
section("6. SUMMARY OVER W2-W13 (W2 uses the W1 models in every policy: a tie by construction)")
SUMM = {}
for p in MODELS:
    q = PD[PD["policy"] == p]
    SUMM[p] = {"mean_logloss_g": float(q["logloss_g"].mean()), "mean_mse_f": float(q["mse_f"].mean()),
               "mean_abs_dev": float(q["dev_from_in_window"].abs().mean()), "sd_tau": float(q["tau"].std()),
               "windows_g_better_than_P0": int((q["logloss_g"].to_numpy() < PD[PD["policy"] == "P0"]["logloss_g"].to_numpy()).sum()),
               "windows_f_better_than_P0": int((q["mse_f"].to_numpy() < PD[PD["policy"] == "P0"]["mse_f"].to_numpy()).sum())}
    s_ = SUMM[p]
    say(f"  {p:3s}: mean log-loss g {s_['mean_logloss_g']:.5f} (below P0 in {s_['windows_g_better_than_P0']:2d}/12) | mean MSE f "
        f"{s_['mean_mse_f']:.6f} (below P0 in {s_['windows_f_better_than_P0']:2d}/12) | mean |tau - in-window| {s_['mean_abs_dev']:.4f} | "
        f"SD of weekly tau {s_['sd_tau']:.4f}")
say(f"  in-window: mean log-loss {np.mean([w_['logloss_in'] for w_ in WIN[1:]]):.5f}, mean MSE {np.mean([w_['mse_in'] for w_ in WIN[1:]]):.6f}, "
    f"SD of weekly tau {np.std([w_['tau_in'] for w_ in WIN[1:]], ddof=1):.4f}")
sg1 = FIT_SEC["g, one window"] / FITS["g, one window"]; sf1 = FIT_SEC["f, one window"] / FITS["f, one window"]
COST = {"P0": {"refits_g": 0, "refits_f": 0, "seconds": 0.0},
        "P1": {"refits_g": FITS["g, expanding"], "refits_f": FITS["f, expanding"], "seconds": FIT_SEC["g, expanding"] + FIT_SEC["f, expanding"]},
        "P2": {"refits_g": NW - 2, "refits_f": NW - 2, "seconds": (NW - 2) * (sg1 + sf1)}}
for name in ("P3", "P3s", "P4"):
    COST[name] = {"refits_g": FITS[f"g, {name}"], "refits_f": FITS[f"f, {name}"], "seconds": FITS[f"g, {name}"] * sg1 + FITS[f"f, {name}"] * sf1}
for p, c_ in COST.items():
    say(f"  cost {p:3s}: refits g {c_['refits_g']:2d}, f {c_['refits_f']:2d}; fitting time {c_['seconds']:.0f} s"
        + ("" if p in ("P0", "P1") else " (single-window fits, at the measured mean time per fit)"))
say(f"  detector: mean time per full-size call about the cost of one propensity fit on a window ({sg1:.1f} s) plus scoring")

section("7. PRE-REGISTERED DECISIONS")
cons = [d for d in DET if d["kind"] == "consecutive"]
n_cov = sum(d["cov"] for d in cons); n_lbl = sum(d["lbl"] for d in cons)
DEC = {"HB1_cov_fires_ge11_of_12_and_label_never": bool(n_cov >= 11 and n_lbl == 0)}
say(f"  HB1: covariate signal fired in {n_cov}/12, label signal in {n_lbl}/12 -> {'SUPPORTED' if DEC['HB1_cov_fires_ge11_of_12_and_label_never'] else 'NOT SUPPORTED'}")
HB2 = {}
for p in ("P1", "P2", "P3"):
    for comp, col, cnt in (("g", "mean_logloss_g", "windows_g_better_than_P0"), ("f", "mean_mse_f", "windows_f_better_than_P0")):
        ok = SUMM[p][col] < SUMM["P0"][col] and SUMM[p][cnt] >= 9
        HB2[f"{p}_{comp}"] = bool(ok)
        say(f"  HB2 {p} {comp}: mean {SUMM[p][col]:.6f} vs P0 {SUMM['P0'][col]:.6f}; better in {SUMM[p][cnt]}/12 -> {'yes' if ok else 'no'}")
DEC["HB2_all_updating_policies_beat_P0"] = all(HB2.values()); DEC["HB2_parts"] = HB2
say(f"  HB2 overall: {'SUPPORTED' if DEC['HB2_all_updating_policies_beat_P0'] else 'NOT SUPPORTED'}")
p3 = PD[PD["policy"] == "P3"].set_index("window"); p2 = PD[PD["policy"] == "P2"].set_index("window")
kept_f = [v for v in range(2, NW + 1) if F_AGE["P3"][v] < v - 1]; kept_g = [v for v in range(2, NW + 1) if G_AGE["P3"][v] < v - 1]
if kept_f:
    ex = float(p3.loc[kept_f, "mse_f"].mean() / p2.loc[kept_f, "mse_f"].mean() - 1)
    DEC["HB3_f_kept_costs_le_1pct"] = bool(ex <= DELTA_MSE)
    say(f"  HB3 f: P3 kept its outcome model in {len(kept_f)} windows {kept_f}; mean MSE {100 * ex:+.2f}% vs P2 -> "
        f"{'SUPPORTED' if ex <= DELTA_MSE else 'NOT SUPPORTED'}")
else:
    DEC["HB3_f_kept_costs_le_1pct"] = "not applicable"; say("  HB3 f: P3 never kept an older outcome model -> not applicable")
if kept_g:
    exg = float(p3.loc[kept_g, "logloss_g"].mean() / p2.loc[kept_g, "logloss_g"].mean() - 1)
    DEC["HB3_g_kept_costs_le_1pct"] = bool(exg <= DELTA_MSE)
    say(f"  HB3 g: P3 kept its propensity model in {len(kept_g)} windows {kept_g}; mean log-loss {100 * exg:+.2f}% vs P2 -> "
        f"{'SUPPORTED' if exg <= DELTA_MSE else 'NOT SUPPORTED'}")
else:
    DEC["HB3_g_kept_costs_le_1pct"] = "not applicable"; say("  HB3 g: P3 never kept an older propensity model -> not applicable")
DEC["HB4_P3_mean_abs_dev_le_0.01"] = bool(SUMM["P3"]["mean_abs_dev"] <= DELTA_TAU)
say(f"  HB4: P3 mean |tau - in-window tau| {SUMM['P3']['mean_abs_dev']:.4f} -> {'SUPPORTED' if DEC['HB4_P3_mean_abs_dev_le_0.01'] else 'NOT SUPPORTED'}")
exf = SUMM["P4"]["mean_mse_f"] / SUMM["P2"]["mean_mse_f"] - 1; exg = SUMM["P4"]["mean_logloss_g"] / SUMM["P2"]["mean_logloss_g"] - 1
DEC["HB11_P4_within_1pct_of_P2_NOT_BLIND"] = bool(exf <= GATE and exg <= GATE)
say(f"  HB11 (not blind): P4 vs P2 mean MSE f {100 * exf:+.2f}%, mean log-loss g {100 * exg:+.2f}% -> "
    f"{'SUPPORTED' if DEC['HB11_P4_within_1pct_of_P2_NOT_BLIND'] else 'NOT SUPPORTED'}; P4 refits g {FITS['g, P4']}, f {FITS['f, P4']} (P2: 11, 11); "
    f"half-window fitting time {FIT_SEC['g, P4 half-window'] + FIT_SEC['f, P4 half-window']:.0f} s")
if V1RES is not None:
    diffs = []
    for p_ in ("P0", "P1", "P2", "P3", "P3s"):
        for k_ in ("mean_logloss_g", "mean_mse_f", "mean_abs_dev", "sd_tau"):
            diffs.append(abs(V1RES["summary"][p_][k_] - SUMM[p_][k_]))
    check("version 1 numbers reproduced (largest |difference| over P0-P3s summaries)", float(max(diffs)), 0.0, tol=1e-9)
    check("version 1 decisions reproduced", all(V1RES["decisions"][k_] == DEC[k_] for k_ in V1RES["decisions"]), True)

pd.DataFrame(WIN).to_csv("ch6_09_windows_v2.csv", index=False); pd.DataFrame(P4LOG).to_csv("ch6_09_p4_v2.csv", index=False)
PD.to_csv("ch6_09_policies_v2.csv", index=False)
pd.DataFrame(DET).to_csv("ch6_09_detector_v2.csv", index=False)
pd.DataFrame(SUB).to_csv("ch6_09_subsample_v2.csv", index=False)
RES.update({"windows": WIN, "summary": SUMM, "cost": COST, "decisions": DEC, "p4_path": P4LOG, "p3_path": P3LOG, "refits": dict(FITS),
            "fit_seconds": {k: round(v_, 1) for k, v_ in FIT_SEC.items()}, "checks": CHECKS,
            "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v_) for k, v_ in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v_) for v_ in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(RES), open("ch6_09_results_v2.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min. "
    "Send ch6_09_log_v2.txt back.")
LOG.close()