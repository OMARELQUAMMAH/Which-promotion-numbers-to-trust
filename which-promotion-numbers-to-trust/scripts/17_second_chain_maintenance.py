# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 16:46:54 2026

@author: info
"""

# ch6_17_favorita_gate_v1.py   (version 1, 21 Nov 2026)
# ---------------------------------------------------------------
# Chapter 6 external replication on Favorita, script 17: the validity gate on a real weekly stream.
# Pre-registration: claude/ch6-favorita-prereg.md, section 7 (HF4-HF6). Run ONLY after script 14 said GO and Omar approved the plan.
#
#   Stream: F6 in stream order (date, store, item), 1 Jan - 12 Aug 2017, 32 windows of 7 days (13-15 Aug dropped).
#   Outcome log(1 + sales); T = on promotion; the plan's covariates (as script 16), standardised once with W1's means and SDs.
#   Ablation B's learners and settings, unchanged (script 09 v2's code): logistic propensity (C = 1); one ridge outcome
#   model (alpha 1) with T as an input; clipping [0.05, 0.95]; Chapter 5's detector (Algorithm 5.1; alpha 0.05; label
#   rule: residual-mean change > 2 residual SDs) and adaptation rule (Algorithm 5.2). Part 0 checks the detector copy
#   reproduces Chapter 5's Table 5.4.
#   Policies (models for W_{w+1} decided at the end of W_w): P0 never update (W1) | P1 all data so far (descriptive) |
#     P2 refit both on the latest week | P3 Chapter 5's rule with its detector | P3s P3 on 200 subsamples of Chapter 5's
#     sizes (descriptive) | P4 validity gate: refit a model if a candidate fitted on a random half of the newest week
#     lowers the loss on the other half by more than 1%.
#   HF4: over the 31 comparisons of consecutive weeks, the covariate signal fires in >= 90% (>= 28) and the label signal
#        in <= 10% (<= 3).
#   HF5: P4's mean next-week outcome MSE and propensity log-loss are each at most 1% above P2's (as HB11).
#   HF6: P0's mean next-week outcome MSE exceeds P2's by more than 1%.
#   Means are over the 31 target weeks W2-W32 (W2 uses the W1 models in every policy, as in script 09).
#
# FOLDER (put this file here):  C:\Users\info\Desktop\favorita-grocery-sales-forecasting\
# RUN (Anaconda Prompt):
#     cd "C:\Users\info\Desktop\favorita-grocery-sales-forecasting"
#     python ch6_17_favorita_gate_v1.py
# INPUTS (this folder, from script 14): fav_f6.parquet, fav_f6_history.parquet, fav_14_meta.json; holidays_events.csv and
#     oil.csv (this folder or a subfolder)
# OUTPUTS (this folder): ch6_17_windows.csv, ch6_17_policies.csv, ch6_17_detector.csv, ch6_17_subsample.csv, ch6_17_p4.csv,
#     ch6_17_results.json, ch6_17_log.txt  <-- send me the log
# CHECK VALUES: part 0 reproduces Chapter 5 Table 5.4 (as script 09); script 14 said GO; F6 rows = script 14's count;
#     32 windows of 7 days; closed-form ridge = scikit-learn Ridge.
# Expected run time: about 5-15 minutes for F6 (tested: 9.6 min on 5.9 million synthetic events, 2 CPUs); memory about 2-3 GB.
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

VERSION = "ch6_17_favorita_gate_v1.py"
FOLDER = r"C:\Users\info\Desktop\favorita-grocery-sales-forecasting"
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]
os.chdir(FOLDER)
SEED = 42; ALPHA = 0.05; CLIP = (0.05, 0.95); OVL = (0.10, 0.90)
N_SUB = int(os.environ.get("CH6_TEST_NSUB", 200)); SUB_REF, SUB_TEST = 2000, 3000; KF = 5
GATE = 0.01; DELTA_MSE = 0.01; NWIN = 32
SEL_START, PAN_START = pd.Timestamp("2016-10-01"), pd.Timestamp("2017-01-01"); OFF = (PAN_START - SEL_START).days
HOL_TYPES = ("Holiday", "Transfer", "Additional", "Bridge")
LOG = open("ch6_17_log.txt", "w", encoding="utf-8")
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
def mem_gb():
    try:
        import psutil; m = psutil.Process().memory_info(); return round(getattr(m, "peak_wset", m.rss) / 1e9, 2)
    except Exception:
        return None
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
section("1. LOAD F6 IN STREAM ORDER, BUILD THE PLAN'S COVARIATES (as script 16), 7-DAY WINDOWS")
META = json.load(open("fav_14_meta.json", encoding="utf-8"))
if not META.get("go"):
    say("  Script 14 ended with NO-GO: the pre-registration stops the replication here."); LOG.close(); sys.exit(0)
F = pd.read_parquet("fav_f6.parquet", columns=["day", "store", "item", "sales", "promo", "family", "type", "cluster", "city", "state"])
check("F6 rows = script 14's count", len(F), int(META["panel"]["rows"]))
F = F.sort_values(["day", "store", "item"], kind="stable").reset_index(drop=True)
F = F.loc[F["day"] < 7 * NWIN].reset_index(drop=True)          # 1 Jan - 12 Aug 2017; 13-15 Aug dropped
N = len(F); F["order"] = np.arange(N, dtype=np.int64)
H = pd.read_parquet("fav_f6_history.parquet", columns=["day", "store", "item", "sales", "promo"])
def find(name):
    for root, dirs, files in os.walk("."):
        if root.count(os.sep) > 2: dirs[:] = []; continue
        if name in files: return os.path.join(root, name)
    return None
store = F["store"].to_numpy(); Yu = F["sales"].to_numpy(np.float64); T = F["promo"].to_numpy().astype(int)
Y = np.log1p(np.maximum(Yu, 0.0))
def build_X(dtype=np.float64):
    """Favorita covariates of the plan (section 6), in stream order"""
    cols = []; names = []
    for c in ("type", "cluster", "family"):                 # dummies, lowest level dropped (as get_dummies(drop_first=True))
        codes, lev = pd.factorize(F[c].astype(str), sort=True)
        for l in range(1, len(lev)): cols.append(codes == l); names.append(f"{c}={lev[l]}")
    dow = (PAN_START + pd.to_timedelta(F["day"].astype(int), "D")).dt.dayofweek.to_numpy()
    for d_ in range(1, 7): cols.append(dow == d_); names.append(f"dow={d_}")
    hol = pd.read_csv(find("holidays_events.csv"))
    hol = hol.loc[hol["type"].isin(HOL_TYPES) & ~hol["transferred"].astype(str).str.lower().eq("true")].copy()
    hol["d"] = (pd.to_datetime(hol["date"]) - PAN_START).dt.days; nd = int(F["day"].max()) + 1
    hol = hol.loc[(hol["d"] >= 0) & (hol["d"] < nd)]
    for locale, col in (("National", None), ("Regional", "state"), ("Local", "city")):
        codes, lev = pd.factorize(F[col]) if col else (np.zeros(N, int), pd.Index(["all"]))
        M = np.zeros((nd, len(lev))); h = hol.loc[hol["locale"] == locale]
        for d_, nm in zip(h["d"], h["locale_name"]):
            if col is None: M[d_, 0] = 1
            elif nm in lev: M[d_, lev.get_loc(nm)] = 1
        cols.append(M[F["day"].to_numpy(), codes]); names.append(f"holiday_{locale.lower()}")
    oil = pd.read_csv(find("oil.csv")); oil.columns = ["date", "oil"]; oil["date"] = pd.to_datetime(oil["date"])
    cal = pd.DataFrame({"date": pd.date_range(SEL_START, PAN_START + pd.Timedelta(days=nd - 1))}).merge(oil, on="date", how="left")
    n_miss = int(cal["oil"].isna().sum()); cal["oil"] = cal["oil"].ffill().bfill()
    cols.append(cal["oil"].to_numpy()[OFF + F["day"].to_numpy()]); names.append("oil")
    # past-only means in stream order, with the Oct-Dec 2016 history rows first
    C = pd.concat([pd.DataFrame({"a": H["day"].to_numpy(), "store": H["store"].to_numpy(), "item": H["item"].to_numpy(),
                                 "s": H["sales"].to_numpy(np.float64), "t": H["promo"].to_numpy(np.float64), "ev": -1}),
                   pd.DataFrame({"a": F["day"].to_numpy() + OFF, "store": store, "item": F["item"].to_numpy(), "s": Yu,
                                 "t": T.astype(float), "ev": F["order"].to_numpy()})], ignore_index=True)
    C = C.sort_values(["a", "store", "item"], kind="stable").reset_index(drop=True)
    def past_mean(key, v):
        g = pd.Series(v).groupby(key); return ((g.cumsum() - v) / g.cumcount().replace(0, np.nan)).to_numpy()
    pp, ps, pt = past_mean(C["item"].to_numpy(), C["s"].to_numpy()), past_mean(C["store"].to_numpy(), C["s"].to_numpy()), \
                 past_mean(C["item"].to_numpy(), C["t"].to_numpy())
    e = C["ev"].to_numpy(); m = e >= 0; ordr = np.empty(N, np.int64); ordr[e[m]] = np.flatnonzero(m)
    nan_share = float(np.isnan(pp[ordr]).mean() + np.isnan(ps[ordr]).mean())
    for v, nm in ((pp, "product_past_mean_sales"), (ps, "store_past_mean_sales"), (pt, "product_past_promo_share")):
        cols.append(np.nan_to_num(v[ordr])); names.append(nm)
    X = np.empty((N, len(cols)), dtype=dtype)
    for j, c in enumerate(cols): X[:, j] = c
    return X, names, n_miss, nan_share
X, NAMES, OIL_MISS, NAN_SHARE = build_X(); K = X.shape[1]
say(f"  {N:,} events (1 Jan - 12 Aug 2017); {K} covariates: " + ", ".join(NAMES))
win = (F["day"].to_numpy() // 7 + 1).astype(int); NW = int(win.max())
check("windows", NW, NWIN); check("windows are contiguous in stream order", int((np.diff(win) < 0).sum()), 0)
START = {w: int(np.searchsorted(win, w, "left")) for w in range(1, NW + 1)}
END = {w: int(np.searchsorted(win, w, "right")) for w in range(1, NW + 1)}
def rows(w): return slice(START[w], END[w])
prod = F["item"].to_numpy(); dayv = F["day"].to_numpy()
scode = np.unique(store, return_inverse=True)[1]; pcode = np.unique(prod, return_inverse=True)[1]
spcode = np.unique(scode.astype(np.int64) * 100_000 + pcode, return_inverse=True)[1]
WIN = []
for w in range(1, NW + 1):
    r = rows(w); days = int(dayv[END[w] - 1] - dayv[START[w]]) + 1
    WIN.append({"window": w, "first": str((PAN_START + pd.Timedelta(days=int(dayv[START[w]]))).date()),
                "last": str((PAN_START + pd.Timedelta(days=int(dayv[END[w] - 1]))).date()), "days": days,
                "events": END[w] - START[w], "share_T": float(T[r].mean())})
    say(f"  W{w:<2d} {WIN[-1]['first']} to {WIN[-1]['last']} ({days} days): {WIN[-1]['events']:>7,} events; promoted {100 * WIN[-1]['share_T']:.1f}%")
check("every window has 7 days", int(all(w_["days"] == 7 for w_ in WIN)), 1)
del F, H, Yu; gc.collect()
mu_ = X[rows(1)].mean(0); sd_ = X[rows(1)].std(0); n_const = int((sd_ < 1e-12).sum()); sd_[sd_ < 1e-12] = 1.0
X -= mu_; X /= sd_                                          # standardised once with W1's means and SDs
say(f"  covariates standardised with W1's means and SDs ({n_const} constant in W1)")

# =============================================================================
# 2. LEARNERS (Chapter 5's settings)
# =============================================================================
class RidgeF:
    """Chapter 5's outcome model: Ridge(alpha=1.0) on [X, A], fitted in closed form from sums over row chunks
    (same solution as scikit-learn's Ridge with an intercept; avoids copying the large matrix)."""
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

section("2. CHECK: closed-form ridge = scikit-learn Ridge(alpha=1.0) on [X, A] (first 200,000 rows of W1, or all of W1 if smaller)")
rr = slice(START[1], START[1] + min(200_000, END[1] - START[1]))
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
section(f"3a. DETECTOR ON THE {NW - 1} CONSECUTIVE FULL-SIZE COMPARISONS (W_w as reference, W_{w+1} as test)")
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
section(f"5. EVALUATION ON W2-W{NW}: next-week losses (all events); effect on the common overlap set (two-way SEs)")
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
section(f"6. SUMMARY OVER W2-W{NW} (W2 uses the W1 models in every policy: a tie by construction)")
SUMM = {}; NT = NW - 1
for p in MODELS:
    q = PD[PD["policy"] == p]
    SUMM[p] = {"mean_logloss_g": float(q["logloss_g"].mean()), "mean_mse_f": float(q["mse_f"].mean()),
               "mean_abs_dev": float(q["dev_from_in_window"].abs().mean()), "sd_tau": float(q["tau"].std()),
               "windows_g_better_than_P0": int((q["logloss_g"].to_numpy() < PD[PD["policy"] == "P0"]["logloss_g"].to_numpy()).sum()),
               "windows_f_better_than_P0": int((q["mse_f"].to_numpy() < PD[PD["policy"] == "P0"]["mse_f"].to_numpy()).sum())}
    s_ = SUMM[p]
    say(f"  {p:3s}: mean log-loss g {s_['mean_logloss_g']:.5f} (below P0 in {s_['windows_g_better_than_P0']:2d}/{NT}) | mean MSE f "
        f"{s_['mean_mse_f']:.6f} (below P0 in {s_['windows_f_better_than_P0']:2d}/{NT}) | mean |tau - in-window| {s_['mean_abs_dev']:.4f} | "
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
say("  (descriptive) weekly in-window effects (common overlap set; two-way SEs): " + "; ".join(
    f"W{w_['window']} {w_['tau_in']:+.4f} ({w_['se2_in']:.4f})" for w_ in WIN[1:]))

section("7. PRE-REGISTERED DECISIONS")
cons = [d for d in DET if d["kind"] == "consecutive"]; nc = len(cons)
n_cov = sum(d["cov"] for d in cons); n_lbl = sum(d["lbl"] for d in cons)
need_cov, max_lbl = math.ceil(0.90 * nc), math.floor(0.10 * nc)
DEC = {"HF4": bool(n_cov >= need_cov and n_lbl <= max_lbl)}
say(f"  HF4 (the detector at scale): covariate signal fired in {n_cov}/{nc} (need >= {need_cov}), label signal in {n_lbl}/{nc} (need <= {max_lbl}) -> "
    f"{'SUPPORTED' if DEC['HF4'] else 'NOT SUPPORTED'}")
exf = SUMM["P4"]["mean_mse_f"] / SUMM["P2"]["mean_mse_f"] - 1; exg = SUMM["P4"]["mean_logloss_g"] / SUMM["P2"]["mean_logloss_g"] - 1
DEC["HF5"] = bool(exf <= GATE and exg <= GATE)
say(f"  HF5 (the gate matches weekly refitting): P4 vs P2 mean MSE f {100 * exf:+.2f}%, mean log-loss g {100 * exg:+.2f}% (each must be <= +1.00%) -> "
    f"{'SUPPORTED' if DEC['HF5'] else 'NOT SUPPORTED'}; P4 refits g {FITS['g, P4']}, f {FITS['f, P4']} (P2: {NW - 2}, {NW - 2})")
ex0 = SUMM["P0"]["mean_mse_f"] / SUMM["P2"]["mean_mse_f"] - 1
DEC["HF6"] = bool(ex0 > DELTA_MSE)
say(f"  HF6 (the outcome model goes stale): P0 vs P2 mean MSE f {100 * ex0:+.2f}% (must be > +1.00%) -> {'SUPPORTED' if DEC['HF6'] else 'NOT SUPPORTED'}")
say("  (descriptive) P4's refit decisions by week: " + "; ".join(f"end W{r_['end_of']}: g {'refit' if r_['refit_g'] else 'keep'}, f {'refit' if r_['refit_f'] else 'keep'}" for r_ in P4LOG))
say("  (descriptive) P3's diagnoses: " + "; ".join(f"end W{r_['end_of']}: {r_['diagnosis']}" for r_ in P3LOG if r_["policy"] == "P3"))

pd.DataFrame(WIN).to_csv("ch6_17_windows.csv", index=False); pd.DataFrame(P4LOG).to_csv("ch6_17_p4.csv", index=False)
PD.to_csv("ch6_17_policies.csv", index=False)
pd.DataFrame(DET).to_csv("ch6_17_detector.csv", index=False)
pd.DataFrame(SUB).to_csv("ch6_17_subsample.csv", index=False)
RES.update({"windows": WIN, "summary": SUMM, "cost": COST, "decisions": DEC, "HF5_excess": {"mse_f": exf, "logloss_g": exg}, "HF6_excess": ex0,
            "p4_path": P4LOG, "p3_path": P3LOG, "refits": dict(FITS), "fit_seconds": {k: round(v_, 1) for k, v_ in FIT_SEC.items()}, "checks": CHECKS,
            "covariates": NAMES, "minutes": round((time.time() - T0) / 60, 1), "peak_memory_gb": mem_gb(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v_) for k, v_ in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v_) for v_ in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(RES), open("ch6_17_results.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min; "
    f"peak memory {RES['peak_memory_gb']} GB. Send ch6_17_log.txt back.")
LOG.close()