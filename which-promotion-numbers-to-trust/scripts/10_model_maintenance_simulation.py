# -*- coding: utf-8 -*-
"""
Created on Sun Oct 25 18:10:45 2026

@author: info
"""

# ch6_10_ablationB_semisynth_v2.py   (version 2, 25 Oct 2026; v1 was never run: use this version)
# ---------------------------------------------------------------
# Chapter 6, script 10: Ablation B, semi-synthetic (known truth), as pre-registered in
# claude/ch6-ablationB-prereg.md (v1.3), sections 5, 11 and 12. Runs because script 09's log arrived before 15 November.
#
#   Real X (Chapter 4's 45 covariates), real T, products, stores and order; the 13 windows of script 09.
#   Synthetic outcome Y = f(product, store, X) + tau_t * T + c_t + e
#       f: product and store effects + linear covariates, fitted on all real control rows of S6
#       e: real control residuals, resampled with replacement; the same draws in all three conditions
#       (a) null: tau = 0.15, c = 0 throughout
#       (b) label shift: c = +0.3 log points from W7 (9 May)
#       (c) effect (mechanism) shift: tau = 0.05 from W7
#   30 replications per condition. Policies, learners, detector and adaptation rule exactly as script 09:
#     P0 source-only | P1 expanding | P2 rolling | P3 component-aware (Ch. 5) | P3s (Ch. 5 window sizes)
#     P4 validity-gated (v2, prereg section 12): refit a component only if a refit on half of the newest window lowers
#        the held-out loss on the other half by more than 1%
#   Tests: HB5  in (b), P3 refits the outcome model at the end of W7 in >= 80% of replications
#          HB6  in (b) and (c), P3's post-shift (W7-W13) MAE < P0's
#          HB7  in (b) and (c), P3's post-shift MAE <= 1.10 x P2's
#          HB8  in (b), P4 refits the outcome model at the end of W7 in >= 80% of replications
#          HB9  in (b) and (c), P4's post-shift MAE <= 1.10 x P2's;   HB10  in (b) and (c), P4's post-shift MAE < P3's
#
#   Speed: the propensity models, the propensity-score signal and the common sets depend only on X and T, so they are
#   shared by all replications and conditions (and equal script 09's). The outcome models are ridge fits from
#   sums over rows, solved for all 30 replications at once. Checked against single-replication fits.
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN:  python ch6_10_ablationB_semisynth_v1.py
# INPUT (this folder): ch6_sample.parquet
# OUTPUTS (this folder): ch6_10_estimates.csv (condition x replication x policy x window),
#     ch6_10_detection.csv, ch6_10_paths.csv, ch6_10_results.json, ch6_10_log.txt  <-- send me this file
# CHECK VALUES: S6 rows, 13 windows, 45 covariates (as script 09); stats-based ridge = scikit-learn Ridge for one
#   replication; vectorised detector and estimates = single-replication versions.
# Expected run time: about 30-50 minutes; memory about 4.5 GB (close other programs).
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

VERSION = "ch6_10_ablationB_semisynth_v2.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]
os.chdir(FOLDER)
SEED = 42; ALPHA = 0.05; CLIP = (0.05, 0.95); OVL = (0.10, 0.90); KF = 5
R = int(os.environ.get("CH6_TEST_REPS", 30)); N_SUB = int(os.environ.get("CH6_TEST_NSUB", 200)); SUB_REF, SUB_TEST = 2000, 3000
TAU0, TAU_C, C_B, SHIFT_W = 0.15, 0.05, 0.30, 7
CONDS = {"a_null": {}, "b_label": {"c": C_B}, "c_effect": {"tau": TAU_C}}
HB5_SHARE, HB7_RATIO = 0.80, 1.10; GATE = 0.01

LOG = open("ch6_10_log.txt", "w", encoding="utf-8")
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
RES = {"script": VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "replications": R, "subsamples": N_SUB,
       "truth": {"tau": TAU0, "tau_after_shift_c": TAU_C, "label_shift_b": C_B, "shift_window": SHIFT_W},
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "numpy": np.__version__, "sklearn": sklearn.__version__}}
say(f"{VERSION}   started {RES['started']}   replications {R}, subsamples {N_SUB}")
T0 = time.time()

# =============================================================================
# 1. DATA, COVARIATES, WINDOWS (as script 09)
# =============================================================================
section("1. DATA, COVARIATES AND WINDOWS (as script 09)")
df = pd.read_parquet("ch6_sample.parquet", columns=["dt", "product_id", "store_id", "first_category_id", "sale_amount", "T",
                     "holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"])
N = len(df); check("S6 rows", N, 4_394_583)
Yu = df["sale_amount"].to_numpy(float); Yreal = np.log1p(np.maximum(Yu, 0.0)); T = df["T"].to_numpy().astype(int)
def build_X():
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
dt = pd.to_datetime(df["dt"]); win = ((dt - dt.min()).dt.days // 7 + 1).to_numpy()
NW = int(win.max()); check("windows", NW, 13); check("windows are contiguous in stream order", int((np.diff(win) < 0).sum()), 0)
START = {w: int(np.searchsorted(win, w, "left")) for w in range(1, NW + 1)}
END = {w: int(np.searchsorted(win, w, "right")) for w in range(1, NW + 1)}
def rows(w): return slice(START[w], END[w])
pcode = np.unique(df["product_id"].to_numpy(), return_inverse=True)[1]; scode = np.unique(df["store_id"].to_numpy(), return_inverse=True)[1]
P_, G_ = int(pcode.max()) + 1, int(scode.max()) + 1
del df, dt, Yu; gc.collect()
mu_ = X[rows(1)].mean(0); sd_ = X[rows(1)].std(0); sd_[sd_ < 1e-12] = 1.0
X -= mu_; X /= sd_
say(f"  {N:,} events in {NW} windows; covariates standardised with W1's means and SDs (as script 09)")

# =============================================================================
# 2. SYNTHETIC OUTCOMES
# =============================================================================
section("2. SYNTHETIC OUTCOME: f = product + store effects + linear covariates, fitted on all real control rows")
ctrl = np.where(T == 0)[0]
def demean2(M, pc_, sc_, tol=1e-8, maxit=500, copy=True):  # as script 08 (copy=False demeans in place)
    M = np.array(M, dtype=np.float64, copy=copy); M = M[:, None] if M.ndim == 1 else M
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
Yc = Yreal[ctrl]
sdc = np.array([X[ctrl, j].std() for j in range(K)]); keep = np.where(sdc > 1e-10)[0]
Xd = X[np.ix_(ctrl, keep)]                                  # one copy of the control rows
Xd = demean2(Xd, pcC, scC, copy=False); Yd = demean2(Yc, pcC, scC)[:, 0]
ok_ = Xd.std(0) > 1e-6 * sdc[keep]; keep, Xd = keep[ok_], Xd[:, ok_]
beta = np.zeros(K); beta[keep] = np.linalg.lstsq(Xd, Yd, rcond=None)[0]; del Xd, Yd; gc.collect()
r_ = Yc - (X @ beta)[ctrl]
a = np.zeros(P_); d = np.zeros(G_); c0 = r_.mean(); rr = r_ - c0
for _ in range(500):
    a_new = np.bincount(pcC, weights=rr - d[scC], minlength=P_) / np.maximum(np.bincount(pcC, minlength=P_), 1)
    d_new = np.bincount(scC, weights=rr - a_new[pcC], minlength=G_) / np.maximum(np.bincount(scC, minlength=G_), 1)
    ch = max(np.abs(a_new - a).max(), np.abs(d_new - d).max()); a, d = a_new, d_new
    if ch < 1e-9: break
fbase = c0 + X @ beta + a[pcode] + d[scode]
resid = Yc - fbase[ctrl]
say(f"  covariates in f: {len(keep)} of {K}; control rows {len(ctrl):,}; R2 of f on control rows {1 - resid.var() / Yc.var():.3f}; "
    f"residual SD {resid.std():.3f}")
rng = np.random.default_rng(SEED)
Y0 = np.empty((N, R), dtype=np.float32)
for j in range(R): Y0[:, j] = fbase + resid[rng.integers(0, len(resid), N)]
Y0 += np.float32(TAU0) * T[:, None].astype(np.float32)        # condition (a); (b) and (c) are added per window
del resid, Yc, r_, rr, fbase, Yreal; gc.collect()
say(f"  synthetic outcomes: {N:,} x {R} ({Y0.nbytes / 1e9:.2f} GB); the same noise draws in all three conditions")
def tau_of(cond, w): return CONDS[cond].get("tau", TAU0) if w >= SHIFT_W else TAU0
def c_of(cond, w): return CONDS[cond].get("c", 0.0) if w >= SHIFT_W else 0.0
def Ywin(cond, r, w, cols=None):
    """outcomes of condition cond on rows r of window w (n x R or n x len(cols)), float64"""
    y = Y0[r] if cols is None else Y0[r][:, cols]
    y = y.astype(np.float64)
    dt_ = tau_of(cond, w) - TAU0
    if dt_ != 0: y += dt_ * T[r][:, None]
    c_ = c_of(cond, w)
    if c_ != 0: y += c_
    return y

# =============================================================================
# 3. SHARED PIECES: propensity models, sums for the ridge fits, common sets
# =============================================================================
def fit_g(r): return LogisticRegression(max_iter=1000, C=1.0, random_state=42).fit(X[r], T[r])
def prob(g, r): return g.predict_proba(X[r])[:, 1]
class Stats:
    """sums over rows for Chapter 5's ridge on Z = [X, A]: n, sum z, Z'Z and Z'Y0 (all replications)"""
    def __init__(s, r):
        idx = np.arange(r.start, r.stop) if isinstance(r, slice) else np.asarray(r)
        Kp = K + 1; s.n = 0; s.S = np.zeros(Kp); s.M = np.zeros((Kp, Kp)); s.ZY = np.zeros((Kp, R)); s.SY = np.zeros(R)
        s.ZT = np.zeros(Kp); s.ST = 0.0
        for c0_ in range(0, len(idx), 400_000):
            ii = idx[c0_:c0_ + 400_000]
            Z = np.empty((len(ii), Kp)); Z[:, :K] = X[ii]; Z[:, K] = T[ii]; y = Y0[ii].astype(np.float64)
            s.n += len(ii); s.S += Z.sum(0); s.M += Z.T @ Z; s.ZY += Z.T @ y; s.SY += y.sum(0)
            s.ZT += Z.T @ T[ii]; s.ST += float(T[ii].sum())
    def __add__(s, o):
        q = object.__new__(Stats)
        for k in ("n", "S", "M", "ZY", "SY", "ZT", "ST"): setattr(q, k, getattr(s, k) + getattr(o, k))
        return q
    def __sub__(s, o):
        q = object.__new__(Stats)
        for k in ("n", "S", "M", "ZY", "SY", "ZT", "ST"): setattr(q, k, getattr(s, k) - getattr(o, k))
        return q
def ridge(st, cond_terms):
    """ridge (alpha = 1, intercept) on stats st; cond_terms = list of (rows-weight dtau, dc) pieces for the condition:
    Z'Y = ZY + dtau * Z'T + dc * sum z ; sum Y = SY + dtau * sum T + dc * n. Returns coef (K+1, R), intercept (R)."""
    ZY = st.ZY.copy(); SY = st.SY.copy()
    for (zt, stt, s_, n_, dtau, dc) in cond_terms:
        ZY += dtau * zt[:, None] + dc * s_[:, None]; SY += dtau * stt + dc * n_
    zb = st.S / st.n; yb = SY / st.n
    A = st.M - st.n * np.outer(zb, zb) + np.eye(K + 1)
    coef = np.linalg.solve(A, ZY - st.n * np.outer(zb, yb)); icpt = yb - zb @ coef
    return coef, icpt
def terms_for(cond, windows, part_stats):
    return [(part_stats[w].ZT, part_stats[w].ST, part_stats[w].S, part_stats[w].n, tau_of(cond, w) - TAU0, c_of(cond, w)) for w in windows]
def mu(coef, icpt, r, a_=None):
    t_ = T[r] if a_ is None else a_
    return X[r] @ coef[:K] + np.outer(t_ if np.ndim(t_) else np.full(X[r].shape[0], t_), coef[K]) + icpt

section("3. SHARED PIECES (depend only on X and T): propensity models, sums for the ridge fits, common sets")
t1 = time.time()
G_W = {w: fit_g(rows(w)) for w in range(1, NW + 1)}
G_EXP = {w: fit_g(slice(0, END[w])) for w in range(2, NW)}
STW = {w: Stats(rows(w)) for w in range(1, NW + 1)}
CF = {}                                                    # in-window cross-fit: propensity, folds, fold stats
for v in range(2, NW + 1):
    n = END[v] - START[v]; base = START[v]; pi_cf = np.zeros(n); folds = []
    for tr, te in KFold(KF, shuffle=True, random_state=SEED).split(np.arange(n)):
        pi_cf[te] = prob(fit_g(base + tr), base + te); folds.append((base + te, STW[v] - Stats(base + te)))
    CF[v] = {"pi": pi_cf, "common": (pi_cf >= OVL[0]) & (pi_cf <= OVL[1]), "folds": folds}
say(f"  13 window, 11 expanding and 60 cross-fit propensity models; sums for the ridge fits ({time.time() - t1:.0f} s)")
HALF = {}                                                  # P4: random halves of each window (seed 42 + w)
for w in range(2, NW):
    idx = np.random.default_rng(SEED + w).permutation(np.arange(START[w], END[w])); h = len(idx) // 2
    HALF[w] = (np.sort(idx[:h]), np.sort(idx[h:]))
G_HALF = {w: fit_g(HALF[w][0]) for w in HALF}; ST_HALF = {w: Stats(HALF[w][0]) for w in HALF}
G4 = {2: 1}; gref4 = 1; G4LOG = []                         # P4's propensity path depends only on X and T: shared
for w in range(2, NW):
    a_, b_ = HALF[w]; l_old = log_loss(T[b_], prob(G_W[gref4], b_), labels=[0, 1]); l_new = log_loss(T[b_], prob(G_HALF[w], b_), labels=[0, 1])
    refit = (l_old - l_new) / l_old > GATE
    G4LOG.append({"end_of": w, "g_ref_before": gref4, "loss_old": float(l_old), "loss_new": float(l_new), "refit_g": bool(refit)})
    if refit: gref4 = w
    G4[w + 1] = gref4
say("  P4 propensity decisions (shared): " + ", ".join(f"end of W{d['end_of']}: {'refit' if d['refit_g'] else 'keep'} "
    f"({100 * (d['loss_old'] - d['loss_new']) / d['loss_old']:+.2f}%)" for d in G4LOG))
SIG1 = {}
def sig1_full(wg, wt):
    if (wg, wt) not in SIG1:
        SIG1[(wg, wt)] = ks_2samp(prob(G_W[wg], rows(wg)), prob(G_W[wg], rows(wt))).pvalue < ALPHA
    return SIG1[(wg, wt)]
rngs = np.random.default_rng(SEED + 1)
SREF = {w: [np.sort(rngs.choice(np.arange(START[w], END[w]), SUB_REF, replace=False)) for _ in range(N_SUB)] for w in range(1, NW + 1)}
STEST = {w: [np.sort(rngs.choice(np.arange(START[w], END[w]), SUB_TEST, replace=False)) for _ in range(N_SUB)] for w in range(1, NW + 1)}
GSUB, SIG1S, SSUB = {}, {}, {}
def sig1_sub(wg, wt, b):
    if (wg, wt, b) not in SIG1S:
        if (wg, b) not in GSUB: GSUB[(wg, b)] = fit_g(SREF[wg][b])
        g = GSUB[(wg, b)]; SIG1S[(wg, wt, b)] = ks_2samp(prob(g, SREF[wg][b]), prob(g, STEST[wt][b])).pvalue < ALPHA
    return SIG1S[(wg, wt, b)]
def stats_sub(wf, b):
    if (wf, b) not in SSUB: SSUB[(wf, b)] = Stats(SREF[wf][b])
    return SSUB[(wf, b)]

# =============================================================================
# 4. DETECTOR SIGNALS 2 AND 3 FOR MANY REPLICATIONS AT ONCE
# =============================================================================
def outcome_signals(rs, rt):
    """rs, rt: residual matrices (n_ref x m, n_test x m). Returns label flags and the mechanism KS p-values (lazily)."""
    tt = ttest_ind(rs, rt, axis=0, equal_var=False).pvalue
    dm = rt.mean(0) - rs.mean(0); thr = 2 * rs.std(0)
    lbl = (tt < ALPHA) & (np.abs(dm) > thr)
    return lbl, dm, thr
def diag_many(cov, lbl, rs, rt):
    out = []
    for j in range(len(lbl)):
        if cov and lbl[j]: out.append("mixed")
        elif cov: out.append("covariate")
        elif lbl[j]: out.append("label")
        elif ks_2samp(rs[:, j], rt[:, j]).pvalue < ALPHA: out.append("mechanism")
        else: out.append("label")
    return out
ORDER = ["mixed", "covariate", "label", "mechanism"]

# =============================================================================
# 5. CHECKS AGAINST SINGLE-REPLICATION VERSIONS (condition b, replication 0)
# =============================================================================
section("5. CHECKS: stats-based ridge and vectorised detector = single-replication versions (condition b, replication 0)")
cond = "b_label"
coef, icpt = ridge(STW[6], terms_for(cond, [6], STW))
y6 = Ywin(cond, rows(6), 6)[:, 0]
sk = Ridge(alpha=1.0).fit(np.column_stack([X[rows(6)], T[rows(6)]]), y6)
check("ridge on W6 = scikit-learn Ridge (largest |difference|)", float(np.abs(np.append(sk.coef_, sk.intercept_) - np.append(coef[:, 0], icpt[0])).max()), 0.0, tol=1e-6)
rs_ = Ywin(cond, rows(6), 6) - mu(coef, icpt, rows(6)); rt_ = Ywin(cond, rows(7), 7) - mu(coef, icpt, rows(7))
lbl_v, dm_v, thr_v = outcome_signals(rs_, rt_)
rs0 = y6 - sk.predict(np.column_stack([X[rows(6)], T[rows(6)]])); rt0 = Ywin(cond, rows(7), 7)[:, 0] - sk.predict(np.column_stack([X[rows(7)], T[rows(7)]]))
lbl_1 = (ttest_ind(rs0, rt0, equal_var=False).pvalue < ALPHA) and (abs(rt0.mean() - rs0.mean()) > 2 * rs0.std())
check("W6 -> W7 label signal, vectorised = single", bool(lbl_v[0]), bool(lbl_1))
check("W6 -> W7 residual mean change, vectorised = single (|difference|)", float(abs(dm_v[0] - (rt0.mean() - rs0.mean()))), 0.0, tol=1e-6)
say(f"  condition b, replication 0, W6 -> W7: residual mean change {dm_v[0]:+.4f}, label threshold {thr_v[0]:.4f}")

# =============================================================================
# 6. RUN THE THREE CONDITIONS
# =============================================================================
EST = []; DETROWS = []; PATHS = []; SUMM = {}
for cond in CONDS:
    section(f"6. CONDITION {cond}: tau {TAU0} -> {tau_of(cond, NW)}, level shift {c_of(cond, NW):+.2f} from W{SHIFT_W}")
    t1 = time.time()
    FW = {w: ridge(STW[w], terms_for(cond, [w], STW)) for w in range(1, NW + 1)}
    FEXP = {}; acc = STW[1]
    for w in range(2, NW):
        acc = acc + STW[w]; FEXP[w] = ridge(acc, terms_for(cond, range(1, w + 1), STW))
    # consecutive full-size comparisons
    for w in range(1, NW):
        cov = sig1_full(w, w + 1); co, ic = FW[w]
        rs = Ywin(cond, rows(w), w) - mu(co, ic, rows(w)); rt = Ywin(cond, rows(w + 1), w + 1) - mu(co, ic, rows(w + 1))
        lbl, dm, thr = outcome_signals(rs, rt); dg = diag_many(cov, lbl, rs, rt); del rs, rt
        cnt = collections.Counter(dg)
        DETROWS.append({"condition": cond, "comparison": f"W{w}->W{w + 1}", "size": "full", "cov_fired": bool(cov),
                        "label_fired_share": float(lbl.mean()), "mean_resid_change": float(dm.mean()), "mean_threshold": float(thr.mean()),
                        **{f"share_{k}": cnt.get(k, 0) / R for k in ORDER}})
        say(f"  W{w:<2d} -> W{w + 1:<2d} full size: covariate signal {'fired' if cov else 'silent'}; label fired in {100 * lbl.mean():.0f}% of reps; "
            f"residual mean change {dm.mean():+.4f} (threshold {thr.mean():.3f}); diagnoses "
            + ", ".join(f"{k} {100 * cnt.get(k, 0) / R:.0f}%" for k in ORDER if cnt.get(k, 0)))
    # policies
    gref3 = 1; fref3 = np.ones(R, int)                     # P3: g path shared (signal 1 depends only on X, T); f per replication
    gref3s = np.ones(R, int); fref3s = np.ones(R, int)
    MOD = {p: {} for p in ("P0", "P1", "P2", "P3", "P3s", "P4")}
    fref4 = np.ones(R, int)
    for p in MOD: MOD[p][2] = ("shared", 1, np.ones(R, int), "window")
    for w in range(2, NW):
        v = w + 1
        MOD["P0"][v] = ("shared", 1, np.ones(R, int), "window"); MOD["P2"][v] = ("shared", w, np.full(R, w), "window")
        MOD["P1"][v] = ("expanding", w, np.full(R, w), "expanding")
        # P3 at full size
        cov = sig1_full(gref3, w); new_f = np.zeros(R, bool)
        for wf in np.unique(fref3):
            js = np.where(fref3 == wf)[0]; co, ic = FW[wf]; co, ic = co[:, js], ic[js]
            rs = Ywin(cond, rows(wf), wf, js) - mu(co, ic, rows(wf)); rt = Ywin(cond, rows(w), w, js) - mu(co, ic, rows(w))
            lbl, _, _ = outcome_signals(rs, rt); dg = diag_many(cov, lbl, rs, rt); del rs, rt
            for j, dgn in zip(js, dg): new_f[j] = dgn in ("label", "mechanism", "mixed")
        if cov: gref3 = w
        PATHS += [{"condition": cond, "policy": "P3", "end_of": w, "rep": int(j), "g_ref_next": gref3, "f_ref_before": int(fref3[j]),
                   "refit_f": bool(new_f[j])} for j in range(R)]
        fref3 = np.where(new_f, w, fref3)
        MOD["P3"][v] = ("shared", gref3, fref3.copy(), "window")
        # P3s at Chapter 5's sizes: most frequent diagnosis over N_SUB subsamples, per replication
        votes = np.zeros((R, 4), int)
        for (wg, wf) in set(zip(gref3s.tolist(), fref3s.tolist())):
            js = np.where((gref3s == wg) & (fref3s == wf))[0]
            for b in range(N_SUB):
                cov_b = sig1_sub(wg, w, b); st = stats_sub(wf, b)
                co, ic = ridge(st, [(st.ZT, st.ST, st.S, st.n, tau_of(cond, wf) - TAU0, c_of(cond, wf))]); co, ic = co[:, js], ic[js]
                rs = Ywin(cond, SREF[wf][b], wf, js) - mu(co, ic, SREF[wf][b]); rt = Ywin(cond, STEST[w][b], w, js) - mu(co, ic, STEST[w][b])
                lbl, _, _ = outcome_signals(rs, rt)
                for j, dgn in zip(js, diag_many(cov_b, lbl, rs, rt)): votes[j, ORDER.index(dgn)] += 1
        mode = [ORDER[int(np.argmax(votes[j]))] for j in range(R)]      # argmax takes the first of equal counts: ORDER decides ties
        ng = np.array([m in ("covariate", "mixed") for m in mode]); nf = np.array([m in ("label", "mechanism", "mixed") for m in mode])
        PATHS += [{"condition": cond, "policy": "P3s", "end_of": w, "rep": int(j), "g_ref_next": int(w if ng[j] else gref3s[j]),
                   "f_ref_before": int(fref3s[j]), "refit_f": bool(nf[j]), "diagnosis": mode[j]} for j in range(R)]
        gref3s = np.where(ng, w, gref3s); fref3s = np.where(nf, w, fref3s)
        MOD["P3s"][v] = ("perrep", gref3s.copy(), fref3s.copy(), "window")
        # P4 validity gate for the outcome model, per replication (held-out MSE on half B of W_w)
        a_, b_ = HALF[w]; st = ST_HALF[w]
        co_n, ic_n = ridge(st, [(st.ZT, st.ST, st.S, st.n, tau_of(cond, w) - TAU0, c_of(cond, w))])
        yb = Ywin(cond, b_, w); mse_new = ((yb - mu(co_n, ic_n, b_)) ** 2).mean(0); mse_old = np.zeros(R)
        for wf in np.unique(fref4):
            js = np.where(fref4 == wf)[0]; co, ic = FW[wf]; mse_old[js] = ((yb[:, js] - mu(co[:, js], ic[js], b_)) ** 2).mean(0)
        nf4 = (mse_old - mse_new) / mse_old > GATE; del yb
        PATHS += [{"condition": cond, "policy": "P4", "end_of": w, "rep": int(j), "g_ref_next": G4[v], "f_ref_before": int(fref4[j]),
                   "refit_f": bool(nf4[j]), "mse_old": float(mse_old[j]), "mse_new": float(mse_new[j])} for j in range(R)]
        fref4 = np.where(nf4, w, fref4)
        MOD["P4"][v] = ("shared", G4[v], fref4.copy(), "window")
    # estimates on the common set
    for v in range(2, NW + 1):
        r = rows(v); cm = CF[v]["common"]; tv = T[r]; yv = Ywin(cond, r, v); truth = tau_of(cond, v)
        def aipw(pi, m1, m0):
            pc = np.clip(pi, *CLIP)[:, None]; return (m1 - m0 + tv[:, None] * (yv - m1) / pc - (1 - tv)[:, None] * (yv - m0) / (1 - pc))[cm].mean(0)
        m1 = np.zeros_like(yv); m0 = np.zeros_like(yv)
        for te, st in CF[v]["folds"]:
            co, ic = ridge(st, [(st.ZT, st.ST, st.S, st.n, tau_of(cond, v) - TAU0, c_of(cond, v))])
            loc = te - START[v]; m1[loc] = mu(co, ic, te, 1); m0[loc] = mu(co, ic, te, 0)
        tau_in = aipw(CF[v]["pi"], m1, m0)
        EST += [{"condition": cond, "rep": j, "policy": "in-window", "window": v, "tau_hat": float(tau_in[j]), "truth": truth} for j in range(R)]
        def mean_score(pi, co, ic, js):
            m1_, m0_ = mu(co, ic, r, 1), mu(co, ic, r, 0); pc = np.clip(pi, *CLIP)[:, None]; yj = yv[:, js]
            return (m1_ - m0_ + tv[:, None] * (yj - m1_) / pc - (1 - tv)[:, None] * (yj - m0_) / (1 - pc))[cm].mean(0)
        for p in MOD:
            kind, gsel, fsel, fkind = MOD[p][v]
            out = np.zeros(R)
            if kind == "perrep":                           # P3s: propensity model may differ by replication
                for wg in np.unique(gsel):
                    jg = np.where(gsel == wg)[0]; pi = prob(G_W[wg], r)
                    for wf in np.unique(fsel[jg]):
                        js = jg[fsel[jg] == wf]; co, ic = FW[wf]; out[js] = mean_score(pi, co[:, js], ic[js], js)
            else:
                pi = prob(G_EXP[gsel] if kind == "expanding" else G_W[gsel], r)
                for wf in np.unique(fsel):
                    js = np.where(fsel == wf)[0]; co, ic = (FEXP[wf] if fkind == "expanding" else FW[wf])
                    out[js] = mean_score(pi, co[:, js], ic[js], js)
            EST += [{"condition": cond, "rep": j, "policy": p, "window": v, "tau_hat": float(out[j]), "truth": truth} for j in range(R)]
        del yv, m1, m0
    say(f"  ({time.time() - t1:.0f} s)")
    gc.collect()

# =============================================================================
# 7. METRICS AND PRE-REGISTERED DECISIONS
# =============================================================================
section("7. ACCURACY OF THE WEEKLY EFFECT ESTIMATE (MAE against the truth, common set)")
E = pd.DataFrame(EST); E["abs_err"] = (E["tau_hat"] - E["truth"]).abs(); E["err"] = E["tau_hat"] - E["truth"]
E["phase"] = np.where(E["window"] >= SHIFT_W, "post", "pre")
TAB = E.groupby(["condition", "policy", "phase"]).agg(mae=("abs_err", "mean"), bias=("err", "mean")).reset_index()
POLS = ["P0", "P1", "P2", "P3", "P3s", "P4", "in-window"]
for cond in CONDS:
    q = TAB[TAB["condition"] == cond]
    say(f"  {cond}:")
    for p in POLS:
        pre = q[(q["policy"] == p) & (q["phase"] == "pre")].iloc[0]; post = q[(q["policy"] == p) & (q["phase"] == "post")].iloc[0]
        say(f"    {p:9s}: W2-W6 MAE {pre['mae']:.4f} (bias {pre['bias']:+.4f}) | W7-W13 MAE {post['mae']:.4f} (bias {post['bias']:+.4f})")
    SUMM[cond] = {p: {"mae_pre": float(q[(q['policy'] == p) & (q['phase'] == 'pre')]['mae'].iloc[0]),
                      "mae_post": float(q[(q['policy'] == p) & (q['phase'] == 'post')]['mae'].iloc[0]),
                      "bias_post": float(q[(q['policy'] == p) & (q['phase'] == 'post')]['bias'].iloc[0])} for p in POLS}
section("8. OUTCOME-MODEL REFITS AFTER THE SHIFT")
PA = pd.DataFrame(PATHS); REFIT = {}
for cond in CONDS:
    for p in ("P3", "P3s", "P4"):
        q = PA[(PA["condition"] == cond) & (PA["policy"] == p)]
        at7 = float(q[q["end_of"] == SHIFT_W]["refit_f"].mean()); any_post = float(q[q["end_of"] >= SHIFT_W].groupby("rep")["refit_f"].any().mean())
        any_pre = float(q[q["end_of"] < SHIFT_W].groupby("rep")["refit_f"].any().mean())
        REFIT[f"{cond}_{p}"] = {"at_end_of_W7": at7, "any_W7_to_W12": any_post, "any_W2_to_W6": any_pre}
        say(f"  {cond:9s} {p:3s}: refits the outcome model at the end of W7 in {100 * at7:.0f}% of reps; at least once at the end of W7-W12 in "
            f"{100 * any_post:.0f}%; at least once at the end of W2-W6 in {100 * any_pre:.0f}%")
section("9. PRE-REGISTERED DECISIONS")
DEC = {"HB5_P3_refits_f_at_W7_ge_80pct_in_b": bool(REFIT["b_label_P3"]["at_end_of_W7"] >= HB5_SHARE)}
say(f"  HB5: in (b), P3 refits the outcome model at the end of W7 in {100 * REFIT['b_label_P3']['at_end_of_W7']:.0f}% of reps -> "
    f"{'SUPPORTED' if DEC['HB5_P3_refits_f_at_W7_ge_80pct_in_b'] else 'NOT SUPPORTED'}")
for cond in ("b_label", "c_effect"):
    s_ = SUMM[cond]
    DEC[f"HB6_{cond}_P3_lt_P0"] = bool(s_["P3"]["mae_post"] < s_["P0"]["mae_post"])
    DEC[f"HB7_{cond}_P3_le_1.10xP2"] = bool(s_["P3"]["mae_post"] <= HB7_RATIO * s_["P2"]["mae_post"])
    say(f"  HB6 ({cond}): P3 post-shift MAE {s_['P3']['mae_post']:.4f} vs P0 {s_['P0']['mae_post']:.4f} -> {'yes' if DEC[f'HB6_{cond}_P3_lt_P0'] else 'no'}")
    say(f"  HB7 ({cond}): P3 {s_['P3']['mae_post']:.4f} vs 1.10 x P2 = {HB7_RATIO * s_['P2']['mae_post']:.4f} -> {'yes' if DEC[f'HB7_{cond}_P3_le_1.10xP2'] else 'no'}")
DEC["HB6"] = DEC["HB6_b_label_P3_lt_P0"] and DEC["HB6_c_effect_P3_lt_P0"]
DEC["HB7"] = DEC["HB7_b_label_P3_le_1.10xP2"] and DEC["HB7_c_effect_P3_le_1.10xP2"]
DEC["HB8_P4_refits_f_at_W7_ge_80pct_in_b"] = bool(REFIT["b_label_P4"]["at_end_of_W7"] >= HB5_SHARE)
say(f"  HB8: in (b), P4 refits the outcome model at the end of W7 in {100 * REFIT['b_label_P4']['at_end_of_W7']:.0f}% of reps -> "
    f"{'SUPPORTED' if DEC['HB8_P4_refits_f_at_W7_ge_80pct_in_b'] else 'NOT SUPPORTED'}")
for cond in ("b_label", "c_effect"):
    s_ = SUMM[cond]
    DEC[f"HB9_{cond}_P4_le_1.10xP2"] = bool(s_["P4"]["mae_post"] <= HB7_RATIO * s_["P2"]["mae_post"])
    DEC[f"HB10_{cond}_P4_lt_P3"] = bool(s_["P4"]["mae_post"] < s_["P3"]["mae_post"])
    say(f"  HB9 ({cond}): P4 {s_['P4']['mae_post']:.4f} vs 1.10 x P2 = {HB7_RATIO * s_['P2']['mae_post']:.4f} -> {'yes' if DEC[f'HB9_{cond}_P4_le_1.10xP2'] else 'no'}")
    say(f"  HB10 ({cond}): P4 {s_['P4']['mae_post']:.4f} vs P3 {s_['P3']['mae_post']:.4f} -> {'yes' if DEC[f'HB10_{cond}_P4_lt_P3'] else 'no'}")
DEC["HB9"] = DEC["HB9_b_label_P4_le_1.10xP2"] and DEC["HB9_c_effect_P4_le_1.10xP2"]
DEC["HB10"] = DEC["HB10_b_label_P4_lt_P3"] and DEC["HB10_c_effect_P4_lt_P3"]
say(f"  HB9 overall: {'SUPPORTED' if DEC['HB9'] else 'NOT SUPPORTED'}; HB10 overall: {'SUPPORTED' if DEC['HB10'] else 'NOT SUPPORTED'}")
nrf = PA[PA["policy"] == "P4"].groupby("condition")["refit_f"].mean()
say("  P4 outcome-model refits (share of the 11 decisions x replications): " + ", ".join(f"{c} {100 * v_:.0f}%" for c, v_ in nrf.items())
    + f"; propensity refits {sum(d['refit_g'] for d in G4LOG)} of 11")
say(f"  HB6 overall: {'SUPPORTED' if DEC['HB6'] else 'NOT SUPPORTED'}; HB7 overall: {'SUPPORTED' if DEC['HB7'] else 'NOT SUPPORTED'}")

E.to_csv("ch6_10_estimates.csv", index=False); pd.DataFrame(DETROWS).to_csv("ch6_10_detection.csv", index=False); PA.to_csv("ch6_10_paths.csv", index=False)
RES.update({"summary": SUMM, "refits": REFIT, "p4_propensity_path": G4LOG, "detection": DETROWS, "decisions": DEC, "checks": CHECKS,
            "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v_) for k, v_ in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v_) for v_ in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(RES), open("ch6_10_results.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min. "
    "Send ch6_10_log.txt back.")
LOG.close()