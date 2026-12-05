# -*- coding: utf-8 -*-
"""
Created on Sun Oct 25 18:09:37 2026

@author: info
"""

# ch6_11_targeting_v2.py   (version 2, 25 Oct 2026; version 1 was never run: use this version)
# ---------------------------------------------------------------
# Chapter 6, script 11: the targeting test (effect x expected sales).
# Pre-registration: claude/ch6-targeting-prereg.md (v1.0 approved 25 Oct 2026; amendment v1.1, section 11, made after a
# code test on null data and before any real-data run). The idea came from the June results of script 07b (exploratory);
# the May round is confirmatory, the June round is a repeat reported with that caveat.
#
#   Round 1: select on 28 March - 30 April, test in 1-31 May (decides HT1-HT3)
#   Round 2: select on 28 March - 31 May,  test in 1-25 June (repeat)
#   MAIN estimator (v1.1): product slopes on fixed-effect residuals, within each window. Y = log(1 + sales), T and six
#     exogenous covariates are demeaned by product, store and date; the covariates are partialled out by least squares;
#     tau_p = sum(r_T r_Y) / sum(r_T^2) over the product's rows; base_p = sum exp(Y - tau_p T) (sales without discount).
#   SECONDARY (v1.0, as approved): cross-fitted linear batch AIPW (Chapter 4; script 07's decision value). Not deciding.
#   Rules (k = 51): EV, E (effect only), V (sales only), random (500 sets); hindsight = top k by test-month extra units.
#   Store-cluster bootstrap (500 resamples of stores) of the test-month valuation (sets and fitted parts fixed); for the
#     main estimator each product slope is linearised in the bootstrap: tau* = tau + (sum* r_T r_Y - tau sum* r_T^2) / sum r_T^2.
#   HT1 Extra(EV) - Extra(E) > 0, CI excludes 0 | HT2 Extra(EV) - Extra(V) > 0, CI excludes 0 |
#   HT3 Extra(EV) above the 97.5th percentile of the random sets.
#   NULL CALIBRATION (v1.1, main run): the main estimator's steps on 20 null datasets (true effect 0 for every product):
#     10 within-product shuffles of sales (seeds 42-51; seed 42 = the placebo) and 10 within-product draws with
#     replacement (seeds 1-10). If a hypothesis is "supported" in more than 2 of the 20, a real "supported" for it is
#     reported as not robust.
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN (Anaconda Prompt), two runs, one after the other:
#     cd "C:\Users\info\Desktop\PILLAR 3\chapter6"
#     python ch6_11_targeting_v2.py              (main run, with the null calibration)
#     python ch6_11_targeting_v2.py placebo      (placebo: sales shuffled within product, seed 42, as in script 07)
# INPUT (this folder): ch6_sample.parquet; for one check also ch6_07_results.json and
#     C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv (skipped if absent)
# OUTPUTS (this folder): ch6_11_rules.csv, ch6_11_products.csv, ch6_11_null.csv, ch6_11_results.json,
#     ch6_11_log.txt  <-- send me this file. The placebo run adds "_placebo" to every file name (send ch6_11_log_placebo.txt too).
# CHECK VALUES: S6 4,394,583 rows; 45 covariates; June rows 1,220,734; fixed-effect demeaning converges; the product
#     slopes add up to the pooled fixed-effect slope (Proposition 6.2); the AIPW valuation code reproduces script 07's
#     decision value for the spring ranking (main run); the placebo run's main-estimator results equal null dataset 1 of the
#     main run's calibration (placebo run, if ch6_11_results.json from the main run is in the folder).
# Expected run time: main run about 25-45 minutes (timed at 20.5 min in a test; the null calibration is about half of it),
#     placebo run about 10-20 minutes; memory about 5 GB at the peak (close other programs).
# ---------------------------------------------------------------

import os, sys, json, time, platform, gc, math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
import sklearn

VERSION = "ch6_11_targeting_v2.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
EARLY = r"C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv"
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]; EARLY = os.environ.get("CH6_TEST_EARLY", EARLY)
os.chdir(FOLDER)
CLIP = 0.01; RIDGE = 1.0; SEED = 42; KF = 5
K_MAIN = 51; K_SEC = (26, 102); N_RANDOM = 500; N_BOOT = 500
MIN_ROWS, MIN_ARM = 30, 5
FE_TOL, FE_MAXIT, FE_CHUNK = 1e-8, 2000, 5
NULL_SETS = [("shuffle", s) for s in range(42, 52)] + [("draw", s) for s in range(1, 11)]
if os.environ.get("CH6_TEST_NNULL"): NULL_SETS = NULL_SETS[:int(os.environ["CH6_TEST_NNULL"])]
ROBUST_MAX = 2                                              # "supported" in more than 2 of 20 null datasets -> not robust
PLACEBO = len(sys.argv) > 1 and sys.argv[1].lower() == "placebo"
SUF = "_placebo" if PLACEBO else ""
ROUNDS = [{"round": 1, "role": "confirmatory", "sel": ("2024-03-28", "2024-04-30"), "test": ("2024-05-01", "2024-05-31")},
          {"round": 2, "role": "repeat (idea formed partly on 15-25 June)", "sel": ("2024-03-28", "2024-05-31"), "test": ("2024-06-01", "2024-06-25")}]
EXO = ["holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]

LOG = open(f"ch6_11_log{SUF}.txt", "w", encoding="utf-8")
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
RES = {"script": VERSION, "run": "placebo" if PLACEBO else "main", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__,
                   "numpy": np.__version__, "sklearn": sklearn.__version__}}
say(f"{VERSION}   {'PLACEBO RUN (sales shuffled within product)' if PLACEBO else 'main run'}   started {RES['started']}")
T0 = time.time()

# =============================================================================
# 1. DATA AND COVARIATES
# =============================================================================
section("1. LOAD S6; CHAPTER 4's 45 COVARIATES (for the secondary AIPW) AND THE SIX EXOGENOUS COVARIATES (for the main estimator)")
df = pd.read_parquet("ch6_sample.parquet", columns=["dt", "month", "product_id", "store_id", "first_category_id",
                     "sale_amount", "T"] + EXO)
N = len(df); check("S6 rows", N, 4_394_583)
prod = df["product_id"].to_numpy(); pid, pcode = np.unique(prod, return_inverse=True); P = len(pid)
POS = np.argsort(pcode, kind="stable")                      # rows sorted by product (stable)
def null_sales(v, kind, seed):
    """sales with the true effect 0 for every product: shuffled within product, or drawn with replacement within product"""
    rng = np.random.default_rng(seed); new = np.empty_like(v)
    if kind == "shuffle":
        perm = np.lexsort((rng.random(len(v)), pcode)); new[POS] = v[perm]
    else:
        _, first, cnt = np.unique(pcode[POS], return_index=True, return_counts=True)
        start = np.repeat(first, cnt); size = np.repeat(cnt, cnt)
        new[POS] = v[POS][start + (rng.random(len(v)) * size).astype(np.int64)]
    return new
if PLACEBO:                                                 # as script 07's placebo (the same shuffle)
    perm = np.lexsort((np.random.default_rng(SEED).random(N), prod))
    check("placebo: shuffle stays within product", int((prod[POS] != prod[perm]).sum()), 0)
    df["sale_amount"] = null_sales(df["sale_amount"].to_numpy().copy(), "shuffle", SEED); del perm
    say("  PLACEBO: sale_amount shuffled within product; covariates and outcomes below use the shuffled sales")
Yu = df["sale_amount"].to_numpy(float); Y = np.log1p(np.maximum(Yu, 0.0)); T = df["T"].to_numpy().astype(int)
def build_X():
    c1 = pd.factorize(df["first_category_id"], sort=True)[0]; L1 = int(c1.max()) + 1
    dow = pd.to_datetime(df["dt"]).dt.dayofweek.to_numpy()
    X_ = np.empty((N, 6 + (L1 - 1) + 6 + 5), dtype=np.float64)
    for j, c in enumerate(EXO): X_[:, j] = df[c].to_numpy(dtype=np.float64)
    col = 6
    for lev in range(1, L1): X_[:, col] = (c1 == lev); col += 1
    for d_ in range(1, 7): X_[:, col] = (dow == d_); col += 1
    def past_mean(key, v):
        g = pd.Series(v).groupby(key.to_numpy()); return ((g.cumsum() - v) / g.cumcount().replace(0, np.nan)).to_numpy()
    pp = past_mean(df["product_id"], Yu); ps = past_mean(df["store_id"], Yu); pdisc = past_mean(df["product_id"], T.astype(float))
    X_[:, col] = np.nan_to_num(pp); X_[:, col + 1] = np.nan_to_num(ps); X_[:, col + 2] = np.nan_to_num(pdisc)
    X_[:, col + 3] = ~np.isnan(pp); X_[:, col + 4] = ~np.isnan(ps)
    return X_
X = build_X(); check("covariates (Chapter 4)", X.shape[1], 45)
XC = X[:, :6]                                              # the six exogenous covariates (a view)
DAY = pd.factorize(df["dt"], sort=True)[0]
dt = pd.to_datetime(df["dt"]).to_numpy(); store = df["store_id"].to_numpy()
check("June rows (1-25 June)", int((df["month"].to_numpy() == 6).sum()), 1_220_734)
check("rows are in date order", int((np.diff(dt.astype("datetime64[D]").astype(np.int64)) < 0).sum()), 0)
SALES = None if PLACEBO else Yu.copy()                      # real sales, kept for the null datasets
del df, Yu; gc.collect()
sid, scode = np.unique(store, return_inverse=True); G = len(sid)
def window(a, b):
    lo = int(np.searchsorted(dt, np.datetime64(a), "left")); hi = int(np.searchsorted(dt, np.datetime64(b) + np.timedelta64(1, "D"), "left"))
    return slice(lo, hi)
rngb = np.random.default_rng(SEED); BW = np.stack([np.bincount(rngb.integers(0, G, G), minlength=G) for _ in range(N_BOOT)]).astype(float)

# =============================================================================
# 2. THE TWO ESTIMATORS. Each returns store x product sums, so the store bootstrap only re-weights stores.
# =============================================================================
def cellsum(sl, w):
    return np.bincount(scode[sl] * P + pcode[sl], w, G * P).reshape(G, P)
def counts(sl):
    return {"n": np.bincount(pcode[sl], None, P), "n_t": np.bincount(pcode[sl], T[sl].astype(float), P)}

# 2a. MAIN: product slopes on fixed-effect residuals (amendment v1.1)
def demean(M, facs):
    """remove product, store and date means (alternating projections), FE_CHUNK columns at a time"""
    M = np.array(M, dtype=np.float64); out = np.empty_like(M); its = 0
    cnts = [np.maximum(np.bincount(f), 1).astype(float) for f in facs]
    for c0 in range(0, M.shape[1], FE_CHUNK):
        A = np.ascontiguousarray(M[:, c0:c0 + FE_CHUNK]); m = A.shape[1]; ar = np.arange(m)
        for k in range(FE_MAXIT):
            mx = 0.0
            for f, c in zip(facs, cnts):
                mm = np.bincount((f[:, None] * m + ar).ravel(), A.ravel(), len(c) * m).reshape(len(c), m) / c[:, None]
                A -= mm[f]; mx = max(mx, float(np.abs(mm).max()))
            if mx < FE_TOL: break
        its = max(its, k + 1); out[:, c0:c0 + FE_CHUNK] = A
    return out, its
FE_PREP = {}
def fe_prepare(sl):
    """T and the exogenous covariates demeaned once per window (shared by the real outcome and the null datasets)"""
    key = (sl.start, sl.stop)
    if key not in FE_PREP:
        facs = [pcode[sl], scode[sl], DAY[sl] - DAY[sl].min()]
        D, its = demean(np.column_stack([T[sl], XC[sl]]), facs)
        Xd = D[:, 1:]; Xd = Xd[:, Xd.std(0) > 1e-10]; Q = np.linalg.qr(Xd)[0]
        rT = D[:, 0] - Q @ (Q.T @ D[:, 0])
        FE_PREP[key] = {"facs": facs, "Q": Q, "rT": rT, "SXX": cellsum(sl, rT * rT), "its": its, "dropped": int(D.shape[1] - 1 - Xd.shape[1])}
    return FE_PREP[key]
def fe_fit(sl, Ycols):
    """main estimator for one or more outcome columns (n x m). Returns one dict of store x product sums per column."""
    pr = fe_prepare(sl); DY, its = demean(Ycols, pr["facs"]); rY = DY - pr["Q"] @ (pr["Q"].T @ DY)
    t_ = T[sl]; out = []
    for j in range(Ycols.shape[1]):
        ey = np.exp(Ycols[:, j])
        out.append({"kind": "fe", "SXY": cellsum(sl, pr["rT"] * rY[:, j]), "SXX": pr["SXX"], "A0": cellsum(sl, ey * (t_ == 0)),
                    "A1": cellsum(sl, ey * (t_ == 1)), "its": max(its, pr["its"]), **counts(sl)})
    return out
# 2b. SECONDARY: Chapter 4's linear batch AIPW (v1.0, as script 07's decision value)
def aipw_crossfit(sl):
    """Chapter 4's linear batch AIPW, cross-fitted on the rows of slice sl (5 random folds, seed 42)."""
    Xv, Tv, Yv = X[sl], T[sl], Y[sl]; n = len(Tv)
    pi = np.zeros(n); mu0 = np.zeros(n); mu1 = np.zeros(n)
    for tr, te in KFold(KF, shuffle=True, random_state=SEED).split(np.arange(n)):
        sc = StandardScaler().fit(Xv[tr]); a_ = sc.transform(Xv[tr]); b_ = sc.transform(Xv[te])
        pi[te] = LogisticRegression(max_iter=2000).fit(a_, Tv[tr]).predict_proba(b_)[:, 1]
        mu0[te] = Ridge(alpha=RIDGE).fit(a_[Tv[tr] == 0], Yv[tr][Tv[tr] == 0]).predict(b_)
        mu1[te] = Ridge(alpha=RIDGE).fit(a_[Tv[tr] == 1], Yv[tr][Tv[tr] == 1]).predict(b_)
        del a_, b_; gc.collect()
    pic = np.clip(pi, CLIP, 1 - CLIP)
    psi = Tv * (Yv - mu1) / pic - (1 - Tv) * (Yv - mu0) / (1 - pic) + mu1 - mu0
    return {"kind": "aipw", "Cpsi": cellsum(sl, psi), "Cn": cellsum(sl, None), "Cb": cellsum(sl, np.exp(mu0)),
            "mean_score": float(psi.mean()), **counts(sl)}
def values(E, W=None):
    """per-product effect, base and extra units (arrays over the P products); W = bootstrap store weights (B x G) or None"""
    agg = (lambda M: M.sum(0)) if W is None else (lambda M: W @ M)
    with np.errstate(invalid="ignore", divide="ignore"):
        if E["kind"] == "fe":
            sxx0 = E["SXX"].sum(0); ok = sxx0 > 1e-9; tau0 = np.where(ok, E["SXY"].sum(0) / np.where(ok, sxx0, 1.0), 0.0)
            if W is None: tau = tau0
            else:                                           # linearised slope: a resample with little treatment variation
                sxy, sxx = agg(E["SXY"]), agg(E["SXX"])     # for a product cannot make its slope explode
                tau = np.where(ok, tau0 + (sxy - tau0 * sxx) / np.where(ok, sxx0, 1.0), 0.0)
            base = agg(E["A0"]) + agg(E["A1"]) * np.exp(-tau)
        else:
            s_, n_, b_ = agg(E["Cpsi"]), agg(E["Cn"]), agg(E["Cb"])
            ok = n_ > 0; tau = np.where(ok, s_ / np.where(ok, n_, 1.0), 0.0); base = b_
    extra = np.where(ok, (np.exp(tau) - 1) * base, 0.0)
    return tau, base, extra, ok
def table(E):
    tau, base, extra, ok = values(E)
    q = pd.DataFrame({"tau": tau, "base": base, "extra": extra, "n": E["n"], "n_t": E["n_t"]}, index=pd.Index(pid, name="product_id"))
    return q[ok]
def eligible(S):
    e = S[(S["n"] >= MIN_ROWS) & (S["n_t"] >= MIN_ARM) & ((S["n"] - S["n_t"]) >= MIN_ARM)].copy()
    e["EV"] = (np.exp(e["tau"]) - 1) * e["base"]; return e
PPOS = {int(p): i for i, p in enumerate(pid)}
def choose(elig, k):
    return {"EV": set(elig.sort_values("EV", ascending=False).index[:k].astype(int)),
            "E": set(elig.sort_values("tau", ascending=False).index[:k].astype(int)),
            "V": set(elig.sort_values("base", ascending=False).index[:k].astype(int))}
def random_sets(elig, r_, k):
    rng = np.random.default_rng([SEED, r_, k]); eidx = elig.index.to_numpy()
    return [set(rng.choice(eidx, size=k, replace=False).astype(int)) for _ in range(N_RANDOM)]
def decide(diffE, ciE, diffV, ciV, ev, r975):
    return {"HT1_EV_gt_E": bool(diffE > 0 and ciE[0] > 0), "HT2_EV_gt_V": bool(diffV > 0 and ciV[0] > 0), "HT3_EV_gt_random975": bool(ev > r975)}

# check: the AIPW valuation code reproduces script 07's decision value for the spring ranking (main run only)
if not PLACEBO and os.path.exists("ch6_07_results.json") and os.path.exists(EARLY):
    section("2. CHECK: AIPW valuation code = script 07's (spring ranking valued on 15-25 June)")
    R7 = json.load(open("ch6_07_results.json", encoding="utf-8"))
    if R7.get("run") == "main":
        e = pd.read_csv(EARLY); cols = {c.lower(): c for c in e.columns}
        pc = cols.get("product_id"); ec = next(cols[nm] for nm in ["tau", "tau_hat", "effect", "estimate", "uplift_10pct", "uplift"] if nm in cols)
        e = e[[pc, ec]].rename(columns={pc: "product_id", ec: "tau_spring"}).dropna().sort_values("tau_spring", ascending=False).reset_index(drop=True)
        kH = int(math.ceil(0.10 * len(e))); R0 = set(e["product_id"].head(kH).astype(int))
        V7 = table(aipw_crossfit(window("2024-06-15", "2024-06-25")))
        exp7 = next(d["extra_units"] for d in R7["decision_value"] if d["rule"] == "R0 stale spring ranking")
        check("spring ranking's extra units on 15-25 June = script 07", round(float(V7["extra"].reindex(list(R0)).fillna(0).sum()), 1),
              round(exp7, 1), tol=0.5)
        del V7; gc.collect()
    else:
        say("  ch6_07_results.json is not from script 07's main run: check skipped")
else:
    say("  (check against script 07 skipped in this run)")

# =============================================================================
# 3. ROUNDS (main estimator, then the secondary)
# =============================================================================
ROWS_R, ROWS_P, OUT = [], [], {}
ESTIMATORS = [("fe", "MAIN: fixed-effect product slopes (amendment v1.1)"), ("aipw", "SECONDARY: pooled batch AIPW (v1.0, as approved)")]
def run_round(est, est_lab, rd):
        r_ = rd["round"]; key = f"{est}_round{r_}"
        section(f"3. {est_lab} | ROUND {r_} ({rd['role']}): select on {rd['sel'][0]} to {rd['sel'][1]}, test on {rd['test'][0]} to {rd['test'][1]}")
        ss, ts = window(*rd["sel"]), window(*rd["test"])
        say(f"  selection rows {ss.stop - ss.start:,}; test rows {ts.stop - ts.start:,}")
        t1 = time.time()
        Es = fe_fit(ss, Y[ss][:, None])[0] if est == "fe" else aipw_crossfit(ss)
        S = table(Es); elig = eligible(S)
        if est == "fe":
            pr = fe_prepare(ss)
            check(f"round {r_} selection window: fixed-effect demeaning converged (iterations < {FE_MAXIT})", int(Es["its"] < FE_MAXIT), 1)
            w_ = Es["SXX"].sum(0); pooled = Es["SXY"].sum() / w_.sum(); tau_all = values(Es)[0]
            check(f"round {r_} selection window: product slopes add up to the pooled fixed-effect slope (Proposition 6.2; |difference|)",
                  float(abs(pooled - (w_ / w_.sum() * tau_all).sum())), 0.0, tol=1e-10)
            say(f"  selection window: pooled fixed-effect slope {pooled:+.4f}; {pr['dropped']} covariate(s) absorbed by the fixed effects; "
                f"{len(S)} products with estimates ({time.time() - t1:.0f} s)")
        else:
            say(f"  selection window: mean score {Es['mean_score']:+.4f}; {len(S)} products with estimates ({time.time() - t1:.0f} s)")
        say(f"  eligible products (>= {MIN_ROWS} rows, >= {MIN_ARM} discounted and >= {MIN_ARM} full-price): {len(elig)}")
        t1 = time.time()
        Et = fe_fit(ts, Y[ts][:, None])[0] if est == "fe" else aipw_crossfit(ts)
        V = table(Et)
        if est == "fe":
            check(f"round {r_} test month: fixed-effect demeaning converged (iterations < {FE_MAXIT})", int(Et["its"] < FE_MAXIT), 1)
            say(f"  test month: pooled fixed-effect slope {Et['SXY'].sum() / Et['SXX'].sum():+.4f}; {len(V)} products valued; "
                f"total extra units if every valued product is discounted {V['extra'].sum():,.0f} ({time.time() - t1:.0f} s)")
        else:
            say(f"  test month: mean score {Et['mean_score']:+.4f}; {len(V)} products valued; total extra units if every valued product is discounted "
                f"{V['extra'].sum():,.0f} ({time.time() - t1:.0f} s)")
        Bextra = values(Et, BW)[2]                               # N_BOOT x P
        def boot_total(Sset): return Bextra[:, [PPOS[p] for p in Sset]].sum(1)
        B_all = float(V["base"].sum())
        OUT[key] = {"estimator": est, "round": r_, "selection_rows": ss.stop - ss.start, "test_rows": ts.stop - ts.start, "eligible": int(len(elig)),
                    "products_valued": int(len(V)), "extra_all_products": float(V["extra"].sum()), "k": {}}
        for k in (K_MAIN,) + K_SEC:
            sets = choose(elig, k); sets["hindsight"] = set(V.sort_values("extra", ascending=False).index[:k].astype(int))
            def ext(Sset): return float(V["extra"].reindex(list(Sset)).fillna(0).sum())
            rnd = np.array([ext(s) for s in random_sets(elig, r_, k)])
            res = {}
            for name, Sset in sets.items():
                q = V.reindex([p for p in Sset if p in V.index]); bt = boot_total(Sset)
                top5 = q.sort_values("base", ascending=False).head(5)
                res[name] = {"products": len(Sset), "valued": int(len(q)), "extra": ext(Sset), "ci": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                             "base_share": float(q["base"].sum() / B_all), "G": float(q["extra"].sum() / q["base"].sum()) if q["base"].sum() > 0 else float("nan"),
                             "top5_share_extra": float(top5["extra"].sum() / q["extra"].sum()) if q["extra"].sum() > 0 else float("nan"),
                             "overlap_hindsight": len(Sset & sets["hindsight"]), "share_of_hindsight": ext(Sset) / ext(sets["hindsight"])}
            res["random"] = {"mean": float(rnd.mean()), "p2_5": float(np.percentile(rnd, 2.5)), "p97_5": float(np.percentile(rnd, 97.5))}
            diffs = {}
            for other in ("E", "V"):
                d_ = boot_total(sets["EV"]) - boot_total(sets[other])
                diffs[f"EV-{other}"] = {"diff": res["EV"]["extra"] - res[other]["extra"], "ci": [float(np.percentile(d_, 2.5)), float(np.percentile(d_, 97.5))]}
            OUT[key]["k"][k] = {"rules": res, "differences": diffs,
                               "overlaps": {"EV-E": len(sets["EV"] & sets["E"]), "EV-V": len(sets["EV"] & sets["V"]), "E-V": len(sets["E"] & sets["V"])},
                               "sets": {nm: sorted(int(p) for p in s_) for nm, s_ in sets.items()}}
            say(f"  k = {k} ({'main' if k == K_MAIN else 'secondary'}):")
            for name in ("EV", "E", "V", "hindsight"):
                q_ = res[name]
                say(f"    {name:9s}: extra units {q_['extra']:>10,.0f} [bootstrap {q_['ci'][0]:,.0f}, {q_['ci'][1]:,.0f}] | share of predicted sales "
                    f"{100 * q_['base_share']:5.1f}% | uplift per unit {100 * q_['G']:+6.2f}% | top-5 share of extra {100 * q_['top5_share_extra']:5.1f}% | "
                    f"in hindsight set {q_['overlap_hindsight']:3d} | {100 * q_['share_of_hindsight']:5.1f}% of hindsight")
                ROWS_R.append({"estimator": est, "round": r_, "k": k, "rule": name, **{kk: vv for kk, vv in q_.items() if kk != "ci"}, "ci_lo": q_["ci"][0], "ci_hi": q_["ci"][1]})
            say(f"    random   : mean {res['random']['mean']:,.0f} [2.5-97.5%: {res['random']['p2_5']:,.0f}, {res['random']['p97_5']:,.0f}]")
            ROWS_R.append({"estimator": est, "round": r_, "k": k, "rule": "random", "extra": res["random"]["mean"], "ci_lo": res["random"]["p2_5"], "ci_hi": res["random"]["p97_5"]})
            for kk, d_ in diffs.items():
                say(f"    {kk}: {d_['diff']:+,.0f} [bootstrap 95% CI {d_['ci'][0]:+,.0f}, {d_['ci'][1]:+,.0f}]")
            say(f"    overlaps: EV-E {len(sets['EV'] & sets['E'])}, EV-V {len(sets['EV'] & sets['V'])}, E-V {len(sets['E'] & sets['V'])}")
        C = elig.join(V[["tau", "base"]].rename(columns={"tau": "tau_test", "base": "base_test"}), how="inner")
        REL = {}
        for sig, lab in (("tau", "effect (E)"), ("base", "expected sales (V)"), ("EV", "effect x sales (EV)")):
            REL[sig] = {"spearman_with_test_effect": float(stats.spearmanr(C[sig], C["tau_test"])[0]),
                        "spearman_with_test_volume": float(stats.spearmanr(C[sig], C["base_test"])[0])}
            say(f"  signal {lab:20s}: Spearman with test-month effect {REL[sig]['spearman_with_test_effect']:+.3f}, with test-month volume "
                f"{REL[sig]['spearman_with_test_volume']:+.3f}  ({len(C)} products)")
        OUT[key]["reliability"] = REL
        P_ = elig[["tau", "base", "EV", "n", "n_t"]].rename(columns={"tau": "tau_sel", "base": "V_sel"}).join(
            V[["tau", "base", "extra", "n"]].rename(columns={"tau": "tau_test", "base": "base_test", "extra": "extra_test", "n": "n_test"}), how="outer")
        P_["round"] = r_; P_["estimator"] = est; ROWS_P.append(P_.reset_index())
        del Es, Et, Bextra; gc.collect()
for rd in ROUNDS: run_round(*ESTIMATORS[0], rd)       # main estimator first; the secondary runs after the null calibration

# =============================================================================
# 4. NULL CALIBRATION OF THE MAIN ESTIMATOR (main run only)
# =============================================================================
NULLROWS = []
if not PLACEBO:
    section(f"4. NULL CALIBRATION: the main estimator on {len(NULL_SETS)} null datasets (true effect 0 for every product)")
    say("  Null datasets: sales shuffled within product (seeds 42-51; seed 42 = the placebo) and drawn with replacement within product (seeds 1-10).")
    say("  Same rounds, eligibility, rules (k = 51), random sets and bootstrap as above.")
    YN = np.empty((N, len(NULL_SETS)), np.float32)
    for j, (kind, sd) in enumerate(NULL_SETS): YN[:, j] = np.log1p(np.maximum(null_sales(SALES, kind, sd), 0.0))
    for rd in ROUNDS:
        r_ = rd["round"]; ss, ts = window(*rd["sel"]), window(*rd["test"]); t1 = time.time(); its_max = 0
        for j, (kind, sd) in enumerate(NULL_SETS):
            if j % FE_CHUNK == 0:                           # fit FE_CHUNK null datasets at a time (memory)
                cols = list(range(j, min(j + FE_CHUNK, len(NULL_SETS))))
                Ls, Lt = fe_fit(ss, YN[ss][:, cols].astype(np.float64)), fe_fit(ts, YN[ts][:, cols].astype(np.float64))
                its_max = max(its_max, max(e["its"] for e in Ls + Lt))
            Lsj, Ltj = Ls[j - cols[0]], Lt[j - cols[0]]
            elig = eligible(table(Lsj)); V = table(Ltj); sets = choose(elig, K_MAIN)
            def ext(Sset): return float(V["extra"].reindex(list(Sset)).fillna(0).sum())
            rnd = np.array([ext(s) for s in random_sets(elig, r_, K_MAIN)]); Bx = values(Ltj, BW)[2]
            bt = {nm: Bx[:, [PPOS[p] for p in s_]].sum(1) for nm, s_ in sets.items()}
            dE, dV = bt["EV"] - bt["E"], bt["EV"] - bt["V"]; ciE, ciV = np.percentile(dE, [2.5, 97.5]), np.percentile(dV, [2.5, 97.5])
            ev, e_, v_ = ext(sets["EV"]), ext(sets["E"]), ext(sets["V"]); r975 = float(np.percentile(rnd, 97.5))
            C = elig.join(V[["tau"]].rename(columns={"tau": "tau_test"}), how="inner")
            row = {"round": r_, "null": kind, "seed": sd, "EV": ev, "E": e_, "V": v_, "EV-E": ev - e_, "EV-E_lo": ciE[0], "EV-E_hi": ciE[1],
                   "EV-V": ev - v_, "EV-V_lo": ciV[0], "EV-V_hi": ciV[1], "random_p97_5": r975,
                   "spearman_sel_test_effect": float(stats.spearmanr(C["tau"], C["tau_test"])[0]), **decide(ev - e_, ciE, ev - v_, ciV, ev, r975)}
            NULLROWS.append(row)
            say(f"  round {r_} {kind:7s} seed {sd:2d}: EV {ev:+9,.0f}  E {e_:+9,.0f}  V {v_:+9,.0f} | EV-E {ev - e_:+9,.0f} [{ciE[0]:+,.0f}, {ciE[1]:+,.0f}] | "
                f"EV-V {ev - v_:+9,.0f} [{ciV[0]:+,.0f}, {ciV[1]:+,.0f}] | random 97.5% {r975:+,.0f} | supported: HT1 {'yes' if row['HT1_EV_gt_E'] else 'no '} "
                f"HT2 {'yes' if row['HT2_EV_gt_V'] else 'no '} HT3 {'yes' if row['HT3_EV_gt_random975'] else 'no '} | Spearman sel-test {row['spearman_sel_test_effect']:+.3f}")
        check(f"null calibration, round {r_}: fixed-effect demeaning converged (iterations < {FE_MAXIT})", int(its_max < FE_MAXIT), 1)
        say(f"  (round {r_}: {time.time() - t1:.0f} s)")
        del Ls, Lt; gc.collect()
    del YN; gc.collect()
    NR = pd.DataFrame(NULLROWS); NR.to_csv("ch6_11_null.csv", index=False)
    say("  Times 'supported' on null data (of " + str(len(NULL_SETS)) + "): " + "; ".join(
        f"round {r_}: HT1 {int(g['HT1_EV_gt_E'].sum())}, HT2 {int(g['HT2_EV_gt_V'].sum())}, HT3 {int(g['HT3_EV_gt_random975'].sum())}"
        for r_, g in NR.groupby("round")))
    say(f"  Mean Spearman (selection-window effect vs test-month effect) on null data: {NR['spearman_sel_test_effect'].mean():+.3f}")

FE_PREP.clear(); gc.collect()
for rd in ROUNDS: run_round(*ESTIMATORS[1], rd)       # secondary estimator (v1.0, as approved)
del X, XC; gc.collect()

# =============================================================================
# 5. PRE-REGISTERED DECISIONS
# =============================================================================
section("5. PRE-REGISTERED DECISIONS (main estimator, round 1 = May, k = 51, decides; round 2 and the secondary estimator shown, not deciding)"
        + ("  -- PLACEBO RUN: true effect 0, shown for reference only" if PLACEBO else ""))
DEC = {}; ROB = {}
if not PLACEBO:
    NR1 = NR[NR["round"] == 1]
    for h in ("HT1_EV_gt_E", "HT2_EV_gt_V", "HT3_EV_gt_random975"):
        ROB[h] = {"null_supported": int(NR1[h].sum()), "null_datasets": int(len(NR1)), "robust_if_supported": bool(NR1[h].sum() <= ROBUST_MAX)}
for est, r_ in (("fe", 1), ("fe", 2), ("aipw", 1), ("aipw", 2)):
    o = OUT[f"{est}_round{r_}"]["k"][K_MAIN]; d1, d2 = o["differences"]["EV-E"], o["differences"]["EV-V"]
    dd = decide(d1["diff"], d1["ci"], d2["diff"], d2["ci"], o["rules"]["EV"]["extra"], o["rules"]["random"]["p97_5"])
    DEC[f"{est}_round{r_}"] = dd
    tag = "DECIDES" if (r_ == 1 and est == "fe") else ("repeat" if est == "fe" else "secondary estimator")
    def lab(h):
        if not dd[h]: return "NOT SUPPORTED"
        if tag == "DECIDES" and ROB and not ROB[h]["robust_if_supported"]: return "SUPPORTED but NOT ROBUST (null calibration)"
        return "SUPPORTED"
    say(f"  {est:4s} round {r_} ({tag}): HT1 EV > E: {lab('HT1_EV_gt_E')} ({d1['diff']:+,.0f} [{d1['ci'][0]:+,.0f}, {d1['ci'][1]:+,.0f}]) | "
        f"HT2 EV > V: {lab('HT2_EV_gt_V')} ({d2['diff']:+,.0f} [{d2['ci'][0]:+,.0f}, {d2['ci'][1]:+,.0f}]) | "
        f"HT3 EV > random 97.5%: {lab('HT3_EV_gt_random975')} ({o['rules']['EV']['extra']:,.0f} vs {o['rules']['random']['p97_5']:,.0f})")
if ROB:
    say("  Null calibration, round 1: " + "; ".join(f"{h.split('_')[0]} supported in {v['null_supported']} of {v['null_datasets']} null datasets"
                                               f" ({'robust' if v['robust_if_supported'] else 'NOT robust'} if supported)" for h, v in ROB.items()))
    NULLP = {}                                              # descriptive: where the real value falls among the null values
    for r_ in (1, 2):
        o = OUT[f"fe_round{r_}"]["k"][K_MAIN]; g = NR[NR["round"] == r_]
        real = {"EV-E": o["differences"]["EV-E"]["diff"], "EV-V": o["differences"]["EV-V"]["diff"],
                "EV minus random 97.5%": o["rules"]["EV"]["extra"] - o["rules"]["random"]["p97_5"]}
        nul = {"EV-E": g["EV-E"], "EV-V": g["EV-V"], "EV minus random 97.5%": g["EV"] - g["random_p97_5"]}
        NULLP[r_] = {k_: float((1 + (nul[k_] >= real[k_]).sum()) / (1 + len(g))) for k_ in real}
        say(f"  (descriptive) round {r_}: share of null datasets at least as large as the real value, (1 + count) / (1 + {len(g)}): "
            + "; ".join(f"{k_} {real[k_]:+,.0f} -> {v_:.3f}" for k_, v_ in NULLP[r_].items()))
    RES["null_rank_p"] = NULLP
if PLACEBO and os.path.exists("ch6_11_results.json"):
    M_ = json.load(open("ch6_11_results.json", encoding="utf-8"))
    if M_.get("run") == "main" and M_.get("script") == VERSION and M_.get("null_calibration"):
        n1 = [r for r in M_["null_calibration"] if r["null"] == "shuffle" and r["seed"] == SEED]
        dif = max(abs(r["EV"] - OUT[f"fe_round{r['round']}"]["k"][K_MAIN]["rules"]["EV"]["extra"]) +
                  abs(r["E"] - OUT[f"fe_round{r['round']}"]["k"][K_MAIN]["rules"]["E"]["extra"]) +
                  abs(r["V"] - OUT[f"fe_round{r['round']}"]["k"][K_MAIN]["rules"]["V"]["extra"]) for r in n1)
        check("placebo = null dataset 1 of the main run's calibration (largest |difference| in extra units, EV + E + V)", round(float(dif), 4), 0.0, tol=0.5)

pd.DataFrame(ROWS_R).to_csv(f"ch6_11_rules{SUF}.csv", index=False)
pd.concat(ROWS_P).to_csv(f"ch6_11_products{SUF}.csv", index=False)
RES.update({"rounds": OUT, "decisions": DEC, "robustness": ROB, "null_calibration": NULLROWS, "checks": CHECKS,
            "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(RES), open(f"ch6_11_results{SUF}.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min. "
    f"Send ch6_11_log{SUF}.txt back." + ("" if PLACEBO else " Then run:  python ch6_11_targeting_v2.py placebo"))
LOG.close()