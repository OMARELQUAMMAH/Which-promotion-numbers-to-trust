# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 16:45:16 2026

@author: info
"""

# ch6_16_favorita_stream_v1.py   (version 1, 21 Nov 2026)
# ---------------------------------------------------------------
# Chapter 6 external replication on Favorita, script 16: streaming estimate = batch estimate.
# Pre-registration: claude/ch6-favorita-prereg.md, section 6 (HF3). Run ONLY after script 14 said GO and Omar approved the plan.
#
#   E2-F   Chapter 4's CausalStream (script 05's recording copy of ccpe_twonode_v1.CausalStreamState, unchanged) on F6
#          in stream order (date, then store, then item), outcome log(1 + sales), T = on promotion. Settings as Chapter 4:
#          warm-up 10,000 events; scored only if 0.1 <= online propensity <= 0.9; propensity clipped to [0.01, 0.99];
#          ridge 1; outcome models refreshed every 500 events; AdaGrad logistic propensity (learning rate 0.1);
#          online standardisation. Store-clustered SE from the saved scores.
#   E1d-F  Chapter 4's batch AIPW code (script 05's copy): 5 random row folds (seed 42); linear = standardised logistic +
#          ridge (alpha 1); boosted = sklearn HistGradientBoosting, default settings; propensity clipped to [0.01, 0.99];
#          scores averaged over the events that E2-F scored. (The boosted fits are the same as script 05's; their rows are
#          copied block by block to save memory, which does not change any number.)
#   HF3    |E2-F - E1d-F (boosted)| <= 0.01 on the log scale (as H2).
#   COVARIATES (fixed in the plan): store type and cluster dummies; item family dummies; day-of-week dummies (Monday
#          dropped); national, regional and local holiday flags for the store (definition as script 15); the oil price,
#          forward-filled over missing days; the product's and the store's past mean of sales and the product's past
#          promotion share, past-only in stream order from 1 Oct 2016 (as Chapter 4: all earlier events of the stream,
#          with the Oct-Dec 2016 history rows of script 14 before the panel). Daily store transactions are NOT used.
#
# FOLDER (put this file here):  C:\Users\info\Desktop\favorita-grocery-sales-forecasting\
# OPTIONAL (identity check only): C:\Users\info\Desktop\CCPE correction\ccpe_twonode_v1.py
# RUN (Anaconda Prompt):
#     cd "C:\Users\info\Desktop\favorita-grocery-sales-forecasting"
#     python ch6_16_favorita_stream_v1.py            everything (needs more memory), or better in two parts, IN THIS ORDER:
#     python ch6_16_favorita_stream_v1.py stream     E2-F
#     python ch6_16_favorita_stream_v1.py batch      E1d-F on E2-F's scored events, HF3
# INPUTS (this folder, from script 14): fav_f6.parquet, fav_f6_history.parquet, fav_14_meta.json; holidays_events.csv
#     and oil.csv (this folder or a subfolder)
# OUTPUTS (this folder): ch6_16_stream.parquet (per event: scored flag, online propensity, score), ch6_16_trajectory.csv,
#     ch6_16_results[_<part>].json, ch6_16_log[_<part>].txt  <-- send me the log(s)
# CHECK VALUES: script 14 said GO; F6 rows = script 14's count; copy = original estimator on the first 200,000 events
#     (if ccpe_twonode_v1.py is found); mean of saved scores = running estimate.
# MEMORY: for F6 (3,125,790 events) about 2-3.5 GB (tested at 5.9 million synthetic events: stream part 3.7 GB). Close other programs.
# Expected run time: about 10-20 minutes in total for F6 (tested on synthetic data: 38,000 events per second in the stream part;
#     batch part about 1 min for the linear and about 5 min for the boosted learner per 3 million events on 2 CPUs).
# ---------------------------------------------------------------
import os, sys, json, time, platform, gc
import numpy as np
import pandas as pd
import sklearn

VERSION = "ch6_16_favorita_stream_v1.py"
FOLDER = r"C:\Users\info\Desktop\favorita-grocery-sales-forecasting"
CCPE = r"C:\Users\info\Desktop\CCPE correction"
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]; CCPE = os.environ.get("CH6_TEST_CCPE", CCPE)
os.chdir(FOLDER)
PART = sys.argv[1].lower() if len(sys.argv) > 1 else "all"
if PART not in ("all", "stream", "batch"):
    sys.exit("Use:  python ch6_16_favorita_stream_v1.py   (or 'stream', then 'batch')")
SUFFIX = "" if PART == "all" else f"_{PART}"
DELTA = 0.01
WARMUP = 10_000; CLIP = 0.01; OVERLAP = 0.10; RIDGE = 1.0; REFRESH = 500; SEED = 42
TRAJ_EVERY = 100_000
SEL_START, PAN_START = pd.Timestamp("2016-10-01"), pd.Timestamp("2017-01-01"); OFF = (PAN_START - SEL_START).days
HOL_TYPES = ("Holiday", "Transfer", "Additional", "Bridge")

LOG = open(f"ch6_16_log{SUFFIX}.txt", "w", encoding="utf-8")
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
def mem_gb():
    try:
        import psutil; m = psutil.Process().memory_info(); return round(getattr(m, "peak_wset", m.rss) / 1e9, 2)
    except Exception:
        return None
RES = {"script": VERSION, "part": PART, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__,
                   "numpy": np.__version__, "sklearn": sklearn.__version__, "cpus": os.cpu_count()},
       "settings": {"warmup": WARMUP, "clip": CLIP, "overlap": OVERLAP, "ridge": RIDGE, "refresh": REFRESH, "delta": DELTA}}
say(f"{VERSION}   started {RES['started']}   part: {PART}")
T0 = time.time()

# =============================================================================
# CausalStream (script 05's recording copy of ccpe_twonode_v1.CausalStreamState, unchanged)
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

# =============================================================================
section("1. LOAD F6 IN STREAM ORDER (date, store, item) AND BUILD THE COVARIATES")
META = json.load(open("fav_14_meta.json", encoding="utf-8"))
if not META.get("go"):
    say("  Script 14 ended with NO-GO: the pre-registration stops the replication here."); LOG.close(); sys.exit(0)
F = pd.read_parquet("fav_f6.parquet", columns=["day", "store", "item", "sales", "promo", "family", "type", "cluster", "city", "state"])
N = len(F); check("F6 rows = script 14's count", N, int(META["panel"]["rows"]))
for c in ("family", "type", "city", "state"): F[c] = F[c].astype("category")     # memory
F = F.sort_values(["day", "store", "item"], kind="stable").reset_index(drop=True)
F["order"] = np.arange(N, dtype=np.int64)
H = pd.read_parquet("fav_f6_history.parquet", columns=["day", "store", "item", "sales", "promo"])
def find(name):
    for root, dirs, files in os.walk("."):
        if root.count(os.sep) > 2: dirs[:] = []; continue
        if name in files: return os.path.join(root, name)
    return None
store = F["store"].to_numpy(); sid, scode = np.unique(store, return_inverse=True); G = len(sid)
Yu = F["sales"].to_numpy(np.float64); Yl = np.log1p(np.maximum(Yu, 0.0)); T = F["promo"].to_numpy().astype(int)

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
X, NAMES, OIL_MISS, NAN_SHARE = build_X(np.float32 if PART == "batch" else np.float64)   # the batch part keeps X as float32 (memory)
say(f"  {N:,} events; {X.shape[1]} covariates: " + ", ".join(NAMES))
say(f"  oil price: {OIL_MISS} calendar days without a price (forward-filled); events with no past value for a product or store mean: {100 * NAN_SHARE:.3f}%")
say(f"  treated share {100 * T.mean():.2f}%; stores {G}; first event {PAN_START + pd.Timedelta(days=int(F['day'].iloc[0]))}")
RES["data"] = {"events": int(N), "covariates": NAMES, "treated_share": float(T.mean()), "stores": int(G), "oil_days_filled": OIL_MISS}

def cr1_mean(psi_sub, scode_sub):
    n = len(psi_sub); m = float(psi_sub.mean())
    s_g = np.bincount(scode_sub, weights=(psi_sub - m) / n, minlength=G)
    return m, float(np.sqrt(G / (G - 1) * np.sum(s_g ** 2)))
def fmt(lbl, t, se):
    lo, hi = t - 1.96 * se, t + 1.96 * se
    say(f"  {lbl:52s} {t:+.4f} (SE {se:.4f}) [{lo:+.4f}, {hi:+.4f}] = {pct(t):+.2f}% [{pct(lo):+.2f}, {pct(hi):+.2f}]")
    return {"tau": float(t), "se": float(se), "ci": [float(lo), float(hi)], "pct": float(pct(t)), "pct_ci": [float(pct(lo)), float(pct(hi))]}

# =============================================================================
# 2. STREAM PART
# =============================================================================
if PART in ("all", "stream"):
    section("2a. IDENTITY CHECK: recording copy vs Chapter 4's original estimator (first 200,000 events)")
    sys.path.insert(0, CCPE)
    try:
        from ccpe_twonode_v1 import Pair
        n0 = min(200_000, N); o = Pair(X.shape[1]); c = CausalStreamRec(X.shape[1], n0)
        for i in range(n0):
            o.update(X[i], T[i], Yu[i]); c.update(X[i], int(T[i]), float(Yl[i]))
        ro = o.result()
        say(f"  original: log {ro['log1p_sales']['ate']:+.6f}; copy: log {c.result()['ate']:+.6f}")
        check("copy = original (log), |difference|", float(abs(ro["log1p_sales"]["ate"] - c.result()["ate"])), 0.0, tol=1e-12)
        check("copy = original: scored events", c.result()["events_scored"], ro["log1p_sales"]["events_scored"])
        del o, c
    except ImportError:
        say(f"  ccpe_twonode_v1.py not found in {CCPE}: identity check skipped (the copy is unchanged code)")

    section("2b. E2-F: CAUSALSTREAM ON F6 (on promotion, log(1 + sales))")
    est = CausalStreamRec(X.shape[1], N); traj = []; t1 = time.perf_counter()
    for i in range(N):
        est.update(X[i], int(T[i]), float(Yl[i]))
        if (i + 1) % TRAJ_EVERY == 0 or i + 1 == N:
            r = est.result(); traj.append({"events": i + 1, "log_ate": r["ate"], "log_se": r["se"], "scored": r["events_scored"]})
            if (i + 1) % 500_000 == 0 or i + 1 == N:
                say(f"  {i + 1:,}/{N:,}  log {r['ate']:+.4f}  scored {r['events_scored']:,}  ({time.perf_counter() - t1:.0f} s)")
    sec = time.perf_counter() - t1
    scored = ~np.isnan(est.psi); r = est.result(); m_, se_cl = cr1_mean(est.psi[scored], scode[scored])
    R = {"events": int(N), "seconds": round(sec, 1), "events_per_sec": round(N / sec, 1), "n_scored": int(scored.sum()),
         "share_scored": float(scored.mean()), "ate": r["ate"], "se_streaming": r["se"], "se_store_clustered": se_cl}
    R["summary"] = fmt("E2-F, log scale, store-clustered SE", r["ate"], se_cl)
    say(f"  {'':52s} streaming (Welford) SE {r['se']:.4f}; clustering multiplies it by {se_cl / r['se']:.2f}")
    say(f"  scored {R['n_scored']:,} of {N:,} events ({100 * R['share_scored']:.1f}%); {N / sec:,.0f} events/s; {sec / 60:.1f} min")
    check("mean of saved scores = running estimate", abs(m_ - r["ate"]), 0.0, tol=1e-9)
    pr_ = est.pr
    say(f"  online propensity: < 0.1 {100 * (pr_ < 0.1).mean():.1f}%, in [0.1, 0.9] {100 * ((pr_ >= 0.1) & (pr_ <= 0.9)).mean():.1f}%, > 0.9 {100 * (pr_ > 0.9).mean():.1f}%")
    pd.DataFrame({"order": F["order"].to_numpy(), "scored": scored, "pr_online": est.pr, "psi_log": est.psi.astype(np.float32)}).to_parquet(
        "ch6_16_stream.parquet", index=False)
    pd.DataFrame(traj).to_csv("ch6_16_trajectory.csv", index=False)
    say("  saved ch6_16_stream.parquet and ch6_16_trajectory.csv")
    RES["E2F"] = R; del est; gc.collect()

# =============================================================================
# 3. BATCH PART: E1d-F on E2-F's scored events, HF3
# =============================================================================
if PART in ("all", "batch"):
    section("3. E1d-F: BATCH AIPW (Chapter 4 code) ON E2-F's SCORED EVENTS")
    if not os.path.exists("ch6_16_stream.parquet"):
        sys.exit("ch6_16_stream.parquet not found: run  python ch6_16_favorita_stream_v1.py stream  first.")
    st = pd.read_parquet("ch6_16_stream.parquet")
    check("stream file aligned with F6 in stream order", bool((st["order"].to_numpy() == F["order"].to_numpy()).all()), True)
    keep = st["scored"].to_numpy(); psi_s = st["psi_log"].to_numpy(dtype=np.float64); del st; gc.collect()
    e2, e2se = cr1_mean(psi_s[keep], scode[keep])
    say(f"  E2-F (from the stream file): {e2:+.4f} (store-clustered SE {e2se:.4f}), {keep.sum():,} scored events")
    if X.dtype != np.float32: X = X.astype(np.float32); gc.collect()
    say(f"  covariate matrix {X.shape[0]:,} x {X.shape[1]} (float32, {X.nbytes / 1e9:.2f} GB)")
    del F, H; gc.collect()
    def rows64(idx, chunk=500_000):
        out = np.empty((len(idx), X.shape[1]), dtype=np.float64)
        for a_ in range(0, len(idx), chunk): out[a_:a_ + chunk] = X[idx[a_:a_ + chunk]]
        return out
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    BATCH = {}
    for kind in ("linear", "boosted"):
        t1 = time.time(); pi = np.zeros(N); mu0 = np.zeros(N); mu1 = np.zeros(N)
        for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X), 1):   # Chapter 4 batch_aipw
            if kind == "boosted":                            # same fits as script 05, built row block by row block (memory)
                Ttr, Ytr = T[tr], Yl[tr]; c0 = Ttr == 0
                def pred(model, proba):
                    out = np.empty(len(te))
                    for a_ in range(0, len(te), 500_000):
                        Z = rows64(te[a_:a_ + 500_000]); out[a_:a_ + 500_000] = model.predict_proba(Z)[:, 1] if proba else model.predict(Z)
                    return out
                Xtr = rows64(tr); pm = HistGradientBoostingClassifier(random_state=SEED).fit(Xtr, Ttr); del Xtr; gc.collect()
                pi[te] = pred(pm, True); del pm; gc.collect()
                Xa = rows64(tr[c0]); m0 = HistGradientBoostingRegressor(random_state=SEED).fit(Xa, Ytr[c0]); del Xa; gc.collect()
                mu0[te] = pred(m0, False); del m0; gc.collect()
                Xa = rows64(tr[~c0]); m1 = HistGradientBoostingRegressor(random_state=SEED).fit(Xa, Ytr[~c0]); del Xa; gc.collect()
                mu1[te] = pred(m1, False); del m1; gc.collect()
                say(f"  [{kind}] fold {k}/5  {time.time() - t1:.0f} s; memory {mem_gb()} GB")
                continue
            Xtr, Xte = rows64(tr), rows64(te)
            if kind == "linear":
                sc_ = StandardScaler(copy=False).fit(Xtr); Xtr = sc_.transform(Xtr); Xte = sc_.transform(Xte)
                pm = LogisticRegression(max_iter=2000); m0 = Ridge(alpha=RIDGE); m1 = Ridge(alpha=RIDGE)
            else:
                pm = HistGradientBoostingClassifier(random_state=SEED)
                m0 = HistGradientBoostingRegressor(random_state=SEED); m1 = HistGradientBoostingRegressor(random_state=SEED)
            Ttr, Ytr = T[tr], Yl[tr]
            pm.fit(Xtr, Ttr); pi[te] = pm.predict_proba(Xte)[:, 1]; del pm; gc.collect()
            c0 = Ttr == 0
            m0.fit(Xtr[c0], Ytr[c0]); mu0[te] = m0.predict(Xte); del m0; gc.collect()
            m1.fit(Xtr[~c0], Ytr[~c0]); mu1[te] = m1.predict(Xte); del m1, Xtr, Xte; gc.collect()
            say(f"  [{kind}] fold {k}/5  {time.time() - t1:.0f} s; memory {mem_gb()} GB")
        pic = np.clip(pi, CLIP, 1 - CLIP)
        psi = T * (Yl - mu1) / pic - (1 - T) * (Yl - mu0) / (1 - pic) + mu1 - mu0
        m, se = cr1_mean(psi[keep], scode[keep])
        own = (pi >= OVERLAP) & (pi <= 1 - OVERLAP); m2, se2 = cr1_mean(psi[own], scode[own]) if own.sum() > 1 else (float("nan"), float("nan"))
        BATCH[kind] = {"on_E2_rows": fmt(f"E1d-F batch {kind}, on E2-F's scored events", m, se),
                       "own_overlap": fmt(f"(info) batch {kind}, its own overlap events", m2, se2),
                       "own_overlap_rows": int(own.sum()), "share_outside_clip": float(((pi < CLIP) | (pi > 1 - CLIP)).mean()),
                       "minutes": round((time.time() - t1) / 60, 1)}
        say(f"  [{kind}] own overlap events {own.sum():,}; propensity outside clip {100 * BATCH[kind]['share_outside_clip']:.2f}%; {BATCH[kind]['minutes']} min")
    RES["E1dF"] = BATCH; RES["E2F_from_file"] = {"tau": e2, "se_store_clustered": e2se, "n_scored": int(keep.sum())}

    section("4. PRE-REGISTERED DECISION (HF3) AND DESCRIPTIVES")
    b = BATCH["boosted"]["on_E2_rows"]; gap = e2 - b["tau"]
    HF3 = abs(gap) <= DELTA
    say(f"  HF3 (streaming = batch): {'SUPPORTED' if HF3 else 'NOT SUPPORTED'}")
    say(f"      E2-F {e2:+.4f} - E1d-F (boosted) {b['tau']:+.4f} = {gap:+.4f}; |gap| {abs(gap):.4f} vs delta {DELTA}")
    say(f"  (descriptive) E2-F - E1d-F (linear) = {e2 - BATCH['linear']['on_E2_rows']['tau']:+.4f}; direction: E2-F {'positive' if e2 > 0 else 'negative'}, "
        f"E1d-F boosted {'positive' if b['tau'] > 0 else 'negative'}, linear {'positive' if BATCH['linear']['on_E2_rows']['tau'] > 0 else 'negative'}; "
        f"store-clustered 95% CIs: E2-F [{e2 - 1.96 * e2se:+.4f}, {e2 + 1.96 * e2se:+.4f}], boosted [{b['ci'][0]:+.4f}, {b['ci'][1]:+.4f}]")
    RES["decisions"] = {"HF3": bool(HF3)}; RES["HF3_gap"] = gap

section("SAVE")
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
RES.update({"checks": CHECKS, "minutes": round((time.time() - T0) / 60, 1), "peak_memory_gb": mem_gb(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
json.dump(clean(RES), open(f"ch6_16_results{SUFFIX}.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min; peak memory {RES['peak_memory_gb']} GB.")
say(f"Saved ch6_16_results{SUFFIX}.json and ch6_16_log{SUFFIX}.txt. Send the log back.")
LOG.close()