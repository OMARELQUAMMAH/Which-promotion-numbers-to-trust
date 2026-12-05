# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 16:45:05 2026

@author: info
"""

# ch6_15_favorita_concentration_v1.py   (version 1, 21 Nov 2026)
# ---------------------------------------------------------------
# Chapter 6 external replication on Favorita, script 15: concentration of promotion effects and its persistence.
# Pre-registration: claude/ch6-favorita-prereg.md, section 5 (HF1, HF2, null calibration). Run ONLY after:
#   (1) script 14 ended with GO, and (2) Omar has approved the plan.
#
#   Estimator (as in the targeting test, Section 6.8): within each half of the panel (P1 = 1 Jan-30 Apr 2017,
#     P2 = 1 May-15 Aug 2017), Y = log(1 + sales) and T (on promotion) are demeaned by product, store and date
#     (alternating projections, tolerance 1e-8); the store's holiday flags are partialled out; product p's slope is
#     tau_p = sum(r_T r_Y) / sum(r_T^2) over its rows.
#   Holiday flags (fixed here, before any effect is seen): a day is a national / regional / local holiday for a store
#     if holidays_events.csv has a row for that date with type Holiday, Transfer, Additional or Bridge, transferred =
#     False, and locale National / Regional with locale_name = the store's state / Local with locale_name = the store's
#     city. ("Event" and "Work Day" rows are not holidays.) National flags are absorbed by the date effects.
#   Ranked products: at least 30 promoted and 30 non-promoted rows in BOTH halves. They are ranked by their P1 slope;
#     the high tier is the top 10% (rounded up).
#   HF1: in P2, the high tier's pooled slope minus the rest's > 0, two-way (store and product) clustered 95% CI
#     excluding 0, and above the one-sided 95% point of 1,000 random tiers of the same size (p < 0.05).
#   HF2: Spearman(P1 slopes, P2 slopes) > 0 with product-permutation p < 0.05 (2,000 permutations), and above its value
#     on all 20 null datasets.
#   Null calibration: the whole test on 20 null datasets (sales shuffled within product, seeds 42-51; drawn with
#     replacement within product, seeds 1-10). On a null dataset HF2 counts as "supported" if rho > 0 and p < 0.05.
#     A hypothesis supported on the real data but also on more than 2 of the 20 null datasets is reported as not robust.
#
# FOLDER (put this file here):  C:\Users\info\Desktop\favorita-grocery-sales-forecasting\
# RUN (Anaconda Prompt):
#     cd "C:\Users\info\Desktop\favorita-grocery-sales-forecasting"
#     python ch6_15_favorita_concentration_v1.py
# INPUT (this folder, from script 14): fav_f6.parquet, fav_14_meta.json, holidays_events.csv (or a subfolder)
# OUTPUTS (this folder): ch6_15_products.csv, ch6_15_null.csv, ch6_15_results.json, ch6_15_log.txt  <-- send me the log
# CHECK VALUES: script 14 said GO; F6 rows = script 14's count; the fixed-effect demeaning converges in each half;
#     the product slopes add up to the pooled fixed-effect slope in each half (Proposition 6.2); the null datasets keep
#     each product's sales (shuffle: same total per product).
# Expected run time: about 2-5 minutes for F6 (3,125,790 rows; tested: 0.9 min on a 5.9-million-row synthetic panel with
#     known effects, which the script recovered); memory about 1-2 GB.
# ---------------------------------------------------------------
import os, sys, json, time, platform, gc, math
import numpy as np
import pandas as pd
from scipy import stats

VERSION = "ch6_15_favorita_concentration_v1.py"
FOLDER = r"C:\Users\info\Desktop\favorita-grocery-sales-forecasting"
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]
os.chdir(FOLDER)
SEED = 42; MIN_ARM = 30; TOP = 0.10; N_TIER = 1000; N_PERM = 2000
FE_TOL, FE_MAXIT, FE_CHUNK = 1e-8, 2000, 5
NULL_SETS = [("shuffle", s) for s in range(42, 52)] + [("draw", s) for s in range(1, 11)]
if os.environ.get("CH6_TEST_NNULL"): NULL_SETS = NULL_SETS[:int(os.environ["CH6_TEST_NNULL"])]
ROBUST_MAX = 2
HOL_TYPES = ("Holiday", "Transfer", "Additional", "Bridge")
PAN_START = pd.Timestamp("2017-01-01")

LOG = open("ch6_15_log.txt", "w", encoding="utf-8")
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
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__}}
say(f"{VERSION}   started {RES['started']}")
T0 = time.time()

# =============================================================================
section("1. LOAD F6 (script 14) AND THE STORE HOLIDAY FLAGS")
META = json.load(open("fav_14_meta.json", encoding="utf-8"))
if not META.get("go"):
    say("  Script 14 ended with NO-GO: the pre-registration stops the replication here."); LOG.close(); sys.exit(0)
F = pd.read_parquet("fav_f6.parquet", columns=["day", "store", "item", "sales", "promo", "filled", "city", "state", "half"])
N = len(F); check("F6 rows = script 14's count", N, int(META["panel"]["rows"]))
def find(name):
    for root, dirs, files in os.walk("."):
        if root.count(os.sep) > 2: dirs[:] = []; continue
        if name in files: return os.path.join(root, name)
    return None
hol = pd.read_csv(find("holidays_events.csv"))
hol = hol.loc[hol["type"].isin(HOL_TYPES) & ~hol["transferred"].astype(str).str.lower().eq("true")].copy()
hol["d"] = (pd.to_datetime(hol["date"]) - PAN_START).dt.days
nd = int(F["day"].max()) + 1; hol = hol.loc[(hol["d"] >= 0) & (hol["d"] < nd)]
def flag(locale, col):
    codes, lev = pd.factorize(F[col]) if col else (np.zeros(N, int), pd.Index(["all"]))
    M = np.zeros((nd, len(lev)), np.float64); h = hol.loc[hol["locale"] == locale]
    for d_, nm in zip(h["d"], h["locale_name"]):
        if col is None: M[d_, 0] = 1
        elif nm in lev: M[d_, lev.get_loc(nm)] = 1
    return M[F["day"].to_numpy(), codes]
HOL = np.column_stack([flag("National", None), flag("Regional", "state"), flag("Local", "city")])
for j, nm in enumerate(("national", "regional", "local")):
    say(f"  {nm} holiday flag: {100 * HOL[:, j].mean():.2f}% of rows")
Yu = F["sales"].to_numpy(np.float64); Y = np.log1p(np.maximum(Yu, 0.0)); T = F["promo"].to_numpy().astype(np.float64)
pid, pcode = np.unique(F["item"].to_numpy(), return_inverse=True); P = len(pid)
sid, scode = np.unique(F["store"].to_numpy(), return_inverse=True); G = len(sid)
spcode = pd.factorize(scode.astype(np.int64) * P + pcode)[0]
DAY = F["day"].to_numpy().astype(np.int64); HALF = F["half"].to_numpy()
RES["data"] = {"rows": int(N), "products": int(P), "stores": int(G), "holiday_share": [float(HOL[:, j].mean()) for j in range(3)]}
say(f"  rows {N:,}; products {P:,}; stores {G}; P1 rows {int((HALF == 1).sum()):,}; P2 rows {int((HALF == 2).sum()):,}")
POS = np.argsort(pcode, kind="stable")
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

# =============================================================================
section("2. FIXED-EFFECT RESIDUALS WITHIN EACH HALF")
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
PREP = {}
for h in (1, 2):
    t1 = time.time(); idx = np.flatnonzero(HALF == h)
    facs = [pcode[idx], scode[idx], DAY[idx] - DAY[idx].min()]
    D, its = demean(np.column_stack([T[idx], HOL[idx]]), facs)
    Xd = D[:, 1:]; keep = Xd.std(0) > 1e-10; Xd = Xd[:, keep]
    Q = np.linalg.qr(Xd)[0] if Xd.shape[1] else None
    rT = D[:, 0] - (Q @ (Q.T @ D[:, 0]) if Q is not None else 0.0)
    pc = pcode[idx]
    n_ = np.bincount(pc, None, P); nt = np.bincount(pc, T[idx], P)
    PREP[h] = {"idx": idx, "facs": facs, "Q": Q, "rT": rT, "pc": pc, "SXX": np.bincount(pc, rT * rT, P), "n": n_, "n_t": nt}
    check(f"P{h}: fixed-effect demeaning of T and the holiday flags converged (iterations < {FE_MAXIT})", int(its < FE_MAXIT), 1)
    say(f"  P{h}: rows {len(idx):,}; holiday flags kept after the fixed effects: {int(keep.sum())} of 3; {time.time() - t1:.0f} s")
    del D, Xd; gc.collect()
def resid_Y(h, Ycols):
    pr = PREP[h]; DY, its = demean(Ycols, pr["facs"])
    if pr["Q"] is not None: DY = DY - pr["Q"] @ (pr["Q"].T @ DY)
    return DY, its
ELIG = {h: (PREP[h]["n_t"] >= MIN_ARM) & ((PREP[h]["n"] - PREP[h]["n_t"]) >= MIN_ARM) for h in (1, 2)}
RANKED = np.flatnonzero(ELIG[1] & ELIG[2]); NR_ = len(RANKED); K = int(math.ceil(TOP * NR_))
say(f"  products with >= {MIN_ARM} promoted and >= {MIN_ARM} non-promoted rows: P1 {int(ELIG[1].sum()):,}; P2 {int(ELIG[2].sum()):,}; "
    f"both (ranked) {NR_:,}; high tier = top 10% = {K} products")
RES["ranked"] = {"P1": int(ELIG[1].sum()), "P2": int(ELIG[2].sum()), "both": int(NR_), "k": K}

# =============================================================================
# 3. THE TEST (one function, used on the real data and on every null dataset)
# =============================================================================
def cr1(code, infl, sel):
    s_g = np.bincount(code[sel], weights=infl[sel]); used = int(np.count_nonzero(np.bincount(code[sel])))
    return used / (used - 1) * float(np.sum(s_g ** 2))
def ses(rows, infl):
    """store-clustered and two-way (store and product) clustered SEs of a statistic with row influence infl on rows"""
    sel = np.ones(len(rows), bool); sc, pc, spc = scode[rows], pcode[rows], spcode[rows]
    vs, vp, vsp = cr1(sc, infl, sel), cr1(pc, infl, sel), cr1(spc, infl, sel)
    return float(np.sqrt(vs)), float(np.sqrt(max(vs + vp - vsp, vs, vp)))
RNG_T = np.random.default_rng([SEED, 15]); TIERS = np.zeros((N_TIER, NR_))
for b in range(N_TIER): TIERS[b, RNG_T.choice(NR_, K, replace=False)] = 1.0
RNG_P = np.random.default_rng([SEED, 16]); PERMS = np.argsort(RNG_P.random((N_PERM, NR_)), axis=1)
def pct(t): return 100 * (math.exp(t) - 1)
def run_test(ry1, ry2, full=False):
    """ry1, ry2: residualised outcome on the P1 and P2 rows. Returns the HF1/HF2 statistics (and descriptives if full)."""
    sxy = {1: np.bincount(PREP[1]["pc"], PREP[1]["rT"] * ry1, P), 2: np.bincount(PREP[2]["pc"], PREP[2]["rT"] * ry2, P)}
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = {h: np.where(PREP[h]["SXX"] > 1e-12, sxy[h] / PREP[h]["SXX"], np.nan) for h in (1, 2)}
    t1r, t2r = tau[1][RANKED], tau[2][RANKED]
    order = RANKED[np.lexsort((pid[RANKED], -t1r))]          # by P1 slope, largest first (ties by item number)
    HI = np.zeros(P, bool); HI[order[:K]] = True; RE = np.zeros(P, bool); RE[order[K:]] = True
    def pooled(h, m): return float(sxy[h][m].sum() / PREP[h]["SXX"][m].sum())
    tH2, tR2 = pooled(2, HI), pooled(2, RE); delta = tH2 - tR2
    # two-way clustered CI of the P2 gap (row influence of the two pooled slopes)
    pr = PREP[2]; inH, inR = HI[pr["pc"]], RE[pr["pc"]]; m_ = inH | inR; rows = pr["idx"][m_]
    infl = np.where(inH, pr["rT"] * (ry2 - tH2 * pr["rT"]) / pr["SXX"][HI].sum(), -pr["rT"] * (ry2 - tR2 * pr["rT"]) / pr["SXX"][RE].sum())[m_]
    se_s, se_2 = ses(rows, infl)
    # 1,000 random tiers of the same size (same sets on every dataset)
    s2, c2 = sxy[2][RANKED], PREP[2]["SXX"][RANKED]; sH, cH = TIERS @ s2, TIERS @ c2
    dB = sH / cH - (s2.sum() - sH) / (c2.sum() - cH); q95 = float(np.percentile(dB, 95)); p1 = float((1 + (dB >= delta).sum()) / (1 + N_TIER))
    # Spearman and its product permutation
    r1, r2 = stats.rankdata(t1r), stats.rankdata(t2r); r1c = (r1 - r1.mean()) / r1.std(); r2c = (r2 - r2.mean()) / r2.std()
    rho = float((r1c * r2c).mean()); rhoB = (r2c[PERMS] * r1c).mean(1); p2 = float((1 + (rhoB >= rho).sum()) / (1 + N_PERM))
    out = {"delta": delta, "tau_high_P2": tH2, "tau_rest_P2": tR2, "se_store": se_s, "se_twoway": se_2,
           "ci_twoway": [delta - 1.96 * se_2, delta + 1.96 * se_2], "random_q95": q95, "p_tier": p1, "rho": rho, "p_rho": p2}
    out["HF1"] = bool(delta > 0 and out["ci_twoway"][0] > 0 and delta > q95 and p1 < 0.05)
    out["HF2_base"] = bool(rho > 0 and p2 < 0.05)
    if full:
        out["tau"] = tau; out["HI"] = HI; out["RE"] = RE; out["sxy"] = sxy
        out["tau_high_P1"], out["tau_rest_P1"] = pooled(1, HI), pooled(1, RE)
        out["tau_all_P1"], out["tau_all_P2"] = pooled(1, HI | RE), pooled(2, HI | RE)
        for nm, m in (("high", HI), ("rest", RE)):                 # descriptive: two-way SE of each P2 tier slope
            rr = m[pr["pc"]]; t_ = pooled(2, m); inf_ = (pr["rT"] * (ry2 - t_ * pr["rT"]) / pr["SXX"][m].sum())[rr]
            out[f"se2_{nm}_P2"] = ses(pr["idx"][rr], inf_)[1]
    return out

# =============================================================================
section("3. REAL DATA")
t1 = time.time()
R1, its1 = resid_Y(1, Y[PREP[1]["idx"]][:, None]); R2, its2 = resid_Y(2, Y[PREP[2]["idx"]][:, None])
check("outcome demeaning converged in both halves", int(max(its1, its2) < FE_MAXIT), 1)
REAL = run_test(R1[:, 0], R2[:, 0], full=True)
for h in (1, 2):                                            # Proposition 6.2: product slopes add up to the pooled slope
    sx, w = REAL["sxy"][h], PREP[h]["SXX"]; ok = w > 1e-12; pooled_all = sx.sum() / w.sum()
    check(f"P{h}: product slopes add up to the pooled fixed-effect slope (Proposition 6.2; |difference|)",
          float(abs(pooled_all - (w[ok] / w.sum() * REAL["tau"][h][ok]).sum())), 0.0, tol=1e-10)
    say(f"  P{h}: pooled fixed-effect slope (all products) {pooled_all:+.4f} = {pct(pooled_all):+.2f}%")
say(f"  ({time.time() - t1:.0f} s)")
t1r, t2r = REAL["tau"][1][RANKED], REAL["tau"][2][RANKED]
section("3a. DESCRIPTIVE: PRODUCT EFFECTS AND TIERS (ranked products)")
DESC = {}
for h, tt in ((1, t1r), (2, t2r)):
    q = np.percentile(tt, [5, 25, 50, 75, 95])
    DESC[f"P{h}"] = {"quantiles_5_25_50_75_95": [float(v) for v in q], "share_positive": float((tt > 0).mean()), "mean": float(tt.mean())}
    say(f"  P{h} product slopes: P5 {q[0]:+.4f}, P25 {q[1]:+.4f}, median {q[2]:+.4f}, P75 {q[3]:+.4f}, P95 {q[4]:+.4f}; "
        f"share positive {100 * (tt > 0).mean():.1f}%; mean {tt.mean():+.4f}")
for nm in ("high", "rest", "all"):
    a, b = REAL[f"tau_{nm}_P1"], REAL[f"tau_{nm}_P2"]
    say(f"  {nm:4s} tier pooled slope: P1 (in sample) {a:+.4f} = {pct(a):+.2f}% | P2 (out of sample) {b:+.4f} = {pct(b):+.2f}%"
        + (f" (two-way SE {REAL[f'se2_{nm}_P2']:.4f})" if nm != "all" else ""))
    DESC[f"tier_{nm}"] = {"P1": a, "P2": b, "P1_pct": pct(a), "P2_pct": pct(b)}
for h in (1, 2):
    pr = PREP[h]; rr = np.isin(pr["pc"], RANKED); ii = pr["idx"][rr]
    cell = pd.DataFrame({"p": pcode[ii], "d": DAY[ii], "t": T[ii]}).groupby(["p", "d"])["t"].agg(["min", "max"])
    mixed = float(((cell["min"] == 0) & (cell["max"] == 1)).mean()); anyp = float((cell["max"] == 1).mean())
    DESC[f"P{h}_item_day"] = {"cells": int(len(cell)), "any_promoted": anyp, "mixed": mixed}
    say(f"  P{h} item-date cells of ranked products: {len(cell):,}; some store promoting {100 * anyp:.1f}%; some stores promoting and others not "
        f"{100 * mixed:.1f}% ({100 * mixed / anyp if anyp else float('nan'):.1f}% of the cells with a promotion)")
RES["descriptive"] = DESC

# =============================================================================
section(f"4. NULL CALIBRATION: the same test on {len(NULL_SETS)} null datasets (true effect 0 for every product)")
NULLROWS = []; t1 = time.time(); its_max = 0
for c0 in range(0, len(NULL_SETS), FE_CHUNK):
    sets = NULL_SETS[c0:c0 + FE_CHUNK]
    YN = np.column_stack([np.log1p(np.maximum(null_sales(Yu, kind, sd), 0.0)) for kind, sd in sets])
    if c0 == 0:
        v = null_sales(Yu, *NULL_SETS[0]); dd = np.abs(np.bincount(pcode, v, P) - np.bincount(pcode, Yu, P)).max()
        check("null dataset 1 (shuffle): each product's total sales unchanged (largest |difference|)", round(float(dd), 6), 0.0, tol=1e-6); del v
    N1, i1 = resid_Y(1, YN[PREP[1]["idx"]]); N2, i2 = resid_Y(2, YN[PREP[2]["idx"]]); its_max = max(its_max, i1, i2)
    for j, (kind, sd) in enumerate(sets):
        o = run_test(N1[:, j], N2[:, j])
        NULLROWS.append({"null": kind, "seed": sd, **{k_: v_ for k_, v_ in o.items() if k_ != "ci_twoway"},
                         "ci_lo": o["ci_twoway"][0], "ci_hi": o["ci_twoway"][1]})
        say(f"  {kind:7s} seed {sd:2d}: P2 gap {o['delta']:+.4f} [two-way {o['ci_twoway'][0]:+.4f}, {o['ci_twoway'][1]:+.4f}] | random 95% {o['random_q95']:+.4f} "
            f"| p {o['p_tier']:.3f} | Spearman {o['rho']:+.3f} (p {o['p_rho']:.3f}) | HF1 {'yes' if o['HF1'] else 'no '} | HF2 {'yes' if o['HF2_base'] else 'no '}")
    del YN, N1, N2; gc.collect()
check(f"null calibration: fixed-effect demeaning converged (iterations < {FE_MAXIT})", int(its_max < FE_MAXIT), 1)
NR = pd.DataFrame(NULLROWS); NR.to_csv("ch6_15_null.csv", index=False)
say(f"  ({time.time() - t1:.0f} s; memory {mem_gb()} GB)")

# =============================================================================
section("5. PRE-REGISTERED DECISIONS")
n1, n2 = int(NR["HF1"].sum()), int(NR["HF2_base"].sum()); rho_null_max = float(NR["rho"].max())
HF1 = REAL["HF1"]; HF2 = REAL["HF2_base"] and REAL["rho"] > rho_null_max
def lab(sup, nnull):
    if not sup: return "NOT SUPPORTED"
    return "SUPPORTED" if nnull <= ROBUST_MAX else "SUPPORTED but NOT ROBUST (null calibration)"
say(f"  HF1 (concentration persists): {lab(HF1, n1)}")
say(f"      P2 gap high - rest {REAL['delta']:+.4f} (high {REAL['tau_high_P2']:+.4f} = {pct(REAL['tau_high_P2']):+.2f}%, rest {REAL['tau_rest_P2']:+.4f} = "
    f"{pct(REAL['tau_rest_P2']):+.2f}%); two-way 95% CI [{REAL['ci_twoway'][0]:+.4f}, {REAL['ci_twoway'][1]:+.4f}] (store-clustered SE {REAL['se_store']:.4f}); "
    f"random tiers: 95% point {REAL['random_q95']:+.4f}, p = {REAL['p_tier']:.4f}; supported on {n1} of {len(NR)} null datasets")
say(f"  HF2 (product-level persistence): {lab(HF2, n2)}")
say(f"      Spearman(P1, P2) {REAL['rho']:+.4f}, permutation p = {REAL['p_rho']:.4f}; largest null value {rho_null_max:+.4f}; "
    f"rho > 0 and p < 0.05 on {n2} of {len(NR)} null datasets")
RES["decisions"] = {"HF1": {"supported": HF1, "null_supported": n1, "robust_if_supported": n1 <= ROBUST_MAX, "label": lab(HF1, n1)},
                    "HF2": {"supported": bool(HF2), "null_supported": n2, "rho_null_max": rho_null_max, "robust_if_supported": n2 <= ROBUST_MAX, "label": lab(HF2, n2)}}
RES["real"] = {k_: v_ for k_, v_ in REAL.items() if k_ not in ("tau", "HI", "RE", "sxy")}

PR = pd.DataFrame({"item": pid, "n_P1": PREP[1]["n"], "promoted_P1": PREP[1]["n_t"], "n_P2": PREP[2]["n"], "promoted_P2": PREP[2]["n_t"],
                   "tau_P1": REAL["tau"][1], "tau_P2": REAL["tau"][2], "ranked": np.isin(np.arange(P), RANKED),
                   "tier": np.where(REAL["HI"], "high", np.where(REAL["RE"], "rest", ""))})
PR.to_csv("ch6_15_products.csv", index=False)
RES.update({"null_calibration": NULLROWS, "checks": CHECKS, "minutes": round((time.time() - T0) / 60, 1), "peak_memory_gb": mem_gb(),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return clean(o.tolist())
    return o
json.dump(clean(RES), open("ch6_15_results.json", "w", encoding="utf-8"), indent=2)
say(f"\nChecks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min; "
    f"peak memory {RES['peak_memory_gb']} GB. Send ch6_15_log.txt back.")
LOG.close()