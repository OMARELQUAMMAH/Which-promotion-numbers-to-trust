# -*- coding: utf-8 -*-
"""
Created on Fri Oct 23 22:13:18 2026

@author: info
"""

# ch6_02_fe_resid_v1.py   (version 1, 23 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 02: exact removal of product, store and date fixed effects from the outcome,
# the treatments and the covariates (alternating projections, the method used by fixest::demean).
# NO HYPOTHESIS IS TESTED HERE. The only regressions are Chapter 3's weather diagnostic (A12),
# re-run as a check that this Python demeaning reproduces fixest.
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN (Anaconda Prompt):
#     cd "C:\Users\info\Desktop\PILLAR 3\chapter6"
#     python ch6_02_fe_resid_v1.py
#
# INPUT  (this folder): ch6_sample.parquet   (from ch6_01_harmonise_v1.py)
# OUTPUTS (this folder):
#     ch6_02_fe_residuals.parquet   one row per row of ch6_sample.parquet, same order; key column "order";
#                                   r_<variable> = variable with product, store and date means removed (float64)
#     ch6_02_results.json           convergence, variance kept, check values
#     ch6_02_log.txt                everything printed on screen  <-- send me this file
#
# Variables demeaned: Y = log(1+sales), D (depth), T (any discount), T10 (markdown >= 10%), sale_amount,
#   precpt, avg_temperature, avg_humidity, avg_wind_level, activity_flag, holiday_flag.
#   (holiday_flag is constant within a date, so the date fixed effect removes it completely; it is kept
#    only to show this, and later scripts drop it.)
# Convergence rule: iterate until the largest remaining product, store or date mean of every variable is
#   below 1e-9 x (1 + SD of the variable). Chapter 3 (fixest, tol 1e-8): largest remaining mean 3.27e-09.
#
# CHECK VALUES (Chapter 3 ledger, claude/ijrdm-final-results.md):
#   SD of D before / after fixed effects: 0.1150 / 0.0874  (A0 + A1)
#   A12 weather diagnostic, depth on the 4 weather variables with product + store + date FE:
#     coefficients temperature 0.001339, humidity -0.000493, precipitation 0.001172, wind -0.000934;
#     within R2 0.00087; joint F 80.57; store-clustered t 4.64 / -4.54 / 13.49 / -2.83
#   Log sales on weather: within R2 0.00033; joint F 87.50
#   Coefficients and within R2 must match (PASS/FAIL). F and t depend on the small-sample correction,
#   so they are compared with a 1% / 0.05 tolerance (APPROX).
# Expected run time: about 3 minutes (2.9 min in Claude's test on the same file); memory about 2 GB.
# ---------------------------------------------------------------

import os, sys, json, time, platform
import numpy as np
import pandas as pd

VERSION = "ch6_02_fe_resid_v1.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
if os.environ.get("CH6_TEST"):            # used only by Claude to test the script
    FOLDER = os.environ["CH6_TEST_FOLDER"]
os.chdir(FOLDER)
SAMPLE = "ch6_sample.parquet"
TOL = 1e-9
MAXIT = 5000

LOG = open("ch6_02_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\n"); LOG.flush()
def section(t):
    say(""); say("=" * 78); say(t); say("=" * 78)

CHECKS = []
def check(name, value, expected, nd=None, rel=None, absol=None):
    """Exact/rounded check (nd) -> PASS/FAIL; tolerance checks (rel or absol) -> APPROX-OK / APPROX-DIFF."""
    if nd is not None:
        ok = round(float(value), nd) == round(float(expected), nd); tag = "PASS" if ok else "FAIL"
    elif rel is not None:
        ok = abs(value - expected) <= rel * abs(expected); tag = "APPROX-OK" if ok else "APPROX-DIFF"
    elif absol is not None:
        ok = abs(value - expected) <= absol; tag = "APPROX-OK" if ok else "APPROX-DIFF"
    else:
        ok = value == expected; tag = "PASS" if ok else "FAIL"
    CHECKS.append({"check": name, "value": float(value) if not isinstance(value, str) else value,
                   "expected": expected, "status": tag})
    say(f"  [{tag}] {name}: {value:.6g}   (expected {expected})" if not isinstance(value, str)
        else f"  [{tag}] {name}: {value}   (expected {expected})")
    return ok

RES = {"script": VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0],
                   "pandas": pd.__version__, "numpy": np.__version__}, "tol": TOL}
say(f"{VERSION}   started {RES['started']}")

# =============================================================================
# 1. LOAD
# =============================================================================
section("1. LOAD ch6_sample.parquet")
if not os.path.exists(SAMPLE):
    sys.exit(f"{SAMPLE} not found in {FOLDER}. Run ch6_01_harmonise_v1.py first.")
t0 = time.time()
VARS = ["Y", "D", "T", "T10", "sale_amount", "precpt", "avg_temperature", "avg_humidity",
        "avg_wind_level", "activity_flag", "holiday_flag"]
df = pd.read_parquet(SAMPLE, columns=["order", "product_id", "store_id", "day"] + VARS)
N = len(df)
say(f"Loaded {N:,} rows in {time.time() - t0:.0f} s")
check("rows", N, 4_394_583)
codes, sizes, names = [], [], ["product", "store", "date"]
for col in ["product_id", "store_id", "day"]:
    c, u = pd.factorize(df[col], sort=True)
    codes.append(c.astype(np.int64)); sizes.append(np.bincount(c).astype(np.float64))
say(f"Fixed effects: {len(sizes[0])} products, {len(sizes[1])} stores, {len(sizes[2])} dates")
check("products", len(sizes[0]), 522); check("stores", len(sizes[1]), 898); check("dates", len(sizes[2]), 90)

# =============================================================================
# 2. DEMEAN (alternating projections)
# =============================================================================
section("2. REMOVE PRODUCT, STORE AND DATE MEANS")
def group_means(v, c, n):
    return np.bincount(c, weights=v, minlength=len(n)) / n

def demean(x):
    v = x.astype(np.float64).copy()
    scale = 1.0 + float(np.std(v))
    for it in range(1, MAXIT + 1):
        for c, n in zip(codes, sizes):
            v -= group_means(v, c, n)[c]
        mx = max(np.abs(group_means(v, c, n)).max() for c, n in zip(codes, sizes))
        if mx < TOL * scale:
            return v, it, mx
    return v, MAXIT, mx

out = pd.DataFrame({"order": df["order"].to_numpy()})
CONV = {}
for v in VARS:
    t1 = time.time()
    x = df[v].to_numpy(dtype=np.float64)
    r, it, mx = demean(x)
    sd0, sd1 = float(x.std(ddof=1)), float(r.std(ddof=1))
    CONV[v] = {"iterations": it, "largest_remaining_group_mean": float(mx), "sd_before": sd0, "sd_after": sd1,
               "share_of_variance_kept": (sd1 / sd0) ** 2 if sd0 > 0 else float("nan"), "seconds": round(time.time() - t1, 1)}
    out["r_" + v] = r
    say(f"  {v:16s}: {it:4d} sweeps, largest remaining mean {mx:.2e}, SD {sd0:.4f} -> {sd1:.4f} "
        f"({100 * CONV[v]['share_of_variance_kept']:.1f}% of variance kept)  {time.time() - t1:.1f} s")
    if it == MAXIT:
        say(f"  WARNING: {v} did not converge in {MAXIT} sweeps")
RES["convergence"] = CONV
worst = max(c["largest_remaining_group_mean"] / (1 + c["sd_before"]) for c in CONV.values())
say(f"Largest remaining group mean over all variables (scaled): {worst:.2e}")
check("all variables converged (largest scaled group mean < 1e-9)", float(worst < TOL), 1.0)
check("SD of D before fixed effects", CONV["D"]["sd_before"], 0.1150, nd=4)
check("SD of D after fixed effects", CONV["D"]["sd_after"], 0.0874, nd=4)
check("holiday_flag removed by the date fixed effect (SD after)", CONV["holiday_flag"]["sd_after"], 0.0, absol=1e-8)

# =============================================================================
# 3. CHECK AGAINST FIXEST: Chapter 3 weather diagnostic (A12)
# =============================================================================
section("3. CHECK AGAINST CHAPTER 3 (A12 weather diagnostic, fixest)")
W = ["avg_temperature", "avg_humidity", "precpt", "avg_wind_level"]
Xw = out[["r_" + w for w in W]].to_numpy()
store_c = codes[1]; G = len(sizes[1])
K_fe = (len(sizes[0]) - 1) + (len(sizes[2]) - 1)     # store FE nested in store clusters (fixest "nested")
def fe_ols(y, X):
    XtX = X.T @ X
    b = np.linalg.solve(XtX, X.T @ y)
    e = y - X @ b
    r2_within = 1.0 - (e @ e) / (y @ y)
    S = np.zeros((G, X.shape[1]))
    for k in range(X.shape[1]):
        S[:, k] = np.bincount(store_c, weights=X[:, k] * e, minlength=G)
    meat = S.T @ S
    bread = np.linalg.inv(XtX)
    adj = (G / (G - 1)) * ((N - 1) / (N - X.shape[1] - K_fe))
    V = adj * bread @ meat @ bread
    se = np.sqrt(np.diag(V))
    F = float(b @ np.linalg.solve(V, b) / X.shape[1])
    return b, se, r2_within, F
from math import isfinite
A12 = {}
for lab, yv, exp in [("depth", "r_D", {"b": [0.001339, -0.000493, 0.001172, -0.000934], "t": [4.64, -4.54, 13.49, -2.83],
                                        "r2": 0.00087, "F": 80.57}),
                     ("log sales", "r_Y", {"r2": 0.00033, "F": 87.50})]:
    b, se, r2, F = fe_ols(out[yv].to_numpy(), Xw)
    A12[lab] = {"coef": dict(zip(W, b.tolist())), "t": dict(zip(W, (b / se).tolist())), "within_r2": r2, "F": F}
    say(f"{lab} on weather | product + store + date FE:")
    for w, bb, ss in zip(W, b, se):
        say(f"    {w:16s} coef {bb:+.6f}  store-clustered t {bb / ss:+.2f}")
    if "b" in exp:
        for w, bb, eb in zip(W, b, exp["b"]):
            check(f"A12 {lab}: coefficient {w}", bb, eb, nd=6)
        for w, bb, ss, et in zip(W, b, se, exp["t"]):
            check(f"A12 {lab}: clustered t {w}", bb / ss, et, absol=0.05)
    check(f"A12 {lab}: within R2", r2, exp["r2"], nd=5)
    check(f"A12 {lab}: joint F (clustered)", F, exp["F"], rel=0.01)
RES["A12_check"] = A12

# =============================================================================
# 4. SAVE
# =============================================================================
section("4. SAVE")
assert (out["order"].to_numpy() == df["order"].to_numpy()).all()
out.to_parquet("ch6_02_fe_residuals.parquet", index=False)
say(f"Saved ch6_02_fe_residuals.parquet: {len(out):,} rows, columns {list(out.columns)}")
n_fail = sum(c["status"] == "FAIL" for c in CHECKS); n_diff = sum(c["status"] == "APPROX-DIFF" for c in CHECKS)
RES["checks"] = CHECKS
RES["checks_summary"] = {"pass": sum(c["status"] == "PASS" for c in CHECKS), "fail": n_fail,
                         "approx_ok": sum(c["status"] == "APPROX-OK" for c in CHECKS), "approx_diff": n_diff}
RES["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
json.dump(RES, open("ch6_02_results.json", "w", encoding="utf-8"), indent=2)
section("SUMMARY")
say(f"Checks: {RES['checks_summary']}")
for c in CHECKS:
    if c["status"] in ("FAIL", "APPROX-DIFF"):
        say(f"  {c['status']}: {c['check']}: {c['value']} (expected {c['expected']})")
say("Send ch6_02_log.txt back for checking.")
LOG.close()