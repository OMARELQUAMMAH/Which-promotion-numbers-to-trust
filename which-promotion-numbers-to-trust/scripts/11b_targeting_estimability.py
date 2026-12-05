# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 01:50:17 2026

@author: info
"""

# ch6_11b_targeting_estimability_v1.py   (version 1, 26 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 11b: EXPLORATORY follow-up to the targeting test (script 11). NOT pre-registered as a test.
# Declared in claude/ch6-targeting-prereg.md section 12 (26 Oct 2026), after reading script 11's log and before this
# script was run. It cannot change HT1-HT3, and it is reported whatever it shows.
#
# Question: how much of each rule's test-month value comes from products whose test-month effect cannot be estimated
# (products discounted on almost every row, or on almost none, in the test month)? And what do the comparisons look like
# if those products count 0?
#   Rule, fixed in section 12 and taken from the plan itself (the selection window's eligibility rule, section 4):
#   a product's test-month effect is "estimable" if the product has at least 5 discounted and at least 5 full-price rows
#   in the test month. Non-estimable products count 0 extra units (v1.0's rule for products that are not valued).
#   No other threshold is used. In particular, a product with 5 or more full-price rows stays in, however few.
#
#   Main estimator: fixed-effect product slopes in the test month, refitted exactly as script 11 v2 (checked against
#     ch6_11_results.json), with the same store bootstrap (500 resamples, seed 42, linearised slopes).
#   Secondary estimator (pooled AIPW): values from ch6_11_products.csv, no refit and no CIs.
#   Random sets: rebuilt exactly as script 11 (checked against its random mean).
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN:  python ch6_11b_targeting_estimability_v1.py
# INPUTS (this folder): ch6_sample.parquet, ch6_11_results.json and ch6_11_products.csv (script 11 v2, main run)
# OUTPUTS (this folder): ch6_11b_contributors.csv, ch6_11b_results.json, ch6_11b_log.txt  <-- send me this file
# CHECK VALUES: the refitted test-month values and bootstrap CIs, the random means and the AIPW values all equal
#     script 11's (to 0.5 units).
# Expected run time: about 5-10 minutes; memory about 2.5 GB.
# ---------------------------------------------------------------

import os, sys, json, time, platform, gc
import numpy as np
import pandas as pd

VERSION = "ch6_11b_targeting_estimability_v1.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]
os.chdir(FOLDER)
SEED = 42; N_RANDOM = 500; N_BOOT = 500; MIN_ARM = 5; KS = (51, 26, 102)
FE_TOL, FE_MAXIT, FE_CHUNK = 1e-8, 2000, 5
EXO = ["holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
ROUNDS = {1: ("2024-05-01", "2024-05-31"), 2: ("2024-06-01", "2024-06-25")}

LOG = open("ch6_11b_log.txt", "w", encoding="utf-8")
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
RES = {"script": VERSION, "status": "EXPLORATORY (declared in prereg section 12 before running; does not change HT1-HT3)",
       "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__}}
say(f"{VERSION}   EXPLORATORY (declared before running; does not change HT1-HT3)   started {RES['started']}")
T0 = time.time()
R11 = json.load(open("ch6_11_results.json", encoding="utf-8"))
if R11.get("run") != "main" or R11.get("script") != "ch6_11_targeting_v2.py": sys.exit("ch6_11_results.json is not from script 11 v2's main run.")
PR = pd.read_csv("ch6_11_products.csv")

# =============================================================================
# 1. DATA
# =============================================================================
section("1. LOAD S6")
df = pd.read_parquet("ch6_sample.parquet", columns=["dt", "product_id", "store_id", "sale_amount", "T"] + EXO)
N = len(df); check("S6 rows", N, 4_394_583)
prod = df["product_id"].to_numpy(); pid, pcode = np.unique(prod, return_inverse=True); P = len(pid)
sid, scode = np.unique(df["store_id"].to_numpy(), return_inverse=True); G = len(sid)
Y = np.log1p(np.maximum(df["sale_amount"].to_numpy(float), 0.0)); T = df["T"].to_numpy().astype(int)
XC = df[EXO].to_numpy(np.float64); DAY = pd.factorize(df["dt"], sort=True)[0]; dt = pd.to_datetime(df["dt"]).to_numpy()
del df; gc.collect()
def window(a, b):
    return slice(int(np.searchsorted(dt, np.datetime64(a), "left")), int(np.searchsorted(dt, np.datetime64(b) + np.timedelta64(1, "D"), "left")))
rngb = np.random.default_rng(SEED); BW = np.stack([np.bincount(rngb.integers(0, G, G), minlength=G) for _ in range(N_BOOT)]).astype(float)
PPOS = {int(p): i for i, p in enumerate(pid)}

# =============================================================================
# 2. THE MAIN ESTIMATOR IN THE TEST MONTH (code as script 11 v2)
# =============================================================================
def cellsum(sl, w): return np.bincount(scode[sl] * P + pcode[sl], w, G * P).reshape(G, P)
def demean(M, facs):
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
def fe_fit(sl):
    facs = [pcode[sl], scode[sl], DAY[sl] - DAY[sl].min()]
    D, its1 = demean(np.column_stack([T[sl], XC[sl]]), facs)
    Xd = D[:, 1:]; Xd = Xd[:, Xd.std(0) > 1e-10]; Q = np.linalg.qr(Xd)[0]
    rT = D[:, 0] - Q @ (Q.T @ D[:, 0])
    DY, its2 = demean(Y[sl][:, None], facs); rY = DY[:, 0] - Q @ (Q.T @ DY[:, 0])
    ey = np.exp(Y[sl]); t_ = T[sl]
    return {"SXY": cellsum(sl, rT * rY), "SXX": cellsum(sl, rT * rT), "A0": cellsum(sl, ey * (t_ == 0)), "A1": cellsum(sl, ey * (t_ == 1)),
            "its": max(its1, its2), "n": np.bincount(pcode[sl], None, P), "n_t": np.bincount(pcode[sl], t_.astype(float), P)}
def values(E, W=None):
    agg = (lambda M: M.sum(0)) if W is None else (lambda M: W @ M)
    with np.errstate(invalid="ignore", divide="ignore"):
        sxx0 = E["SXX"].sum(0); ok = sxx0 > 1e-9; tau0 = np.where(ok, E["SXY"].sum(0) / np.where(ok, sxx0, 1.0), 0.0)
        if W is None: tau = tau0
        else:
            sxy, sxx = agg(E["SXY"]), agg(E["SXX"]); tau = np.where(ok, tau0 + (sxy - tau0 * sxx) / np.where(ok, sxx0, 1.0), 0.0)
        base = agg(E["A0"]) + agg(E["A1"]) * np.exp(-tau)
    return tau, base, np.where(ok, (np.exp(tau) - 1) * base, 0.0), ok

# =============================================================================
# 3. ROUNDS
# =============================================================================
OUT = {}; CONTRIB = []
for r_, (a, b) in ROUNDS.items():
    section(f"3. ROUND {r_}: test month {a} to {b}")
    ts = window(a, b); t1 = time.time(); Et = fe_fit(ts)
    check(f"round {r_}: fixed-effect demeaning converged", int(Et["its"] < FE_MAXIT), 1)
    tau, base, extra, ok = values(Et); Bx = values(Et, BW)[2]
    n, nt = Et["n"], Et["n_t"]; nf = n - nt
    est = (nt >= MIN_ARM) & (nf >= MIN_ARM)
    say(f"  ({time.time() - t1:.0f} s) products with rows in the test month {int((n > 0).sum())}; estimable (>= {MIN_ARM} discounted and "
        f">= {MIN_ARM} full-price rows) {int((est & (n > 0)).sum())}; not estimable {int((~est & (n > 0)).sum())}")
    say(f"  all valued products: extra units {extra.sum():+,.0f}; of which non-estimable products {extra[~est].sum():+,.0f}; "
        f"estimable only {extra[est].sum():+,.0f}")
    pr_ = PR[(PR["round"] == r_)]
    OUT[r_] = {"test_rows": ts.stop - ts.start, "products_estimable": int((est & (n > 0)).sum()), "products_not_estimable": int((~est & (n > 0)).sum()),
               "extra_all": float(extra.sum()), "extra_not_estimable": float(extra[~est].sum()), "k": {}}
    for k in KS:
        R = R11["rounds"][f"fe_round{r_}"]["k"][str(k)]
        sets = {nm: [int(p) for p in R["sets"][nm]] for nm in ("EV", "E", "V")}
        eidx = np.sort(pr_[(pr_["estimator"] == "fe") & pr_["tau_sel"].notna()]["product_id"].to_numpy().astype(int))
        rng = np.random.default_rng([SEED, r_, k]); rand = [rng.choice(eidx, size=k, replace=False).astype(int) for _ in range(N_RANDOM)]
        ii = {nm: [PPOS[p] for p in s] for nm, s in sets.items()}
        val = {nm: float(extra[i].sum()) for nm, i in ii.items()}
        rnd = np.array([extra[[PPOS[p] for p in s]].sum() for s in rand])
        for nm in ("EV", "E", "V"):
            check(f"round {r_}, k = {k}: {nm} extra units = script 11", round(val[nm], 1), round(R["rules"][nm]["extra"], 1), tol=0.5)
        check(f"round {r_}, k = {k}: random mean = script 11", round(float(rnd.mean()), 1), round(R["rules"]["random"]["mean"], 1), tol=0.5)
        dE = Bx[:, ii["EV"]].sum(1) - Bx[:, ii["E"]].sum(1)
        check(f"round {r_}, k = {k}: bootstrap CI of EV - E = script 11 (lower bound)", round(float(np.percentile(dE, 2.5)), 1),
              round(R["differences"]["EV-E"]["ci"][0], 1), tol=0.5)
        # the same with non-estimable products counted as 0
        m = est.astype(float); xz = extra * m; Bz = Bx * m[None, :]
        vz = {nm: float(xz[i].sum()) for nm, i in ii.items()}; rz = np.array([xz[[PPOS[p] for p in s]].sum() for s in rand])
        bz = {nm: Bz[:, i].sum(1) for nm, i in ii.items()}
        cis = {nm: [float(np.percentile(bz[nm], 2.5)), float(np.percentile(bz[nm], 97.5))] for nm in bz}
        dz = {f"EV-{o}": {"diff": vz["EV"] - vz[o], "ci": [float(np.percentile(bz["EV"] - bz[o], 2.5)), float(np.percentile(bz["EV"] - bz[o], 97.5))]} for o in ("E", "V")}
        nonest = {nm: [p for p in s if not est[PPOS[p]]] for nm, s in sets.items()}
        OUT[r_]["k"][k] = {"registered": {nm: val[nm] for nm in val} | {"random_mean": float(rnd.mean()), "random_p97_5": float(np.percentile(rnd, 97.5))},
                          "non_estimable_in_set": {nm: {"count": len(v_), "extra": float(extra[[PPOS[p] for p in v_]].sum()) if v_ else 0.0, "products": v_}
                                                   for nm, v_ in nonest.items()},
                          "non_estimable_as_zero": {**{nm: {"extra": vz[nm], "ci": cis[nm]} for nm in vz},
                                                    "random": {"mean": float(rz.mean()), "p2_5": float(np.percentile(rz, 2.5)), "p97_5": float(np.percentile(rz, 97.5))},
                                                    "differences": dz}}
        lab = "main" if k == 51 else "secondary"
        say(f"  k = {k} ({lab}):")
        for nm in ("EV", "E", "V"):
            ne = OUT[r_]["k"][k]["non_estimable_in_set"][nm]
            say(f"    {nm:2s}: registered {val[nm]:>+10,.0f} | non-estimable products in the set {ne['count']:2d}, worth {ne['extra']:>+10,.0f} | "
                f"with them as 0: {vz[nm]:>+10,.0f} [bootstrap {cis[nm][0]:+,.0f}, {cis[nm][1]:+,.0f}]")
        say(f"    random: registered mean {rnd.mean():+,.0f}, 97.5% {np.percentile(rnd, 97.5):+,.0f} | with non-estimable as 0: mean {rz.mean():+,.0f}, "
            f"97.5% {np.percentile(rz, 97.5):+,.0f}")
        for kk, d_ in dz.items():
            say(f"    {kk}: registered {R['differences'][kk]['diff']:+,.0f} | with non-estimable as 0: {d_['diff']:+,.0f} [bootstrap {d_['ci'][0]:+,.0f}, {d_['ci'][1]:+,.0f}]")
        if k == 51:
            for nm, s in sets.items():
                q = pd.DataFrame({"product_id": s, "extra": extra[ii[nm]], "tau": tau[ii[nm]], "base": base[ii[nm]], "rows": n[ii[nm]],
                                  "discounted_rows": nt[ii[nm]], "full_price_rows": nf[ii[nm]], "estimable": est[ii[nm]]})
                q = q.reindex(q["extra"].abs().sort_values(ascending=False).index).head(5)
                say(f"    {nm}: five largest contributors (by |extra units|):")
                for _, w in q.iterrows():
                    say(f"       product {int(w['product_id']):4d}: extra {w['extra']:>+10,.0f} | slope {w['tau']:+.3f} | rows {int(w['rows']):,}, discounted "
                        f"{int(w['discounted_rows']):,}, full-price {int(w['full_price_rows']):,} | {'estimable' if w['estimable'] else 'NOT estimable'}")
                    CONTRIB.append({"round": r_, "rule": nm, **w.to_dict()})
    # secondary estimator: values from script 11's product file
    sec = pr_[pr_["estimator"] == "aipw"].set_index("product_id")
    ex_a = sec["extra_test"].reindex(pid).fillna(0.0).to_numpy()
    R = R11["rounds"][f"aipw_round{r_}"]["k"]["51"]; sets = {nm: [int(p) for p in R["sets"][nm]] for nm in ("EV", "E", "V")}
    va = {nm: float(ex_a[[PPOS[p] for p in s]].sum()) for nm, s in sets.items()}
    vaz = {nm: float((ex_a * est)[[PPOS[p] for p in s]].sum()) for nm, s in sets.items()}
    for nm in ("EV", "E", "V"):
        check(f"round {r_}: secondary (AIPW) {nm} extra units from ch6_11_products.csv = script 11", round(va[nm], 1), round(R["rules"][nm]["extra"], 1), tol=0.5)
    say(f"  secondary estimator (pooled AIPW), k = 51, values only: registered EV {va['EV']:+,.0f}, E {va['E']:+,.0f}, V {va['V']:+,.0f} | with non-estimable "
        f"as 0: EV {vaz['EV']:+,.0f}, E {vaz['E']:+,.0f}, V {vaz['V']:+,.0f} (EV-E {vaz['EV'] - vaz['E']:+,.0f}, EV-V {vaz['EV'] - vaz['V']:+,.0f})")
    OUT[r_]["secondary_k51"] = {"registered": va, "non_estimable_as_zero": vaz}
    del Et, Bx; gc.collect()

pd.DataFrame(CONTRIB).to_csv("ch6_11b_contributors.csv", index=False)
RES.update({"rounds": OUT, "checks": CHECKS, "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(RES), open("ch6_11b_results.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min. Send ch6_11b_log.txt back.")
LOG.close()