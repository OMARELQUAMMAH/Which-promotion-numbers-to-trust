# -*- coding: utf-8 -*-
"""
Created on Sat Oct 24 00:51:57 2026

@author: info
"""

# ch6_04_binary_batch_v1.py   (version 1, 23 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 04: effect of ANY DISCOUNT (binary) on one sample and one coding, batch estimators.
#   E1a  ATE over all rows: cross-fitted AIPW (propensity clipped to [0.01, 0.99])
#   E1b  ATE in the overlap population 0.1 <= propensity <= 0.9 (same fit as E1a)
#   E1c  variance-weighted effect: partially linear DML on the product/store/date fixed-effect residuals
#        (+ descriptive: row- and product-weighted averages of product binary slopes, exact weighting identity)
# Sensitivities: activity flag out (E1a, E1b); markdown >= 10% T10 (E1a, E1b, E1c).
# Test: the binary part of H1 (E1a, E1b, E1c positive, 95% CI excluding 0). Design: claude/ch6-design-v2.md (v2.1).
# Also shown (no estimate): with the published reversed coding T' = 1{R > 0.9} = 1 - T10, every AIPW score
#   is exactly minus the T10 score (identity printed).
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN (Anaconda Prompt):
#     cd "C:\Users\info\Desktop\PILLAR 3\chapter6"
#     python ch6_04_binary_batch_v1.py          everything in one run (about 70-80 min on your laptop), or in parts:
#     python ch6_04_binary_batch_v1.py main     E1a, E1b, main specification       (about 25-30 min)
#     python ch6_04_binary_batch_v1.py e1c      E1c on fixed-effect residuals, T and T10 (about 10 min)
#     python ch6_04_binary_batch_v1.py noact    sensitivity: activity flag out     (about 15-20 min)
#     python ch6_04_binary_batch_v1.py t10      sensitivity: markdown >= 10%, reversed-coding identity (about 25 min)
#   A part writes ch6_04_log_<part>.txt and ch6_04_results_<part>.json; a full run writes ch6_04_log.txt and
#   ch6_04_results.json. Results are identical either way (same folds, same seeds).
#
# INPUTS (this folder): ch6_sample.parquet (script 01), ch6_02_fe_residuals.parquet (script 02)
# OUTPUTS (this folder):
#     ch6_04_scores_main.parquet        per row (key "order"): out-of-fold propensity, mu0, mu1, AIPW score (main spec)
#     ch6_04_product_binary_slopes.csv  E1c product slopes (binary), for the weighting decomposition
#     ch6_04_results[_<part>].json      all estimates, for the ledger
#     ch6_04_log[_<part>].txt           everything printed on screen  <-- send me this file
#
# METHOD (design v2.1, sections 4 and 9):
#   Learner: sklearn HistGradientBoosting (classifier for the propensity, regressors for mu1 and mu0),
#     max_iter 100, learning rate 0.1, 31 leaves, min 200 rows per leaf, no early stopping, seed 42.
#   Cross-fitting for AIPW: 5 random row folds (seed 42), as Chapter 4's batch AIPW. Store-grouped folds would
#     hide a held-out store's identity from the nuisance models; in Claude's synthetic test that left residual
#     confounding by store (bias +0.048 on a true effect of 0.12). Design amendment v2.2 (9.7), before any run.
#   Cross-fitting for E1c (FE residuals; store identity already removed): 5 folds grouped by store, as script 03.
#   Outcome: Y = log(1 + sales). Effects reported also as 100 x (exp(tau) - 1) %.
#   Features (main): weather (4), holiday, activity, day index, day of week, city, first and second category
#     (categorical), and product and store identity encoded as fixed-effect estimates fitted out of fold:
#     additive product + store + date effects on Y and on T, estimated jointly on the training folds
#     (raw product or store means would mix a product's own effect with the stores that sell it).
#   E1c: covariates (weather 4 + activity, residualised) partialled out of the FE residuals of Y and T with
#     the same cross-fitting; theta = sum(rT*rY)/sum(rT^2). Exact identity: theta = sum_i w_i tau_i,
#     w_i = product share of sum(rT^2).
#   SEs clustered by store (CR1).
#
# CHECK VALUES: rows 4,394,583; share treated 51.22% (T) and 35.26% (T10); folds identical to script 03
#   (grouped fold sizes printed); reversed-coding identity max |psi' + psi| ~ 1e-12.
# Expected run time: about 70-80 minutes for everything on your laptop (about 70 boosted fits on 1.7-3.5 million
#   rows; scaled from Claude's full-size test and your script 03 time). Memory: about 3-4 GB.
# ---------------------------------------------------------------

import os, sys, json, time, platform
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import sklearn

VERSION = "ch6_04_binary_batch_v1.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]
os.chdir(FOLDER)
PARTS = ("main", "e1c", "noact", "t10")
PART = sys.argv[1].lower() if len(sys.argv) > 1 else "all"
if PART not in PARTS + ("all",):
    sys.exit(f"Unknown part '{PART}'. Use one of: {', '.join(PARTS)} (or nothing for all).")
RUN = set(PARTS) if PART == "all" else {PART}
SUFFIX = "" if PART == "all" else f"_{PART}"

SEED, FOLDS = 42, 5
CLIP, OVL = 0.01, 0.10
HGB = dict(max_iter=100, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200,
           early_stopping=False, random_state=SEED)

LOG = open(f"ch6_04_log{SUFFIX}.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n"); LOG.flush()
def section(t):
    say(""); say("=" * 78); say(t); say("=" * 78)
CHECKS = []
def check(name, value, expected, nd=None):
    ok = (round(float(value), nd) == round(float(expected), nd)) if nd is not None else (value == expected)
    CHECKS.append({"check": name, "value": value, "expected": expected, "pass": bool(ok)})
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value}   (expected {expected})")
def pct(t): return 100.0 * (np.exp(t) - 1.0)
def line(lbl, t, se, extra=""):
    lo, hi = t - 1.96 * se, t + 1.96 * se
    say(f"  {lbl:44s} {t:+.4f} (SE {se:.4f}) [{lo:+.4f}, {hi:+.4f}] = {pct(t):+.2f}% [{pct(lo):+.2f}, {pct(hi):+.2f}] {extra}")
    return {"tau": float(t), "se": float(se), "ci": [float(lo), float(hi)], "pct": float(pct(t)),
            "pct_ci": [float(pct(lo)), float(pct(hi))]}

RES = {"script": VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__,
                   "numpy": np.__version__, "sklearn": sklearn.__version__, "cpus": os.cpu_count()},
       "settings": {"folds": FOLDS, "fold_groups": "store (GroupKFold)", "hgb": HGB, "clip": CLIP, "overlap": OVL}}
say(f"{VERSION}   started {RES['started']}   part: {PART}   (sklearn {sklearn.__version__}, {os.cpu_count()} CPUs)")
RES["part"] = PART
T0 = time.time()

# =============================================================================
# 1. LOAD
# =============================================================================
section("1. LOAD")
cols = ["order", "day", "dow", "product_id", "store_id", "city_id", "first_category_id", "second_category_id",
        "Y", "T", "T10", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level", "holiday_flag", "activity_flag"]
df = pd.read_parquet("ch6_sample.parquet", columns=cols)
fe = pd.read_parquet("ch6_02_fe_residuals.parquet",
                     columns=["order", "r_Y", "r_T", "r_T10", "r_precpt", "r_avg_temperature", "r_avg_humidity",
                              "r_avg_wind_level", "r_activity_flag"])
N = len(df)
check("rows", N, 4_394_583)
check("residual file aligned with sample (same order)", bool((fe["order"].to_numpy() == df["order"].to_numpy()).all()), True)
pid, pcode = np.unique(df["product_id"].to_numpy(), return_inverse=True)
sid, scode = np.unique(df["store_id"].to_numpy(), return_inverse=True)
P, G = len(pid), len(sid)
day = df["day"].to_numpy().astype(np.int64); ND = int(day.max()) + 1
Y = df["Y"].to_numpy(dtype=np.float64)
TT = {"T": df["T"].to_numpy().astype(np.int8), "T10": df["T10"].to_numpy().astype(np.int8)}
TF = {k_: v_.astype(np.float64) for k_, v_ in TT.items()}
check("share treated T (%)", round(100 * TT["T"].mean(), 2), 51.22)
check("share treated T10 (%)", round(100 * TT["T10"].mean(), 2), 35.26)
say(f"{N:,} rows, {P} products, {G} stores, {ND} days")

folds = list(GroupKFold(n_splits=FOLDS).split(np.zeros(N), groups=scode))        # E1c partialling (as script 03)
say("Store-grouped fold sizes for E1c (test rows; must equal script 03's): " + ", ".join(f"{len(te):,}" for _, te in folds))
RES["fold_test_sizes_grouped"] = [int(len(te)) for _, te in folds]
afolds = list(KFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(np.zeros(N)))   # AIPW (as Chapter 4)
fold_of = np.empty(N, dtype=np.int8)
for k, (tr, te) in enumerate(afolds):
    fold_of[te] = k
say("Random row fold sizes for AIPW (test rows): " + ", ".join(f"{len(te):,}" for _, te in afolds))

def cr1(s_g): return float(np.sqrt(G / (G - 1) * np.sum(s_g ** 2)))
def mean_se(psi, mask=None):
    if mask is None: mask = np.ones(len(psi), bool)
    x = psi[mask]; n = len(x); m = float(x.mean())
    return m, cr1(np.bincount(scode[mask], weights=(x - m) / n, minlength=G)), n

# =============================================================================
# 2. FEATURES
# =============================================================================
section("2. FEATURES")
def codes(col):
    return pd.factorize(df[col], sort=True)[0].astype(np.float32)
BASE = {"precpt": df["precpt"].to_numpy(np.float32), "avg_temperature": df["avg_temperature"].to_numpy(np.float32),
        "avg_humidity": df["avg_humidity"].to_numpy(np.float32), "avg_wind_level": df["avg_wind_level"].to_numpy(np.float32),
        "holiday_flag": df["holiday_flag"].to_numpy(np.float32), "activity_flag": df["activity_flag"].to_numpy(np.float32),
        "day": day.astype(np.float32), "dow": df["dow"].to_numpy(np.float32),
        "city": codes("city_id"), "cat1": codes("first_category_id"), "cat2": codes("second_category_id")}
CATEG = {"dow", "city", "cat1", "cat2"}
for c in ("city", "cat1", "cat2"):
    say(f"  {c}: {int(BASE[c].max()) + 1} levels (categorical)")

FE_CACHE = {}
def fe_effects(v, k, label="", tol=1e-7, maxit=1000):
    """Product, store and date effects of v, fitted jointly (additive, alternating projections) on the
    training folds of fold k. Returns (product effects, store effects), mapped to all rows."""
    key = (id(v), k)
    if key in FE_CACHE: return FE_CACHE[key]
    tr = fold_of != k
    pc, sc, dc, x = pcode[tr], scode[tr], day[tr], v[tr]
    npd = np.bincount(pc, minlength=P).astype(float); nsd = np.bincount(sc, minlength=G).astype(float)
    ndd = np.bincount(dc, minlength=ND).astype(float)
    a = np.zeros(P); d = np.zeros(G); g = np.zeros(ND); mu = x.mean(); x = x - mu
    for it in range(maxit):
        a_new = np.bincount(pc, weights=x - d[sc] - g[dc], minlength=P) / np.maximum(npd, 1)
        d_new = np.bincount(sc, weights=x - a_new[pc] - g[dc], minlength=G) / np.maximum(nsd, 1)
        g_new = np.bincount(dc, weights=x - a_new[pc] - d_new[sc], minlength=ND) / np.maximum(ndd, 1)
        ch = max(np.abs(a_new - a).max(), np.abs(d_new - d).max(), np.abs(g_new - g).max())
        a, d, g = a_new, d_new, g_new
        if ch < tol: break
    a[npd == 0] = np.nan; d[nsd == 0] = np.nan
    out = (a[pcode].astype(np.float32), d[scode].astype(np.float32), it + 1)
    FE_CACHE[key] = out
    say(f"    fixed-effect encoding of {label}, fold {k + 1}: {it + 1} sweeps")
    return out

def feature_matrix(k, tname, use_activity=True):
    names = [c for c in BASE if use_activity or c != "activity_flag"]
    mats = [BASE[c] for c in names]
    aY, dY, _ = fe_effects(Y, k, "Y"); aT, dT, _ = fe_effects(TF[tname], k, tname)
    mats += [aY, aT, dY, dT]
    names += ["prod_effect_Y", f"prod_effect_{tname}", "store_effect_Y", f"store_effect_{tname}"]
    X = np.column_stack(mats).astype(np.float32)
    return X, names, np.array([n in CATEG for n in names])

# =============================================================================
# 3. CROSS-FITTED AIPW
# =============================================================================
def aipw(tname, use_activity, label):
    A = TT[tname]
    pi = np.empty(N); mu0 = np.empty(N); mu1 = np.empty(N)
    for k, (tr, te) in enumerate(afolds):
        t1 = time.time()
        X, names, cat = feature_matrix(k, tname, use_activity)
        clf = HistGradientBoostingClassifier(categorical_features=cat, **HGB).fit(X[tr], A[tr])
        pi[te] = clf.predict_proba(X[te])[:, 1]
        t_tr, c_tr = tr[A[tr] == 1], tr[A[tr] == 0]
        mu1[te] = HistGradientBoostingRegressor(categorical_features=cat, **HGB).fit(X[t_tr], Y[t_tr]).predict(X[te])
        mu0[te] = HistGradientBoostingRegressor(categorical_features=cat, **HGB).fit(X[c_tr], Y[c_tr]).predict(X[te])
        del X
        say(f"  [{label}] fold {k + 1}/{FOLDS}: {len(tr):,} train / {len(te):,} test rows, {time.time() - t1:.0f} s")
    pic = np.clip(pi, CLIP, 1 - CLIP)
    psi = mu1 - mu0 + A * (Y - mu1) / pic - (1 - A) * (Y - mu0) / (1 - pic)
    ovl = (pi >= OVL) & (pi <= 1 - OVL)
    out = {"features": names, "treated_share": float(A.mean()),
           "propensity_auc_oof": float(roc_auc_score(A, pi)),
           "propensity_quantiles_1_5_25_50_75_95_99": np.quantile(pi, [.01, .05, .25, .5, .75, .95, .99]).tolist(),
           "share_outside_clip": float(((pi < CLIP) | (pi > 1 - CLIP)).mean()),
           "share_overlap": float(ovl.mean()), "n_overlap": int(ovl.sum()),
           "naive_all": float(Y[A == 1].mean() - Y[A == 0].mean()),
           "naive_overlap": float(Y[ovl & (A == 1)].mean() - Y[ovl & (A == 0)].mean())}
    say(f"  [{label}] propensity: AUC (out of fold) {out['propensity_auc_oof']:.3f}; quantiles 1/5/25/50/75/95/99%: "
        + " / ".join(f"{q:.3f}" for q in out["propensity_quantiles_1_5_25_50_75_95_99"]))
    say(f"  [{label}] outside [{CLIP}, {1 - CLIP}]: {100 * out['share_outside_clip']:.2f}%; overlap [{OVL}, {1 - OVL}]: "
        f"{out['n_overlap']:,} rows ({100 * out['share_overlap']:.1f}%)")
    say(f"  [{label}] naive difference: all rows {out['naive_all']:+.4f}; overlap rows {out['naive_overlap']:+.4f}")
    m, se, n = mean_se(psi); out["E1a"] = line(f"[{label}] E1a ATE, all rows (clipped)", m, se); out["E1a"]["n"] = n
    m, se, n = mean_se(psi, ovl); out["E1b"] = line(f"[{label}] E1b ATE, overlap population", m, se); out["E1b"]["n"] = n
    return out, pi, mu0, mu1, psi

MAIN = NOACT = T10R = None
if "main" in RUN:
    section("3. CROSS-FITTED AIPW, MAIN (any discount T, activity in)")
    MAIN, pi_m, mu0_m, mu1_m, psi_m = aipw("T", True, "main")
    pd.DataFrame({"order": df["order"].to_numpy(), "pi": pi_m.astype(np.float32), "mu0": mu0_m.astype(np.float32),
                  "mu1": mu1_m.astype(np.float32), "psi": psi_m.astype(np.float32)}).to_parquet("ch6_04_scores_main.parquet", index=False)
    say("  saved ch6_04_scores_main.parquet")
    del pi_m, mu0_m, mu1_m, psi_m

if "noact" in RUN:
    section("4. SENSITIVITY: ACTIVITY FLAG OUT (T)")
    NOACT, *_ = aipw("T", False, "no activity")

if "t10" in RUN:
  section("5. SENSITIVITY: MARKDOWN >= 10% (T10), activity in")
  T10R, pi10, mu0_10, mu1_10, psi10 = aipw("T10", True, "T10")
  # reversed coding (published CausalStream rule): T' = 1{R > 0.9} = 1 - T10, same fits
  A10 = TT["T10"]; Ar = 1 - A10; pir = np.clip(1 - pi10, CLIP, 1 - CLIP)
  psir = mu0_10 - mu1_10 + Ar * (Y - mu0_10) / pir - (1 - Ar) * (Y - mu1_10) / (1 - pir)
  T10R["reversed_coding_max_abs_psi_sum"] = float(np.max(np.abs(psir + psi10)))
  say(f"  reversed coding T' = 1{{R > 0.9}} with the same fits: max |psi' + psi| = {T10R['reversed_coding_max_abs_psi_sum']:.1e} "
      f"(so the reversed estimate is exactly -{T10R['E1a']['tau']:.4f})")
  del pi10, mu0_10, mu1_10, psi10, psir

# =============================================================================
# 6. E1c: PARTIALLY LINEAR DML ON THE FIXED-EFFECT RESIDUALS
# =============================================================================
E1C = {}
if "e1c" in RUN:
  section("6. E1c PARTIALLY LINEAR DML ON FIXED-EFFECT RESIDUALS")
  XC = fe[["r_precpt", "r_avg_temperature", "r_avg_humidity", "r_avg_wind_level", "r_activity_flag"]].to_numpy(np.float64)
  yr = fe["r_Y"].to_numpy()
  def partial(v, label):
      p = np.empty(N)
      for k, (tr, te) in enumerate(folds):
          p[te] = HistGradientBoostingRegressor(**HGB).fit(XC[tr], v[tr]).predict(XC[te])
      say(f"  [{label}] partialled (5 folds)")
      return v - p
  rY = partial(yr, "r_Y")
  E1C = {}
  for tname in ("T", "T10"):
      rT = partial(fe[f"r_{tname}"].to_numpy(), f"r_{tname}")
      S = float(rT @ rT); th = float(rT @ rY) / S
      se = cr1(np.bincount(scode, weights=rT * (rY - th * rT), minlength=G) / S)
      n_i = np.bincount(pcode, minlength=P).astype(float)
      S_i = np.bincount(pcode, weights=rT * rT, minlength=P); C_i = np.bincount(pcode, weights=rT * rY, minlength=P)
      tau = C_i / S_i
      phi = rT * (rY - tau[pcode] * rT) / S_i[pcode]
      Ag = np.bincount(pcode * G + scode, weights=phi, minlength=P * G).reshape(P, G)
      w_v, w_r = S_i / S, n_i / N
      r = {"theta_v": line(f"[{tname}] E1c variance-weighted (PLR)", th, se),
           "row_weighted": line(f"[{tname}] row-weighted product slopes (descr.)", float(w_r @ tau), cr1(w_r @ Ag)),
           "product_weighted": line(f"[{tname}] product-weighted slopes (descr.)", float(tau.mean()), cr1(Ag.mean(0))),
           "identity_theta_minus_weighted_sum": float(th - w_v @ tau),
           "share_of_rT_variance_explained_by_covariates": float(1 - rT.var() / fe[f"r_{tname}"].to_numpy().var()),
           "spearman_weight_vs_slope": float(pd.Series(w_v).corr(pd.Series(tau), method="spearman"))}
      say(f"  [{tname}] identity theta - sum(w_i tau_i) = {r['identity_theta_minus_weighted_sum']:.1e}; covariates explain "
          f"{100 * r['share_of_rT_variance_explained_by_covariates']:.1f}% of the FE-residual treatment variance; "
          f"Spearman(weight, slope) {r['spearman_weight_vs_slope']:+.3f}")
      E1C[tname] = r
      if tname == "T":
          pd.DataFrame({"product_id": pid, "rows": n_i.astype(int), "weight_v": w_v, "tau_binary": tau,
                        "pct_binary": pct(tau)}).to_csv("ch6_04_product_binary_slopes.csv", index=False, encoding="utf-8-sig")
          say("  saved ch6_04_product_binary_slopes.csv")


# =============================================================================
# 7. PRE-REGISTERED DECISIONS
# =============================================================================
section("7. PRE-REGISTERED DECISIONS (H1, binary part; design v2.1)")
D = {}
if MAIN is not None:
    D["H1_E1a"] = MAIN["E1a"]["ci"][0] > 0; D["H1_E1b"] = MAIN["E1b"]["ci"][0] > 0
if E1C:
    D["H1_E1c"] = E1C["T"]["theta_v"]["ci"][0] > 0
for k_, v_ in D.items():
    say(f"  {k_:10s}: {'SUPPORTED' if v_ else 'NOT SUPPORTED'}")
if not D:
    say("  (no H1 part in this run: sensitivities only)")
if MAIN is not None:
    say(f"  Weighting comparison (no test): E1a - E1b = {MAIN['E1a']['tau'] - MAIN['E1b']['tau']:+.4f}")
if MAIN is not None and E1C:
    say(f"  Weighting comparison (no test): E1a - E1c = {MAIN['E1a']['tau'] - E1C['T']['theta_v']['tau']:+.4f}")
say("  H1 is completed by script 05 (E1d, E2). Reported values of Chapters 3-5 are compared in the chapter, not here.")

section("8. SAVE")
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
RES.update({"main_T": MAIN, "no_activity_T": NOACT, "T10": T10R, "E1c": E1C, "decisions": D, "checks": CHECKS,
            "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
json.dump(clean(RES), open(f"ch6_04_results{SUFFIX}.json", "w", encoding="utf-8"), indent=2)
say(f"Saved ch6_04_results{SUFFIX}.json, ch6_04_log{SUFFIX}.txt. Checks: {sum(c['pass'] for c in CHECKS)} PASS, "
    f"{sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min. Send ch6_04_log{SUFFIX}.txt back.")
LOG.close()