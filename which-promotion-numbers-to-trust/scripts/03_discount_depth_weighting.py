# ch6_03_depth_v1.py   (version 1, 23 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 03: effect of discount depth on one sample and one coding.
#   E3v  variance-weighted average effect (= pooled partially linear coefficient, DML)
#   E3r  row-weighted average of the product slopes
#   E3p  product-weighted (equal weight per product) average of the product slopes
#   E4   product slopes, compared with Chapter 3's five-forest ensemble
# Tests (claude/ch6-design-v2.md, approved 23 Oct 2026): H1 (E3/E4 part), H3, H4a, H4b.
# H4c is reported as DESCRIPTIVE ONLY (in-sample top-group comparison; amendment of 23 Oct, before any run).
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN (Anaconda Prompt):
#     cd "C:\Users\info\Desktop\PILLAR 3\chapter6"
#     python ch6_03_depth_v1.py
#
# INPUTS:
#     this folder: ch6_sample.parquet (script 01), ch6_02_fe_residuals.parquet (script 02)
#     C:\Users\info\Desktop\CPS code\ijrdm_final_product_effects_ensemble.csv  (Chapter 3 product effects, A1c)
#        Columns are detected automatically; if detection fails, set CH3_PRODUCT_COL / CH3_EFFECT_COL below.
# OUTPUTS (this folder):
#     ch6_03_product_slopes.csv   one row per product: rows, stores, weight, slope, SE, uplift, CI, Chapter 3 effect
#     ch6_03_results.json         all estimates and test results, for the ledger
#     ch6_03_log.txt              everything printed on screen  <-- send me this file
#
# METHOD (fixed in the design):
#   1. Product, store and date fixed effects already removed exactly (script 02).
#   2. Covariates partialled out with 5-fold cross-fitting, folds grouped by store, HistGradientBoosting
#      (same learner family as Chapter 4's batch boosted estimator): rY = r_Y - l(X), rD = r_D - m(X).
#      Main covariates X: weather (4) and activity flag (residualised). Holiday is removed by the date fixed
#      effect. Sensitivity: activity flag out.
#   3. E3v = sum(rD*rY) / sum(rD^2); product slope tau_i = same ratio within product i.
#      Exact identity: E3v = sum_i w_i tau_i with w_i = sum_i(rD^2) / sum(rD^2).
#      E3r = sum_i (n_i/N) tau_i;  E3p = (1/P) sum_i tau_i.
#      Gaps between them = covariance of the weights with the slopes (printed, exact).
#   4. SEs clustered by store (CR1). Product SEs clustered by store within product (HC1 if < 10 stores).
#      CI for the median product slope: multiplier bootstrap over stores (2,000 draws, seed 42).
#   Effects per +10 pp depth: uplift = 100 x (exp(0.1 tau) - 1), as in Chapter 3.
#
# CHECK VALUES: rows 4,394,583; 522 products; residual files aligned; Chapter 3 file top 12 =
#   3, 185, 182, 546, 4, 834, 835, 63, 832, 481, 144, 851 (ledger A1c).
# Expected run time: about 3-5 minutes (20 boosted fits on ~3.5 million rows; 2.6 min in Claude's 2-CPU test); memory about 2 GB.
# ---------------------------------------------------------------

import os, sys, json, time, platform
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn

VERSION = "ch6_03_depth_v1.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
CH3_FILE = r"C:\Users\info\Desktop\CPS code\ijrdm_final_product_effects_ensemble.csv"
CH3_PRODUCT_COL = None      # e.g. "product_id"  (None = detect)
CH3_EFFECT_COL = None       # e.g. "tau"         (None = detect)
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]; CH3_FILE = os.environ.get("CH6_TEST_CH3", CH3_FILE)
os.chdir(FOLDER)

CH3_TOP12 = [3, 185, 182, 546, 4, 834, 835, 63, 832, 481, 144, 851]
CH3_AVG = (7.30, 7.06, 7.53)          # Chapter 3 pooled uplift per 10 pp [95% CI], ledger A1c
TOPK = 12                              # top 2.2% of 522 products
SEED, FOLDS, NBOOT = 42, 5, 2000
HGB = dict(max_iter=100, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200,
           early_stopping=False, random_state=SEED)

LOG = open("ch6_03_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n"); LOG.flush()
def section(t):
    say(""); say("=" * 78); say(t); say("=" * 78)
CHECKS = []
def check(name, value, expected):
    ok = value == expected
    CHECKS.append({"check": name, "value": value, "expected": expected, "pass": bool(ok)})
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value}   (expected {expected})")
    return ok
def upl(t): return 100.0 * (np.exp(0.1 * np.asarray(t, dtype=float)) - 1.0)
def fmt(t, se):
    lo, hi = t - 1.96 * se, t + 1.96 * se
    return f"tau {t:+.4f} (SE {se:.4f}) = uplift {upl(t):+.2f}% [{upl(lo):+.2f}, {upl(hi):+.2f}] per 10 pp"

RES = {"script": VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "pandas": pd.__version__,
                   "numpy": np.__version__, "sklearn": sklearn.__version__, "cpus": os.cpu_count()},
       "settings": {"folds": FOLDS, "fold_groups": "store (GroupKFold)", "learner": "HistGradientBoostingRegressor",
                    "hgb": HGB, "n_boot": NBOOT, "seed": SEED, "topk": TOPK}}
say(f"{VERSION}   started {RES['started']}   (sklearn {sklearn.__version__}, {os.cpu_count()} CPUs)")
T0 = time.time()

# =============================================================================
# 1. LOAD
# =============================================================================
section("1. LOAD")
s6 = pd.read_parquet("ch6_sample.parquet", columns=["order", "product_id", "store_id"])
fe = pd.read_parquet("ch6_02_fe_residuals.parquet")
N = len(s6)
check("rows", N, 4_394_583)
check("residual file aligned with sample (same order)", bool((fe["order"].to_numpy() == s6["order"].to_numpy()).all()), True)
pid, pcode = np.unique(s6["product_id"].to_numpy(), return_inverse=True)
sid, scode = np.unique(s6["store_id"].to_numpy(), return_inverse=True)
P, G = len(pid), len(sid)
check("products", P, 522)
say(f"{N:,} rows, {P} products, {G} stores")
yr, dr = fe["r_Y"].to_numpy(), fe["r_D"].to_numpy()
XMAIN = ["r_precpt", "r_avg_temperature", "r_avg_humidity", "r_avg_wind_level", "r_activity_flag"]
XNOACT = XMAIN[:4]
say(f"Main covariates (residualised): {XMAIN}; holiday dropped (removed by the date fixed effect, "
    f"SD after FE {fe['r_holiday_flag'].std():.1e})")

# =============================================================================
# 2. CROSS-FITTED PARTIALLING OF THE COVARIATES
# =============================================================================
folds = list(GroupKFold(n_splits=FOLDS).split(np.zeros(N), groups=scode))
def crossfit(cols, label):
    X = fe[cols].to_numpy(dtype=np.float64)
    pY, pD = np.empty(N), np.empty(N)
    for k, (tr, te) in enumerate(folds, 1):
        t1 = time.time()
        pY[te] = HistGradientBoostingRegressor(**HGB).fit(X[tr], yr[tr]).predict(X[te])
        pD[te] = HistGradientBoostingRegressor(**HGB).fit(X[tr], dr[tr]).predict(X[te])
        say(f"  [{label}] fold {k}/{FOLDS}: {len(tr):,} train rows, {len(te):,} test rows, {time.time() - t1:.0f} s")
    rY, rD = yr - pY, dr - pD
    say(f"  [{label}] share of residual depth variance explained by covariates (out of fold): "
        f"{1 - rD.var() / dr.var():.5f}; of residual log-sales variance: {1 - rY.var() / yr.var():.5f}")
    return rY, rD

# =============================================================================
# 3. ESTIMATORS
# =============================================================================
def cr1(s_g):   # s_g = per-store sums of an influence function (already divided by n or by the denominator)
    return float(np.sqrt(G / (G - 1) * np.sum(s_g ** 2)))

def estimate(rY, rD, label):
    out = {}
    S_tot = float(rD @ rD)
    th_v = float(rD @ rY) / S_tot
    se_v = cr1(np.bincount(scode, weights=rD * (rY - th_v * rD), minlength=G) / S_tot)
    n_i = np.bincount(pcode, minlength=P).astype(float)
    S_i = np.bincount(pcode, weights=rD * rD, minlength=P)
    C_i = np.bincount(pcode, weights=rD * rY, minlength=P)
    tau = C_i / S_i
    phi = rD * (rY - tau[pcode] * rD) / S_i[pcode]
    A = np.bincount(pcode * G + scode, weights=phi, minlength=P * G).reshape(P, G)    # product x store sums
    nst = (np.bincount(pcode * G + scode, minlength=P * G).reshape(P, G) > 0).sum(1)
    se_cl = np.sqrt(nst / np.maximum(nst - 1, 1) * (A ** 2).sum(1))
    se_hc = np.sqrt(n_i / (n_i - 1) * np.bincount(pcode, weights=phi ** 2, minlength=P))
    se_i = np.where(nst >= 10, se_cl, se_hc)
    w_v, w_r, w_p = S_i / S_tot, n_i / N, np.full(P, 1.0 / P)
    th_r, th_p = float(w_r @ tau), float(tau.mean())
    se_r, se_p = cr1(w_r @ A), cr1(w_p @ A)
    ident = th_v - float(w_v @ tau)
    tbar = tau.mean()
    gap_vp = float(((w_v - 1 / P) * (tau - tbar)).sum()); gap_rp = float(((w_r - 1 / P) * (tau - tbar)).sum())
    out.update({"E3v": {"tau": th_v, "se": se_v}, "E3r": {"tau": th_r, "se": se_r}, "E3p": {"tau": th_p, "se": se_p},
                "identity_E3v_minus_weighted_sum": ident,
                "gap_v_minus_p": th_v - th_p, "gap_v_minus_p_cov_form": gap_vp,
                "gap_r_minus_p": th_r - th_p, "gap_r_minus_p_cov_form": gap_rp,
                "gap_v_minus_r": th_v - th_r,
                "spearman_weight_v_vs_slope": float(stats.spearmanr(w_v, tau)[0]),
                "spearman_rows_vs_slope": float(stats.spearmanr(n_i, tau)[0]),
                "weight_v_share_top10pct_products": float(np.sort(w_v)[::-1][: int(np.ceil(0.1 * P))].sum()),
                "rows_share_top10pct_products": float(np.sort(w_r)[::-1][: int(np.ceil(0.1 * P))].sum())})
    for k in ("E3v", "E3r", "E3p"):
        t, s = out[k]["tau"], out[k]["se"]
        out[k].update({"ci": [t - 1.96 * s, t + 1.96 * s], "uplift": float(upl(t)),
                       "uplift_ci": [float(upl(t - 1.96 * s)), float(upl(t + 1.96 * s))]})
    say(f"  [{label}] E3v variance-weighted : {fmt(th_v, se_v)}")
    say(f"  [{label}] E3r row-weighted      : {fmt(th_r, se_r)}")
    say(f"  [{label}] E3p product-weighted  : {fmt(th_p, se_p)}")
    say(f"  [{label}] identity check E3v - sum(w_i tau_i) = {ident:.2e}")
    say(f"  [{label}] gaps (tau scale): E3v - E3p = {th_v - th_p:+.4f} (= sum (w_i - 1/P)(tau_i - mean) = {gap_vp:+.4f}); "
        f"E3r - E3p = {th_r - th_p:+.4f} ({gap_rp:+.4f}); E3v - E3r = {th_v - th_r:+.4f}")
    say(f"  [{label}] Spearman(weight w_i, slope) = {out['spearman_weight_v_vs_slope']:+.3f}; Spearman(rows, slope) = "
        f"{out['spearman_rows_vs_slope']:+.3f}; top 10% of products hold {100 * out['weight_v_share_top10pct_products']:.1f}% "
        f"of the variance weight and {100 * out['rows_share_top10pct_products']:.1f}% of rows")
    prod = pd.DataFrame({"product_id": pid, "rows": n_i.astype(int), "stores": nst, "weight_v": w_v, "tau": tau, "se": se_i,
                         "se_type": np.where(nst >= 10, "store-clustered", "HC1"), "uplift": upl(tau),
                         "uplift_lo": upl(tau - 1.96 * se_i), "uplift_hi": upl(tau + 1.96 * se_i)})
    return out, prod, A

section("2-3. MAIN SPECIFICATION (weather + activity)")
rY, rD = crossfit(XMAIN, "main")
xlin = fe[XMAIN].to_numpy(); bY = np.linalg.lstsq(xlin, yr, rcond=None)[0]; bD = np.linalg.lstsq(xlin, dr, rcond=None)[0]
lin = float((dr - xlin @ bD) @ (yr - xlin @ bY) / ((dr - xlin @ bD) @ (dr - xlin @ bD)))
say(f"  [main] diagnostic: linear partialling instead of boosting gives E3v tau {lin:+.4f}")
MAIN, PROD, A = estimate(rY, rD, "main")
MAIN["E3v_linear_partialling_diagnostic"] = lin
del rY, rD

# =============================================================================
# 4. E4 PRODUCT SLOPES: distribution, median CI (multiplier bootstrap over stores)
# =============================================================================
section("4. E4 PRODUCT SLOPES")
tau = PROD["tau"].to_numpy()
rng = np.random.default_rng(SEED)
xi = rng.standard_normal((G, NBOOT)) * np.sqrt(G / (G - 1))
tstar = tau[:, None] + A @ xi
med = float(np.median(tau)); med_ci = np.percentile(np.median(tstar, axis=0), [2.5, 97.5])
q = np.quantile(PROD["uplift"], [.05, .25, .5, .75, .95])
sig_pos = int(((PROD["uplift_lo"] > 0)).sum()); sig_neg = int(((PROD["uplift_hi"] < 0)).sum())
say(f"Median product slope: tau {med:+.4f} [bootstrap 95% CI {med_ci[0]:+.4f}, {med_ci[1]:+.4f}] = uplift {upl(med):+.2f}% "
    f"[{upl(med_ci[0]):+.2f}, {upl(med_ci[1]):+.2f}]")
say(f"Uplift quantiles 5/25/50/75/95%: " + " / ".join(f"{v:+.2f}" for v in q))
say(f"Products with positive slope: {int((tau > 0).sum())} of {P}; CI excludes 0: {sig_pos} positive, {sig_neg} negative; "
    f"SE type: {int((PROD['se_type'] == 'HC1').sum())} products with < 10 stores use HC1")
E4 = {"median_tau": med, "median_ci": med_ci.tolist(), "median_uplift": float(upl(med)),
      "median_uplift_ci": [float(upl(med_ci[0])), float(upl(med_ci[1]))], "uplift_quantiles_5_25_50_75_95": q.tolist(),
      "n_positive": int((tau > 0).sum()), "n_ci_pos": sig_pos, "n_ci_neg": sig_neg,
      "n_hc1": int((PROD["se_type"] == "HC1").sum())}
bp = np.percentile(tstar.mean(0), [2.5, 97.5])
say(f"Cross-check: bootstrap CI of E3p (tau) [{bp[0]:+.4f}, {bp[1]:+.4f}] vs analytic "
    f"[{MAIN['E3p']['ci'][0]:+.4f}, {MAIN['E3p']['ci'][1]:+.4f}]")

# =============================================================================
# 5. COMPARISON WITH CHAPTER 3 PRODUCT EFFECTS
# =============================================================================
section("5. CHAPTER 3 PRODUCT EFFECTS")
H4 = {}
ch3 = None
if os.path.exists(CH3_FILE):
    c3 = pd.read_csv(CH3_FILE)
    say(f"Read {CH3_FILE}: {len(c3)} rows; columns {list(c3.columns)}")
    cols = {c.lower(): c for c in c3.columns}
    pc = CH3_PRODUCT_COL or cols.get("product_id") or cols.get("product") or \
         next((c for c in c3.columns if "product" in c.lower()), None)
    ec = CH3_EFFECT_COL
    if ec is None:
        for nm in ["tau", "tau_hat", "tau_pooled", "effect", "estimate", "uplift_10pct", "uplift10", "uplift", "ate"]:
            if nm in cols: ec = cols[nm]; break
    if ec is None:
        bad = ("se", "lo", "hi", "ci", "low", "upp", "rank", "count", "n_", "p_", "store", "cat", "sub")
        ec = next((c for c in c3.columns if any(k in c.lower() for k in ("tau", "uplift", "effect"))
                   and not any(b in c.lower() for b in bad) and pd.api.types.is_numeric_dtype(c3[c])), None)
    say(f"Columns used: product = {pc}, effect = {ec}  (set CH3_PRODUCT_COL / CH3_EFFECT_COL at the top to override)")
    if pc is None or ec is None:
        say("Could not identify the columns: Chapter 3 comparison skipped. Set the two names at the top and re-run.")
    else:
        ch3 = c3[[pc, ec]].rename(columns={pc: "product_id", ec: "ch3_effect"})
        top3 = ch3.sort_values("ch3_effect", ascending=False)["product_id"].head(TOPK).astype(int).tolist()
        check("Chapter 3 file: top 12 products, in order", top3, CH3_TOP12)
else:
    say(f"{CH3_FILE} not found: Chapter 3 comparison skipped (H4a and H4b not evaluated).")

if ch3 is not None:
    m = PROD.merge(ch3, on="product_id", how="inner")
    say(f"Products in both: {len(m)}")
    rho = float(stats.spearmanr(m["tau"], m["ch3_effect"])[0]); r = float(stats.pearsonr(m["tau"], m["ch3_effect"])[0])
    top_e4 = set(m.sort_values("tau", ascending=False)["product_id"].head(TOPK))
    top_c3 = set(m.sort_values("ch3_effect", ascending=False)["product_id"].head(TOPK))
    k = len(top_e4 & top_c3); M = len(m)
    p_hyp = float(stats.hypergeom.sf(k - 1, M, TOPK, TOPK))
    H4 = {"products_compared": M, "spearman": rho, "pearson": r, "top12_overlap": k,
          "top12_overlap_expected_by_chance": TOPK * TOPK / M, "top12_overlap_p_hypergeom": p_hyp,
          "top12_common": sorted(int(x) for x in top_e4 & top_c3)}
    say(f"Spearman(E4 slope, Chapter 3 effect) = {rho:.3f}; Pearson = {r:.3f}")
    say(f"Top-12 overlap: {k} of 12 (chance {TOPK * TOPK / M:.2f}); hypergeometric p = {p_hyp:.2e}; common: {H4['top12_common']}")
    PROD = PROD.merge(ch3, on="product_id", how="left")

top = PROD.sort_values("tau", ascending=False).head(TOPK)
H4["c_descriptive"] = {"top12_median_uplift": float(top["uplift"].median()), "all_mean_uplift": float(PROD["uplift"].mean()),
                       "ratio": float(top["uplift"].median() / PROD["uplift"].mean()),
                       "top12_products": top["product_id"].astype(int).tolist()}
say(f"E4 top 12 (in-sample): {H4['c_descriptive']['top12_products']}")
say(f"H4c (descriptive only): median uplift of E4's top 12 = {H4['c_descriptive']['top12_median_uplift']:+.2f}% vs mean of all "
    f"products {H4['c_descriptive']['all_mean_uplift']:+.2f}% (ratio {H4['c_descriptive']['ratio']:.2f})")

# =============================================================================
# 6. SENSITIVITY: activity flag out
# =============================================================================
section("6. SENSITIVITY: ACTIVITY FLAG OUT (weather only)")
rY, rD = crossfit(XNOACT, "no activity")
NOACT, PROD_NA, _ = estimate(rY, rD, "no activity")
del rY, rD
NOACT["spearman_slopes_main_vs_noact"] = float(stats.spearmanr(PROD["tau"], PROD_NA["tau"])[0])
say(f"  Spearman of product slopes, main vs no activity: {NOACT['spearman_slopes_main_vs_noact']:.3f}")

# =============================================================================
# 7. PRE-REGISTERED DECISIONS
# =============================================================================
section("7. PRE-REGISTERED DECISIONS (design v2, approved 23 Oct 2026)")
D = {}
D["H1_E3v"] = MAIN["E3v"]["ci"][0] > 0
D["H1_E3r"] = MAIN["E3r"]["ci"][0] > 0
D["H1_E3p"] = MAIN["E3p"]["ci"][0] > 0
D["H1_E4_median"] = E4["median_ci"][0] > 0
lo, hi = MAIN["E3p"]["uplift_ci"]
D["H3_E3p_CI_overlaps_ch3"] = (lo <= CH3_AVG[2]) and (hi >= CH3_AVG[1])
if H4.get("spearman") is not None:
    D["H4a_spearman_ge_0.5"] = H4["spearman"] >= 0.5
    D["H4b_top12_overlap_p_lt_0.05"] = H4["top12_overlap_p_hypergeom"] < 0.05
for k_, v_ in D.items():
    say(f"  {k_:32s}: {'SUPPORTED' if v_ else 'NOT SUPPORTED'}")
say(f"  H3 detail: E3p uplift [{lo:+.2f}, {hi:+.2f}] vs Chapter 3 [{CH3_AVG[1]}, {CH3_AVG[2]}]; "
    f"weighting gaps E3p - E3r = {upl(MAIN['E3p']['tau']) - upl(MAIN['E3r']['tau']):+.2f} pp, "
    f"E3r - E3v = {upl(MAIN['E3r']['tau']) - upl(MAIN['E3v']['tau']):+.2f} pp (uplift scale)")
say("  H4c: descriptive only (not a test), see section 5.")
say("  H1 is completed by scripts 04 (E1a-E1c) and 05 (E1d, E2).")

# =============================================================================
# 8. SAVE
# =============================================================================
section("8. SAVE")
PROD.to_csv("ch6_03_product_slopes.csv", index=False, encoding="utf-8-sig")
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o
RES.update({"main": MAIN, "E4": E4, "H4": H4, "no_activity": NOACT, "decisions": D, "checks": CHECKS,
            "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
json.dump(clean(RES), open("ch6_03_results.json", "w", encoding="utf-8"), indent=2)
say(f"Saved ch6_03_product_slopes.csv, ch6_03_results.json, ch6_03_log.txt in {FOLDER}")
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL.  "
    f"Run time {RES['minutes']} min.  Send ch6_03_log.txt back.")
LOG.close()