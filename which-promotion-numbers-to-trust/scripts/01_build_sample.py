# -*- coding: utf-8 -*-
"""
Created on Fri Oct 23 21:40:05 2026

@author: info
"""

# ch6_01_harmonise_v1.py   (version 1, 23 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 01: data load, the one coding used in Chapter 6, the analysis sample,
# and the "one dataset, three lenses" harmonisation table (Table 6.1).
# NO ESTIMATION. Nothing in this script tests a hypothesis of the design (ch6-design-v2).
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN (Anaconda Prompt):
#     cd "C:\Users\info\Desktop\PILLAR 3\chapter6"
#     python ch6_01_harmonise_v1.py
#
# INPUTS (read where they are, not copied):
#     C:\Users\info\Desktop\CPS code\freshretail_train_523.csv     90-day panel (Chapters 3 and 4)
#     C:\Users\info\Desktop\CCPE correction\eval_cache.pkl          7-day evaluation split (Chapters 4 and 5)
#         (if the .pkl is missing it reads C:\Users\info\Desktop\eval_split FreshRetailNet-50K.xlsx, ~2 min;
#          if both are missing, the evaluation-split checks are skipped and everything else still runs)
#
# OUTPUTS (this folder):
#     ch6_sample.parquet         Chapter 6 analysis sample S6, in stream order (ch6_sample.pkl if pyarrow is missing).
#                                All later Chapter 6 scripts read this file.
#     ch6_01_harmonisation.csv   Table 6.1: one row per analysis (reported values + counts re-derived here)
#     ch6_01_harmonisation.md    the same table transposed (lenses as columns), for reading
#     ch6_01_results.json        every number printed, for the Chapter 6 ledger
#     ch6_01_log.txt             everything printed on screen  <-- send me this file
#
# CODING (ch6-design-v2, fixed):
#     R = discount field = price ratio (1.0 = full price).  R == 0 rows dropped.  R > 1 treated as full price.
#     D = max(0, 1 - R) (depth);  T = 1{R < 1} (any discount);  T10 = 1{R <= 0.9} (markdown >= 10%).
#     Y = log(1 + sale_amount).  Same-day stock (stock_hour6_22_cnt) is post-treatment: kept in the file
#     only to reproduce Chapter 5 later (E5), never used as a covariate.
#     Products re-checked after dropping R == 0: >= 30 discounted and >= 30 full-price rows (Chapter 3 rule).
#     Stream order = date, then original file order (identical to Chapter 4).
#
# CHECK VALUES: printed as PASS / FAIL against claude/ijrdm-final-results.md (Ch 3),
#     claude/ccpe-code-audit.md (Ch 4) and claude/thesis-ch5-draft.md (Ch 5). A FAIL is not an error
#     in the script by itself: send me the log and we look at it before going further.
# Expected run time: 2-5 minutes.
# ---------------------------------------------------------------

import os, sys, json, time, platform
import numpy as np
import pandas as pd

VERSION = "ch6_01_harmonise_v1.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
TRAIN = r"C:\Users\info\Desktop\CPS code\freshretail_train_523.csv"
EVAL_CACHE = r"C:\Users\info\Desktop\CCPE correction\eval_cache.pkl"
EVAL_XLSX = r"C:\Users\info\Desktop\eval_split FreshRetailNet-50K.xlsx"
if os.environ.get("CH6_TEST"):            # used only by Claude to test the script on synthetic data
    FOLDER = os.environ["CH6_TEST_FOLDER"]; TRAIN = os.environ["CH6_TEST_TRAIN"]
    EVAL_CACHE = os.environ.get("CH6_TEST_EVAL", ""); EVAL_XLSX = ""
os.makedirs(FOLDER, exist_ok=True)
os.chdir(FOLDER)

LOG = open("ch6_01_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\n"); LOG.flush()

RES = {"script": VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0],
                   "pandas": pd.__version__, "numpy": np.__version__},
       "inputs": {"train": TRAIN, "eval_cache": EVAL_CACHE, "eval_xlsx": EVAL_XLSX}}
CHECKS = []

def check(name, value, expected, nd=None):
    """PASS if value == expected (counts) or round(value, nd) == round(expected, nd)."""
    if value is None:
        ok = False
    elif nd is None:
        ok = value == expected
    else:
        ok = round(float(value), nd) == round(float(expected), nd)
    CHECKS.append({"check": name, "value": value, "expected": expected, "pass": bool(ok)})
    v = f"{value:,}" if isinstance(value, (int, np.integer)) else (f"{value:.{nd}f}" if nd is not None and value is not None else str(value))
    e = f"{expected:,}" if isinstance(expected, (int, np.integer)) else (f"{expected:.{nd}f}" if nd is not None else str(expected))
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {v}   (expected {e})")
    return ok

def pct(x): return 100.0 * float(x)

def section(title):
    say(""); say("=" * 78); say(title); say("=" * 78)

def within_product_diff(values, treat, prod):
    """Row-weighted average over products of [mean(values | T=1) - mean(values | T=0)] within each product.
    Only products observed in both states enter. Returns (difference, number of products used)."""
    d = pd.DataFrame({"v": values, "t": treat.astype(int), "p": prod})
    m = d.groupby(["p", "t"])["v"].mean().unstack()
    n = d.groupby("p").size()
    if 0 not in m.columns or 1 not in m.columns:
        return float("nan"), 0
    ok = m[0].notna() & m[1].notna()
    diff = (m[1] - m[0])[ok]; w = n[ok]
    return float((diff * w).sum() / w.sum()), int(ok.sum())

say(f"{VERSION}   started {RES['started']}")
say(f"Python {RES['machine']['python']}, pandas {pd.__version__}, numpy {np.__version__}")

# =============================================================================
# 1. LOAD THE 90-DAY PANEL
# =============================================================================
section("1. LOAD THE 90-DAY PANEL (Chapter 3 file)")
if not os.path.exists(TRAIN):
    sys.exit(f"File not found: {TRAIN}")
cols_file = pd.read_csv(TRAIN, nrows=0).columns.tolist()
REQUIRED = ["dt", "product_id", "store_id", "sale_amount", "discount", "holiday_flag", "activity_flag",
            "precpt", "avg_temperature", "avg_humidity", "avg_wind_level", "first_category_id"]
OPTIONAL = ["city_id", "second_category_id", "third_category_id", "management_group_id", "stock_hour6_22_cnt"]
missing = [c for c in REQUIRED if c not in cols_file]
say(f"Columns in file ({len(cols_file)}): {cols_file}")
if missing:
    sys.exit(f"Required columns missing: {missing}")
use = [c for c in REQUIRED + OPTIONAL if c in cols_file]
not_used = [c for c in cols_file if c not in use]
say(f"Columns not used: {not_used if not_used else 'none'}")
RES["columns_in_file"] = cols_file; RES["columns_not_used"] = not_used

t0 = time.time()
df = pd.read_csv(TRAIN, usecols=use, low_memory=False)
df["order"] = np.arange(len(df), dtype=np.int64)          # original file order (for the stream order)
df["dt"] = pd.to_datetime(df["dt"])
say(f"Loaded {len(df):,} rows in {time.time() - t0:.0f} s")

n_file = int(len(df))
check("rows in file", n_file, 4_406_490)
check("columns in file", len(cols_file), 17)
check("products in file", int(df["product_id"].nunique()), 523)
check("stores in file", int(df["store_id"].nunique()), 898)
if "city_id" in df: check("cities in file", int(df["city_id"].nunique()), 18)
check("first date", str(df["dt"].min().date()), "2024-03-28")
check("last date", str(df["dt"].max().date()), "2024-06-25")
check("days", int(df["dt"].nunique()), 90)
RES["file"] = {"rows": n_file, "products": int(df["product_id"].nunique()), "stores": int(df["store_id"].nunique()),
               "first_date": str(df["dt"].min().date()), "last_date": str(df["dt"].max().date()),
               "days": int(df["dt"].nunique())}

# =============================================================================
# 2. ONE CODING AND THE ANALYSIS SAMPLE S6
# =============================================================================
section("2. ONE CODING AND THE ANALYSIS SAMPLE S6")
R_all = df["discount"].astype(float)
say(f"Price ratio R in file: min {R_all.min():.4f}, max {R_all.max():.4f}, mean {R_all.mean():.4f}, median {R_all.median():.4f}")
n_zero = int((R_all == 0).sum()); n_neg = int((R_all < 0).sum()); n_above = int((R_all > 1).sum())
check("rows with R == 0 (dropped)", n_zero, 11_539)
check("rows with R > 1 (treated as full price)", n_above, 34)
if n_neg: say(f"  WARNING: {n_neg:,} rows with R < 0")
df = df[R_all > 0].copy()

# Chapter 4 full-sample run used exactly these rows (all 523 products), in date order
n_ch4full = int(len(df))
check("rows after dropping R == 0 (= Chapter 4 full-sample events)", n_ch4full, 4_394_951)
RANY_ch4 = float((df["discount"] < 1).mean()); R10_ch4 = float((df["discount"] <= 0.9).mean())
check("Ch 4 full sample: share treated, any discount (%)", pct(RANY_ch4), 51.2, nd=1)
check("Ch 4 full sample: share treated, markdown >= 10% (%)", pct(R10_ch4), 35.3, nd=1)

# 30/30 re-check (Chapter 3 rule)
g = pd.DataFrame({"p": df["product_id"].to_numpy(),
                  "disc": (df["discount"] < 1).to_numpy(), "full": (df["discount"] >= 1).to_numpy()}).groupby("p").sum()
fail = g[(g["disc"] < 30) | (g["full"] < 30)]
excl_products = [int(p) for p in fail.index]
excl_rows = int(df["product_id"].isin(excl_products).sum())
say(f"Products failing the 30/30 re-check: {excl_products}  "
    f"(discounted rows {fail['disc'].tolist()}, full-price rows {fail['full'].tolist()}; {excl_rows:,} rows)")
check("products excluded by the 30/30 re-check", len(excl_products), 1)
check("excluded product id", excl_products[0] if len(excl_products) == 1 else None, 267)
check("rows of the excluded product", excl_rows, 368)
df = df[~df["product_id"].isin(excl_products)].copy()

# Variables
R = df["discount"].astype(float).to_numpy()
df["R"] = R
df["D"] = np.clip(1.0 - R, 0.0, None)
df["T"] = (R < 1).astype(np.int8)
df["T10"] = (R <= 0.9).astype(np.int8)
df["Y"] = np.log1p(df["sale_amount"].astype(float))

# Stream order: date, then original file order (same as Chapter 4)
df = df.sort_values(["dt", "order"], kind="mergesort").reset_index(drop=True)
day0 = df["dt"].min()
df["day"] = ((df["dt"] - day0).dt.days).astype(np.int16)
df["week"] = (df["day"] // 7).astype(np.int16)
df["month"] = df["dt"].dt.month.astype(np.int8)
df["dow"] = df["dt"].dt.dayofweek.astype(np.int8)

N = int(len(df)); P = int(df["product_id"].nunique())
T = df["T"].to_numpy(); D = df["D"].to_numpy(); S = df["sale_amount"].astype(float).to_numpy()
say("")
say("Analysis sample S6 (identical to Chapter 3's analytical sample):")
check("S6 rows", N, 4_394_583)
check("S6 products", P, 522)
check("S6 stores", int(df["store_id"].nunique()), 898)
if "city_id" in df: check("S6 cities", int(df["city_id"].nunique()), 18)
check("S6 share of rows discounted, T (%)", pct(T.mean()), 51.22, nd=2)
check("S6 mean depth when discounted (%)", pct(D[T == 1].mean()), 16.51, nd=2)
check("S6 median depth when discounted (%)", pct(np.median(D[T == 1])), 14.30, nd=2)
check("S6 SD of depth D (before fixed effects)", float(D.std(ddof=1)), 0.1150, nd=4)
check("S6 share of rows with zero sales (%)", pct((S == 0).mean()), 4.44, nd=2)
check("S6 mean sales per row", float(S.mean()), 0.9576, nd=4)
say(f"  S6 share markdown >= 10%, T10: {pct(df['T10'].mean()):.2f}%   "
    f"mean Y = log(1+sales): {df['Y'].mean():.4f}   rows with R > 1 kept as full price: {int((R > 1).sum())}")
RES["S6"] = {"rows": N, "products": P, "stores": int(df["store_id"].nunique()),
             "cities": int(df["city_id"].nunique()) if "city_id" in df else None,
             "excluded_products": excl_products, "excluded_rows": excl_rows,
             "rows_R_zero_dropped": n_zero, "rows_R_above_1_full_price": n_above,
             "share_T": float(T.mean()), "share_T10": float(df["T10"].mean()),
             "depth_mean_when_T": float(D[T == 1].mean()), "depth_median_when_T": float(np.median(D[T == 1])),
             "depth_sd": float(D.std(ddof=1)), "share_zero_sales": float((S == 0).mean()),
             "mean_sales": float(S.mean()), "mean_Y": float(df["Y"].mean()),
             "first_date": str(df["dt"].min().date()), "last_date": str(df["dt"].max().date())}
RES["ch4_full_sample_rederived"] = {"rows": n_ch4full, "share_any": RANY_ch4, "share_md10": R10_ch4}

# =============================================================================
# 3. DESCRIPTIVE DIAGNOSTICS: HOW THE THREE LENSES DIFFER (no estimation)
# =============================================================================
section("3. DESCRIPTIVE DIAGNOSTICS ON S6 (how the three lenses differ; no estimation)")
prod = df["product_id"].to_numpy(); store = df["store_id"].to_numpy()
DIAG = {}

# 3a. Weighting: rows per product (row-weighted vs product-weighted averages)
rpp = pd.Series(prod).value_counts()
q = rpp.quantile([0, .25, .5, .75, 1]).to_numpy()
top10 = rpp.sort_values(ascending=False).iloc[: int(np.ceil(0.10 * len(rpp)))]
DIAG["rows_per_product"] = {"min": int(q[0]), "p25": float(q[1]), "median": float(q[2]), "p75": float(q[3]), "max": int(q[4]),
                            "share_rows_largest_10pct_products": float(top10.sum() / N),
                            "products_with_at_least_1500_rows": int((rpp >= 1500).sum())}
say("3a. Rows per product (Chapter 3's forests use <= 300 rows per product per forest, i.e. about equal weight")
say("    per product; streaming and pooled estimators weight every row equally):")
say(f"    min {int(q[0]):,}, P25 {q[1]:,.0f}, median {q[2]:,.0f}, P75 {q[3]:,.0f}, max {int(q[4]):,}")
say(f"    largest 10% of products ({len(top10)}) hold {100*top10.sum()/N:.1f}% of rows; "
    f"products with >= 1,500 rows: {int((rpp >= 1500).sum())} of {P}")

# 3b. Overlap: within-product and within product x store treatment variation
sh = pd.Series(T).groupby(prod).mean()
cell = pd.DataFrame({"p": prod, "s": store, "t": T})
cg = cell.groupby(["p", "s"])["t"].agg(["mean", "size"])
both = (cg["mean"] > 0) & (cg["mean"] < 1)
DIAG["overlap"] = {"product_share_T_p05": float(sh.quantile(.05)), "product_share_T_median": float(sh.median()),
                   "product_share_T_p95": float(sh.quantile(.95)),
                   "products_share_T_in_0.1_0.9": int(((sh >= .1) & (sh <= .9)).sum()),
                   "product_store_cells": int(len(cg)), "cells_with_both_states": int(both.sum()),
                   "share_rows_in_cells_with_both_states": float(cg.loc[both, "size"].sum() / N)}
say("3b. Overlap. Share of a product's rows that are discounted, across products:")
say(f"    P5 {sh.quantile(.05):.3f}, median {sh.median():.3f}, P95 {sh.quantile(.95):.3f}; "
    f"products with share in [0.1, 0.9]: {DIAG['overlap']['products_share_T_in_0.1_0.9']} of {P}")
say(f"    product x store cells: {len(cg):,}; with both states: {int(both.sum()):,} "
    f"({100*both.mean():.1f}% of cells, {100*DIAG['overlap']['share_rows_in_cells_with_both_states']:.1f}% of rows)")

# 3c. Depth among discounted rows
Dd = D[T == 1]
dq = np.quantile(Dd, [.05, .25, .5, .75, .95])
DIAG["depth_when_T"] = {"p05": float(dq[0]), "p25": float(dq[1]), "p50": float(dq[2]), "p75": float(dq[3]), "p95": float(dq[4]),
                        "share_ge_0.10": float((Dd >= 0.10 - 1e-12).mean())}
say(f"3c. Depth among discounted rows: P5 {dq[0]:.3f}, P25 {dq[1]:.3f}, median {dq[2]:.3f}, P75 {dq[3]:.3f}, P95 {dq[4]:.3f}; "
    f"share with depth >= 0.10: {100*DIAG['depth_when_T']['share_ge_0.10']:.1f}%")

# 3d. Selection on positive sales (Chapter 5 kept only rows with sales > 0)
pos = (S > 0).astype(float)
raw_pos = (float(pos[T == 1].mean()), float(pos[T == 0].mean()))
wp, npos = within_product_diff(pos, T, prod)
DIAG["positive_sales"] = {"share_pos_T1": raw_pos[0], "share_pos_T0": raw_pos[1],
                          "raw_difference_pp": 100 * (raw_pos[0] - raw_pos[1]),
                          "within_product_difference_pp": 100 * wp, "products_used": npos}
say("3d. Share of rows with positive sales, discounted vs full price (Chapter 5 kept only positive-sales rows):")
say(f"    raw: {100*raw_pos[0]:.2f}% vs {100*raw_pos[1]:.2f}% (difference {100*(raw_pos[0]-raw_pos[1]):+.2f} pp); "
    f"within product: {100*wp:+.2f} pp ({npos} products)")

# 3e. Same-day stock (post-treatment; Chapter 5 adjusted for it)
if "stock_hour6_22_cnt" in df:
    st = df["stock_hour6_22_cnt"].astype(float).to_numpy()
    ws, nst = within_product_diff(st, T, prod)
    DIAG["same_day_stock"] = {"mean_stockout_hours_T1": float(st[T == 1].mean()), "mean_stockout_hours_T0": float(st[T == 0].mean()),
                              "within_product_difference_hours": ws, "products_used": nst}
    say("3e. Same-day stock-out hours (6:00-22:00), discounted vs full price (Chapter 5 adjusted for stock):")
    say(f"    raw: {st[T == 1].mean():.3f} vs {st[T == 0].mean():.3f} hours; within product: {ws:+.3f} hours ({nst} products)")
else:
    say("3e. stock_hour6_22_cnt not in the file: skipped")

# 3f. Time composition (streaming estimates mix changes in effect with changes in who is discounted)
mon = df.groupby("month").agg(rows=("T", "size"), share_T=("T", "mean"), mean_Y=("Y", "mean"))
mon["mean_depth_when_T"] = df[df["T"] == 1].groupby("month")["D"].mean()
DIAG["by_month"] = {int(k): {kk: float(vv) for kk, vv in v.items()} for k, v in mon.to_dict("index").items()}
say("3f. By month: rows, share discounted, mean depth when discounted, mean log(1+sales)")
for m_, r_ in mon.iterrows():
    say(f"    month {int(m_)}: rows {int(r_['rows']):,}  share T {100*r_['share_T']:.2f}%  "
        f"depth {100*r_['mean_depth_when_T']:.2f}%  mean Y {r_['mean_Y']:.4f}")
RES["diagnostics_S6"] = DIAG

# =============================================================================
# 4. EVALUATION SPLIT (Chapter 4 main analysis; Chapter 5 retail case study)
# =============================================================================
section("4. EVALUATION SPLIT: re-derive the samples of Chapter 4 (main) and Chapter 5 (retail)")
ev = None
if EVAL_CACHE and os.path.exists(EVAL_CACHE):
    ev = pd.read_pickle(EVAL_CACHE); say(f"Read {EVAL_CACHE}")
elif EVAL_XLSX and os.path.exists(EVAL_XLSX):
    say(f"Reading {EVAL_XLSX} (about 2 minutes)"); ev = pd.read_excel(EVAL_XLSX)
else:
    say("Evaluation split not found: section skipped (the rest of the script is unaffected).")
EV = {}
if ev is not None:
    ev["dt"] = pd.to_datetime(ev["dt"])
    Re = ev["discount"].astype(float)
    check("eval: rows in file", int(len(ev)), 350_000)
    check("eval: rows with R == 0", int((Re == 0).sum()), 1_300)
    check("eval: first date", str(ev["dt"].min().date()), "2024-06-26")
    check("eval: last date", str(ev["dt"].max().date()), "2024-07-02")
    e4 = ev[Re > 0]
    check("Ch 4 eval: events after dropping R == 0", int(len(e4)), 348_700)
    check("Ch 4 eval: products", int(e4["product_id"].nunique()), 863)
    check("Ch 4 eval: share any discount (%)", pct((e4["discount"] < 1).mean()), 49.30, nd=2)
    check("Ch 4 eval: share markdown >= 10% (%)", pct((e4["discount"] <= 0.9).mean()), 31.90, nd=2)
    EV["ch4_eval"] = {"rows_raw": int(len(ev)), "rows_R_zero": int((Re == 0).sum()), "events": int(len(e4)),
                      "products": int(e4["product_id"].nunique()), "rows_R_above_1": int((Re > 1).sum()),
                      "share_any": float((e4["discount"] < 1).mean()), "share_md10": float((e4["discount"] <= 0.9).mean())}
    # Chapter 5: transactions with non-zero sales. Two candidate bases; report which one matches 335,437.
    say("")
    say("Chapter 5 retail sample = transactions with non-zero sales (reported: 335,437; no discount 168,153; discounted 167,284).")
    cand = {"all rows, sales > 0": ev[ev["sale_amount"] > 0],
            "R > 0 rows, sales > 0": e4[e4["sale_amount"] > 0]}
    EV["ch5_candidates"] = {}
    match = None
    for name, c in cand.items():
        Rc = c["discount"].astype(float)
        r = {"rows": int(len(c)), "no_discount_R_eq_1": int((Rc == 1).sum()), "no_discount_R_ge_1": int((Rc >= 1).sum()),
             "discounted_0_lt_R_lt_1": int(((Rc < 1) & (Rc > 0)).sum()), "R_zero": int((Rc == 0).sum()),
             "products": int(c["product_id"].nunique())}
        EV["ch5_candidates"][name] = r
        say(f"  {name:22s}: rows {r['rows']:,}; R == 1: {r['no_discount_R_eq_1']:,}; R >= 1: {r['no_discount_R_ge_1']:,}; "
            f"0 < R < 1: {r['discounted_0_lt_R_lt_1']:,}; R == 0: {r['R_zero']:,}; products {r['products']}")
        if r["rows"] == 335_437 and match is None: match = name
    say(f"  -> base that matches 335,437: {match if match else 'NONE (to be resolved with the Chapter 5 script)'}")
    EV["ch5_base_matching"] = match
    c5 = cand[match] if match else cand["R > 0 rows, sales > 0"]
    R5 = c5["discount"].astype(float).to_numpy()
    check("Ch 5: transactions with non-zero sales", int(len(c5)), 335_437)
    check("Ch 5: no discount (W = 0, i.e. R >= 1)", int((R5 >= 1).sum()), 168_153)
    check("Ch 5: discounted (W > 0)", int((R5 < 1).sum()), 167_284)
    W5 = np.clip(1 - R5[R5 < 1], 0, None)
    check("Ch 5: depth P5 among discounted", float(np.quantile(W5, .05)), 0.008, nd=3)
    check("Ch 5: depth P95 among discounted", float(np.quantile(W5, .95)), 0.375, nd=3)
    EV["ch5_sample"] = {"rows": int(len(c5)), "no_discount": int((R5 >= 1).sum()), "discounted": int((R5 < 1).sum()),
                        "depth_p05": float(np.quantile(W5, .05)), "depth_p95": float(np.quantile(W5, .95)),
                        "products": int(c5["product_id"].nunique())}
    # Lens diagnostics on the evaluation split (the slice Chapters 4 and 5 share)
    Te = (e4["discount"] < 1).astype(int).to_numpy(); Se = e4["sale_amount"].astype(float).to_numpy()
    pe = (Se > 0).astype(float)
    wpe, npe = within_product_diff(pe, Te, e4["product_id"].to_numpy())
    EV["positive_sales"] = {"share_pos_T1": float(pe[Te == 1].mean()), "share_pos_T0": float(pe[Te == 0].mean()),
                            "within_product_difference_pp": 100 * wpe, "products_used": npe}
    say(f"  eval split, share with positive sales, discounted vs full price: {100*pe[Te == 1].mean():.2f}% vs "
        f"{100*pe[Te == 0].mean():.2f}%; within product {100*wpe:+.2f} pp ({npe} products)")
    if "stock_hour6_22_cnt" in e4:
        ste = e4["stock_hour6_22_cnt"].astype(float).to_numpy()
        wse, nse = within_product_diff(ste, Te, e4["product_id"].to_numpy())
        EV["same_day_stock"] = {"mean_T1": float(ste[Te == 1].mean()), "mean_T0": float(ste[Te == 0].mean()),
                                "within_product_difference_hours": wse, "products_used": nse}
        say(f"  eval split, stock-out hours, discounted vs full price: {ste[Te == 1].mean():.3f} vs {ste[Te == 0].mean():.3f}; "
            f"within product {wse:+.3f} hours ({nse} products)")
    del ev, e4
RES["eval_split"] = EV

# =============================================================================
# 5. TABLE 6.1  ONE DATASET, THREE LENSES
# =============================================================================
section("5. TABLE 6.1  ONE DATASET, THREE LENSES")
ev4 = EV.get("ch4_eval", {}); ev5 = EV.get("ch5_sample", {})
POST = "same-day stock (stock-out hours)"
ROWS = [
 dict(id="Ch3-depth", chapter="3", lens="Explanation, tau(x)", data="90-day training panel", period="28 Mar-25 Jun 2024",
      unit="store-product-day", n_reported="4,394,583 (forest sample 156,600; <= 300 rows per product per forest)",
      products_reported="522", sample_rules="R = 0 dropped; R > 1 = full price; >= 30 discounted and >= 30 full-price rows per product",
      treatment="depth D = 1 - R (continuous)", outcome="log(1 + sales)",
      estimand="average effect of depth; about equal weight per product (forest subsample)",
      estimator="causal forest (grf 2.6.1), orthogonalised score; 5-forest ensemble, doubly robust scores",
      adjustment="product, store, date fixed effects removed exactly; weather (4), holiday, activity, category (3 levels)",
      post_treatment_vars="none", overlap_rule="not applicable (continuous); 30/30 rule", se="clustered by store",
      reported="tau 0.7045 (SE 0.0112) per unit depth = +7.30% [7.06, 7.53] per 10 pp", source="ijrdm-final-results.md, A1c",
      n_rederived=N, products_rederived=P),
 dict(id="Ch3-binary", chapter="3", lens="Explanation (robustness)", data="90-day training panel", period="28 Mar-25 Jun 2024",
      unit="store-product-day", n_reported="4,394,583 (forest sample 156,600)", products_reported="522", sample_rules="as Ch3-depth",
      treatment="T = 1{R < 1}", outcome="log(1 + sales)", estimand="average effect of any discount; about equal weight per product",
      estimator="causal forest (grf), same settings as the main forest", adjustment="as Ch3-depth", post_treatment_vars="none",
      overlap_rule="none", se="clustered by store", reported="0.1194 (SE 0.0032) = +12.69% [11.99, 13.39]",
      source="ijrdm-final-results.md, A2", n_rederived=N, products_rederived=P),
 dict(id="Ch4-eval", chapter="4", lens="Execution, tau(t)", data="7-day evaluation split", period="26 Jun-2 Jul 2024",
      unit="store-product-day event", n_reported="348,700 events (154,622 scored)", products_reported="863",
      sample_rules="R = 0 dropped", treatment="T = 1{R < 1}", outcome="sales units and log(1 + sales)",
      estimand="average effect in the overlap population (0.1 <= online propensity <= 0.9), after 10,000-event warm-up; equal weight per scored event",
      estimator="CausalStream CS-RLS: online AIPW, predict-then-learn", 
      adjustment="48 covariates: weather (4), holiday, activity, top-category and day-of-week dummies, past-only product and store mean sales, past-only product discount share; no product or store identity",
      post_treatment_vars="none", overlap_rule="0.1-0.9 (online)", se="Welford; clustered by store",
      reported="+0.2541 units (SE 0.0079; store-clustered 0.0092); log +0.1366 = +14.6%", source="ccpe-code-audit.md, re-run v2 and two-node run",
      n_rederived=ev4.get("events", ""), products_rederived=ev4.get("products", "")),
 dict(id="Ch4-full", chapter="4", lens="Execution, tau(t)", data="90-day training panel", period="28 Mar-25 Jun 2024",
      unit="store-product-day event", n_reported="4,394,951 events (1,732,728 scored, 39.4%)", products_reported="523 (includes product 267, never discounted)",
      sample_rules="R = 0 dropped", treatment="T = 1{R < 1}", outcome="sales units and log(1 + sales)",
      estimand="as Ch4-eval", estimator="as Ch4-eval",
      adjustment="45 covariates (same definitions as Ch4-eval)", post_treatment_vars="none", overlap_rule="0.1-0.9 (online)",
      se="Welford, not clustered", reported="log +0.1241 (SE 0.0005) = +13.2% [13.10, 13.33]; units +0.2608 (SE 0.0013)",
      source="ccpe-code-audit.md, full-sample run", n_rederived=n_ch4full, products_rederived=P + len(excl_products)),
 dict(id="Ch4-full-md10", chapter="4", lens="Execution (sensitivity)", data="90-day training panel", period="28 Mar-25 Jun 2024",
      unit="store-product-day event", n_reported="4,394,951 events (852,252 scored, 19.4%)", products_reported="523",
      sample_rules="R = 0 dropped", treatment="T10 = 1{R <= 0.9}", outcome="sales units and log(1 + sales)", estimand="as Ch4-eval",
      estimator="as Ch4-eval", adjustment="as Ch4-full", post_treatment_vars="none", overlap_rule="0.1-0.9 (online)",
      se="Welford, not clustered", reported="log +0.0768 (SE 0.0008) = +8.0%; units +0.1845 (SE 0.0020)",
      source="ccpe-code-audit.md, full-sample run", n_rederived=n_ch4full, products_rederived=P + len(excl_products)),
 dict(id="Ch5-extensive", chapter="5", lens="Adaptation (retail case study)", data="7-day evaluation split", period="26 Jun-2 Jul 2024",
      unit="transaction with non-zero sales", n_reported="335,437", products_reported="not reported",
      sample_rules="sales > 0 only", treatment="any discount, A = 1{W > 0}, W = 1 - R", outcome="log(1 + sales)",
      estimand="average effect among transactions with positive sales",
      estimator="AIPW (propensity clipped to [0.05, 0.95])",
      adjustment="7 contextual variables: stock level, precipitation, temperature, humidity, wind, holiday, activity; no product, store or category identity",
      post_treatment_vars=POST + "; selection on sales > 0", overlap_rule="clipping only", se="300 bootstrap replications",
      reported="+19.7% [19.2, 20.2]", source="thesis-ch5-draft.md 5.6 (revised KBS manuscript)",
      n_rederived=ev5.get("rows", ""), products_rederived=ev5.get("products", "")),
 dict(id="Ch5-intensive", chapter="5", lens="Adaptation (retail case study)", data="7-day evaluation split", period="26 Jun-2 Jul 2024",
      unit="discounted transaction with non-zero sales", n_reported="167,284", products_reported="not reported",
      sample_rules="sales > 0 and W > 0", treatment="depth W (continuous)", outcome="log(1 + sales)",
      estimand="dose-response among discounted transactions; contrast P5 -> P95 of W (0.008 -> 0.375)",
      estimator="dose-response with a cubic B-spline basis (6 knots); linear specification as comparison",
      adjustment="as Ch5-extensive", post_treatment_vars=POST + "; selection on sales > 0", overlap_rule="not applicable",
      se="300 bootstrap replications", reported="spline -26.7% [-27.5, -25.9]; linear +34.2%",
      source="thesis-ch5-draft.md 5.6", n_rederived=ev5.get("discounted", ""), products_rederived=""),
 dict(id="Ch6-reference", chapter="6", lens="Reconciliation (this chapter)", data="90-day training panel (S6)", period="28 Mar-25 Jun 2024",
      unit="store-product-day", n_reported="(this script)", products_reported="(this script)",
      sample_rules="as Ch3-depth (identical sample)", treatment="T = 1{R < 1}; T10 = 1{R <= 0.9}; D = max(0, 1 - R)",
      outcome="log(1 + sales); units as secondary",
      estimand="each estimate labelled by its weight: all rows, overlap population, product-weighted, variance-weighted (PLR); product slopes",
      estimator="cross-fitted AIPW; DML partially linear on fixed-effect residuals; CausalStream",
      adjustment="product, store, date identity (fixed effects or out-of-fold / past-only encodings); weather (4), holiday, activity (both ways); category",
      post_treatment_vars="none (same-day stock and sales > 0 used only to reproduce Ch 5)", overlap_rule="reported with and without 0.1-0.9",
      se="clustered by store", reported="(Chapter 6 ledger)", source="ch6-design-v2.md", n_rederived=N, products_rederived=P),
]
tab = pd.DataFrame(ROWS)
tab.to_csv("ch6_01_harmonisation.csv", index=False, encoding="utf-8-sig")
md = ["| Attribute | " + " | ".join(tab["id"]) + " |", "|---|" + "---|" * len(tab)]
for col in [c for c in tab.columns if c != "id"]:
    md.append(f"| {col} | " + " | ".join(str(v).replace("|", "/") for v in tab[col]) + " |")
open("ch6_01_harmonisation.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
say(f"Wrote ch6_01_harmonisation.csv and ch6_01_harmonisation.md ({len(tab)} analyses)")
for r_ in ROWS:
    say(f"  {r_['id']:15s} rows re-derived here: {r_['n_rederived']}   reported: {r_['n_reported']}")

# =============================================================================
# 6. SAVE THE ANALYSIS SAMPLE AND THE RESULTS
# =============================================================================
section("6. SAVE")
keep = ["order", "dt", "day", "week", "month", "dow", "product_id", "store_id"] + \
       [c for c in ["city_id", "management_group_id", "first_category_id", "second_category_id", "third_category_id"] if c in df] + \
       ["sale_amount", "Y", "R", "D", "T", "T10", "holiday_flag", "activity_flag",
        "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"] + \
       (["stock_hour6_22_cnt"] if "stock_hour6_22_cnt" in df else [])
out = df[keep].copy()
for c in ["precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]:
    out[c] = out[c].astype(np.float32)
for c in ["holiday_flag", "activity_flag"]:
    out[c] = out[c].astype(np.int8)
try:
    out.to_parquet("ch6_sample.parquet", index=False)
    saved = "ch6_sample.parquet"
except Exception as e:
    say(f"  parquet not available ({type(e).__name__}); saving as pickle instead")
    out.to_pickle("ch6_sample.pkl"); saved = "ch6_sample.pkl"
say(f"Saved {saved}: {len(out):,} rows, {len(keep)} columns, stream order (date, then file order)")
say(f"  columns: {keep}")
RES["sample_file"] = {"name": saved, "rows": int(len(out)), "columns": keep}

n_pass = sum(c["pass"] for c in CHECKS); n_fail = len(CHECKS) - n_pass
RES["checks"] = CHECKS; RES["checks_summary"] = {"pass": n_pass, "fail": n_fail}
RES["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")

def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(RES), open("ch6_01_results.json", "w", encoding="utf-8"), indent=2)

section("SUMMARY")
say(f"Checks: {n_pass} PASS, {n_fail} FAIL")
for c in CHECKS:
    if not c["pass"]:
        v = round(c["value"], 4) if isinstance(c["value"], float) else c["value"]
        say(f"  FAIL: {c['check']}: {v} (expected {c['expected']})")
say(f"Saved in {FOLDER}: {saved}, ch6_01_harmonisation.csv, ch6_01_harmonisation.md, ch6_01_results.json, ch6_01_log.txt")
say("Send ch6_01_log.txt (and ch6_01_results.json) back for checking.")
LOG.close()