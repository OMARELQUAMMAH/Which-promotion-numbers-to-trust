# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 15:47:07 2026

@author: info
"""

# ch6_14_favorita_check_v2.py   (version 2, 21 Nov 2026)
# ---------------------------------------------------------------
# FOLDER: put this file in  C:\Users\info\Desktop\favorita-grocery-sales-forecasting\
#         (the folder of the Kaggle download). The data files can still be packed (.7z): the script finds
#         train, items, stores, holidays_events and oil in this folder or a subfolder, and unpacks them itself.
# BEFORE THE FIRST RUN (once, in Anaconda Prompt):   pip install py7zr psutil pyarrow
# RUN (Anaconda Prompt):
#     cd "C:\Users\info\Desktop\favorita-grocery-sales-forecasting"
#     python ch6_14_favorita_check_v2.py
# OUTPUTS (this folder): fav_f6.parquet, fav_f6_history.parquet, fav_14_meta.json, ch6_14_log.txt  <-- send me the log
# Expected run time: about 10-30 minutes (+ about 5 minutes to unpack train.csv.7z the first time);
# memory about 2-4 GB; free disk space needed about 6 GB (train.csv is about 4.7 GB once unpacked).
#
# Changes from v1: (1) new folder; (2) finds and unpacks the .7z files; (3) also reports rows with
# non-integer sales (items sold by weight), by family, as asked on 21 Nov 2026. The sample rule is unchanged.
#
# Chapter 6 external replication, pre-registration claude/ch6-favorita-prereg.md, sections 3-4.
# STRUCTURE ONLY: this script builds the panel F6 by the registered rule and reports its structure.
# It computes NO comparison of sales between promoted and non-promoted rows (so no effect is seen before
# the plan is approved). It ends with the registered go / no-go decision.
# ---------------------------------------------------------------
import os, sys, json, time, platform, math, zipfile
import numpy as np
import pandas as pd

VERSION = "ch6_14_favorita_check_v2.py"
FOLDER = r"C:\Users\info\Desktop\favorita-grocery-sales-forecasting"
MAX_ROWS = 6_000_000
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]; MAX_ROWS = int(os.environ.get("CH6_TEST_MAXROWS", MAX_ROWS))
os.chdir(FOLDER)
SEL_START, SEL_END = "2016-10-01", "2016-12-31"       # pair-selection window (92 days), outside the panel
PAN_START, PAN_END = "2017-01-01", "2017-08-15"       # panel (227 days)
P2_START = "2017-05-01"                                # P1 = 1 Jan-30 Apr, P2 = 1 May-15 Aug
COVER = 0.90; MIN_ARM = 30; SEED = 42; CHUNK = 5_000_000

LOG = open("ch6_14_log.txt", "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n"); LOG.flush()
def section(t):
    say(""); say("=" * 78); say(t); say("=" * 78)
CHECKS = []
def check(name, ok, detail=""):
    CHECKS.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    say(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
def mem_gb():
    try:
        import psutil; m = psutil.Process().memory_info()
        return round(getattr(m, "peak_wset", m.rss) / 1e9, 2)
    except Exception:
        return None
T0 = time.time()
META = {"script": VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": {"platform": platform.platform(), "python": sys.version.split()[0],
        "pandas": pd.__version__, "numpy": np.__version__}, "rule": {"selection_window": [SEL_START, SEL_END], "panel": [PAN_START, PAN_END],
        "coverage": COVER, "min_rows_per_arm": MIN_ARM, "max_rows": MAX_ROWS, "seed": SEED}}
say(f"{VERSION}   STRUCTURE ONLY (no promotion-sales comparison)   started {META['started']}")

# =============================================================================
section("1. FILES")
need = ["train.csv", "items.csv", "stores.csv", "holidays_events.csv", "oil.csv"]
def find(name):                                   # this folder and up to two levels of subfolders
    for root, dirs, files in os.walk("."):
        if root.count(os.sep) > 2: dirs[:] = []; continue
        if name in files: return os.path.join(root, name)
    return None
for zf in [x for x in os.listdir(".") if x.lower().endswith(".zip")]:   # the whole Kaggle download, still zipped
    names = zipfile.ZipFile(zf).namelist()
    if any(os.path.basename(n) in [g + e for g in need for e in ("", ".7z")] for n in names) and find("train.csv") is None and find("train.csv.7z") is None:
        say(f"  unzipping {zf} ..."); zipfile.ZipFile(zf).extractall(".")
P = {}
for f in need:
    p = find(f)
    if p is None:
        a7, az = find(f + ".7z"), find(f + ".zip")
        if a7:
            try:
                import py7zr
            except ImportError:
                say(f"  {f}: only {a7} found. Run  pip install py7zr  and start the script again,"
                    f" or right-click {f}.7z -> 7-Zip -> Extract Here."); continue
            say(f"  unpacking {a7} ..." + (" (a few minutes)" if f == "train.csv" else "")); t = time.time()
            with py7zr.SevenZipFile(a7, "r") as z: z.extractall(path=os.path.dirname(a7))
            say(f"  unpacked in {time.time() - t:.0f} s"); p = find(f)
        elif az:
            say(f"  unpacking {az} ..."); zipfile.ZipFile(az).extractall(os.path.dirname(az)); p = find(f)
    if p is None:
        say(f"  MISSING: {f} (neither {f} nor {f}.7z found in this folder or its subfolders)")
    else:
        P[f] = p
if len(P) < len(need):
    sys.exit("STOP: some files are missing (see above). Fix this and run again.")
for f in need:
    say(f"  {f:22s} {os.path.getsize(P[f]) / 1e6:9.1f} MB   {P[f]}")

items = pd.read_csv(P["items.csv"])
stores = pd.read_csv(P["stores.csv"])
say(f"  items.csv: {len(items):,} items, columns {list(items.columns)}")
say(f"  stores.csv: {len(stores):,} stores, columns {list(stores.columns)}")
check("items.csv has item_nbr, family, class, perishable", {"item_nbr", "family", "class", "perishable"} <= set(items.columns))
check("stores.csv has store_nbr, city, state, type, cluster", {"store_nbr", "city", "state", "type", "cluster"} <= set(stores.columns))
per = items.loc[items["perishable"] == 1]
PER = set(per["item_nbr"].astype(int))
say(f"  perishable items: {len(per):,} of {len(items):,} ({100 * len(per) / len(items):.1f}%)")
say("  perishable items by family: " + ", ".join(f"{k} {v}" for k, v in per["family"].value_counts().items()))
META["items"] = {"all": int(len(items)), "perishable": int(len(per)), "perishable_by_family": {str(k): int(v) for k, v in per["family"].value_counts().items()}}

# =============================================================================
section("2. READ train.csv IN CHUNKS (keep perishable items from 1 Oct 2016)")
base = pd.Timestamp(SEL_START)
rows_total = 0; by_year = {}; promo_nan_by_year = {}; dmin = "9999"; dmax = "0000"
parts = []
reader = pd.read_csv(P["train.csv"], usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
                     dtype={"date": str, "store_nbr": "int16", "item_nbr": "int32", "unit_sales": "float32", "onpromotion": str},
                     chunksize=CHUNK)
for k, ch in enumerate(reader):
    rows_total += len(ch)
    yr = ch["date"].str.slice(0, 4)
    for y, n in yr.value_counts().items(): by_year[y] = by_year.get(y, 0) + int(n)
    for y, n in yr[ch["onpromotion"].isna()].value_counts().items(): promo_nan_by_year[y] = promo_nan_by_year.get(y, 0) + int(n)
    dmin = min(dmin, ch["date"].min()); dmax = max(dmax, ch["date"].max())
    keep = (ch["date"] >= SEL_START) & (ch["date"] <= PAN_END) & ch["item_nbr"].isin(PER)
    c = ch.loc[keep]
    if len(c):
        day = ((pd.to_datetime(c["date"]) - base).dt.days).astype("int16").to_numpy()
        pr = c["onpromotion"].map({"True": 1, "False": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}).fillna(-1).astype("int8").to_numpy()
        parts.append(pd.DataFrame({"day": day, "store": c["store_nbr"].to_numpy(), "item": c["item_nbr"].to_numpy(),
                                   "sales": c["unit_sales"].to_numpy(), "promo": pr}))
    if k % 5 == 0:
        say(f"  chunk {k + 1}: {rows_total:,} rows read; {sum(len(p) for p in parts):,} kept; {time.time() - T0:.0f} s; memory {mem_gb()} GB")
D = pd.concat(parts, ignore_index=True); del parts
say(f"  train.csv: {rows_total:,} rows, dates {dmin} to {dmax}")
say("  rows by year: " + ", ".join(f"{y} {n:,}" for y, n in sorted(by_year.items())))
say("  promotion flag missing by year: " + (", ".join(f"{y} {n:,}" for y, n in sorted(promo_nan_by_year.items())) or "none"))
say(f"  kept (perishable, {SEL_START} to {PAN_END}): {len(D):,} rows")
META["train"] = {"rows": int(rows_total), "date_min": dmin, "date_max": dmax, "rows_by_year": by_year, "promo_missing_by_year": promo_nan_by_year, "kept_rows": int(len(D))}
dup = int(D.duplicated(["day", "store", "item"]).sum())
check("one row per store-item-day", dup == 0, f"(duplicates {dup:,})")
check("file reaches the end of the panel", dmax >= PAN_END, f"(last date {dmax})")

# =============================================================================
section("3. PAIR SELECTION (1 Oct-31 Dec 2016: recorded sales on at least 90% of the 92 days)")
n_sel = (pd.Timestamp(SEL_END) - base).days + 1
S = D.loc[D["day"] < n_sel]
cnt = S.groupby(["store", "item"]).size()
need_days = math.ceil(COVER * n_sel)
pairs = cnt[cnt >= need_days].reset_index()[["store", "item"]]
say(f"  pairs with any record in the window: {len(cnt):,}; kept (>= {need_days} of {n_sel} days): {len(pairs):,}")
say(f"  stores {pairs['store'].nunique()}, items {pairs['item'].nunique():,}")
p0 = (pd.Timestamp(PAN_START) - base).days; n_pan = (pd.Timestamp(PAN_END) - pd.Timestamp(PAN_START)).days + 1
say(f"  panel: {PAN_START} to {PAN_END}, {n_pan} days; size before the product rule = {len(pairs) * n_pan:,} rows")
halved = False
if len(pairs) * n_pan > MAX_ROWS:
    st = np.sort(pairs["store"].unique()); rng = np.random.default_rng(SEED)
    keep_st = np.sort(rng.permutation(st)[: len(st) // 2])
    pairs = pairs.loc[pairs["store"].isin(keep_st)].reset_index(drop=True); halved = True
    say(f"  ABOVE {MAX_ROWS:,} ROWS -> registered fallback: a random half of the stores (seed {SEED}): {len(keep_st)} stores {list(map(int, keep_st))}")
    say(f"  pairs now {len(pairs):,}; panel rows {len(pairs) * n_pan:,}")
META["selection"] = {"pairs_in_window": int(len(cnt)), "pairs_kept": int(len(pairs)), "stores": int(pairs["store"].nunique()),
                     "items": int(pairs["item"].nunique()), "stores_halved": halved}

# =============================================================================
section("4. PANEL F6 (full grid; missing days filled with sales 0, promotion 0, flagged)")
pairs["pid"] = np.arange(len(pairs), dtype=np.int32)
def grid(d_from, n_days, src):
    g = pd.DataFrame({"pid": np.repeat(pairs["pid"].to_numpy(), n_days), "day": np.tile(np.arange(d_from, d_from + n_days, dtype=np.int16), len(pairs))})
    g = g.merge(pairs, on="pid", how="left")
    r = src.merge(pairs, on=["store", "item"], how="inner")[["pid", "day", "sales", "promo"]]
    g = g.merge(r, on=["pid", "day"], how="left")
    g["filled"] = g["sales"].isna().astype("int8")
    g["sales"] = g["sales"].fillna(0).astype("float32"); g["promo"] = g["promo"].fillna(0).astype("int8")
    return g
F = grid(p0, n_pan, D.loc[D["day"] >= p0])
H = grid(0, n_sel, D.loc[D["day"] < n_sel])
del D, S
miss_promo = int((F["promo"] == -1).sum()); neg = int((F["sales"] < 0).sum())
say(f"  rows {len(F):,}; filled {100 * F['filled'].mean():.2f}%; promotion flag missing on recorded rows {miss_promo:,}; negative sales {neg:,} (set to 0)")
# items sold by weight: non-integer sales (reported only; the coding Y = log(1 + max(sales, 0)) is unchanged)
fam = items.set_index("item_nbr")["family"]
frac = (F["filled"] == 0) & (np.abs(F["sales"] - np.round(F["sales"])) > 1e-4)
fr_items = set(F.loc[frac, "item"].unique())
say(f"  recorded rows with non-integer sales (sold by weight): {int(frac.sum()):,} ({100 * frac.sum() / max(1, int((F['filled'] == 0).sum())):.2f}% of recorded rows);"
    f" products with any non-integer sale: {len(fr_items):,} of {F['item'].nunique():,}")
say("  those products by family: " + (", ".join(f"{k} {v}" for k, v in pd.Series(sorted(fr_items)).map(fam).value_counts().items()) or "none"))
negf = F.loc[F["sales"] < 0, "item"].map(fam).value_counts()
say("  negative-sales rows (returns) by family: " + (", ".join(f"{k} {v}" for k, v in negf.items()) or "none"))
F.loc[F["promo"] == -1, "promo"] = 0
F["sales"] = F["sales"].clip(lower=0); H["sales"] = H["sales"].clip(lower=0); H.loc[H["promo"] == -1, "promo"] = 0
# product rule (as S6): at least 30 promoted and 30 non-promoted rows in the panel
g = F.groupby("item")["promo"].agg(["sum", "size"]); g["non"] = g["size"] - g["sum"]
keep_items = g.index[(g["sum"] >= MIN_ARM) & (g["non"] >= MIN_ARM)]
say(f"  products with >= {MIN_ARM} promoted and >= {MIN_ARM} non-promoted rows: {len(keep_items):,} of {len(g):,}")
F = F.loc[F["item"].isin(keep_items)].reset_index(drop=True); H = H.loc[H["item"].isin(keep_items)].reset_index(drop=True)
F["day"] = (F["day"] - p0).astype("int16")                       # 0 = 1 Jan 2017
F["y"] = np.log1p(F["sales"]).astype("float32"); H["y"] = np.log1p(H["sales"]).astype("float32")
it = items.set_index("item_nbr"); stv = stores.set_index("store_nbr")
for c in ("family", "class"): F[c] = F["item"].map(it[c]).astype("category" if c == "family" else "int32")
for c in ("city", "state", "type", "cluster"): F[c] = F["store"].map(stv[c])
p2 = (pd.Timestamp(P2_START) - pd.Timestamp(PAN_START)).days
F["half"] = np.where(F["day"] < p2, 1, 2).astype("int8")

# =============================================================================
section("5. STRUCTURE OF F6 (no comparison of sales by promotion)")
N = len(F)
say(f"  rows {N:,}; products {F['item'].nunique():,}; stores {F['store'].nunique()}; pairs {F['pid'].nunique():,}; days {F['day'].nunique()}")
say(f"  filled rows {100 * F['filled'].mean():.2f}%; promoted rows {100 * F['promo'].mean():.2f}%; zero-sales rows {100 * (F['sales'] == 0).mean():.2f}%; mean log(1 + sales) {F['y'].mean():.4f}")
mon = F.assign(m=(pd.Timestamp(PAN_START) + pd.to_timedelta(F["day"], "D")).dt.strftime("%Y-%m")).groupby("m")["promo"].agg(["size", "mean"])
say("  by month (rows; promoted %): " + " | ".join(f"{m} {int(r['size']):,}; {100 * r['mean']:.1f}" for m, r in mon.iterrows()))
est = {}
for h in (1, 2):
    gh = F.loc[F["half"] == h].groupby("item")["promo"].agg(["sum", "size"]); gh["non"] = gh["size"] - gh["sum"]
    est[h] = set(gh.index[(gh["sum"] >= MIN_ARM) & (gh["non"] >= MIN_ARM)])
both = est[1] & est[2]
say(f"  products with >= {MIN_ARM}/{MIN_ARM} rows in P1: {len(est[1]):,}; in P2: {len(est[2]):,}; in both: {len(both):,}")
ps = F.groupby("item")["promo"].mean()
say(f"  product promoted share: P5 {ps.quantile(.05):.3f}, median {ps.median():.3f}, P95 {ps.quantile(.95):.3f}; products with share in [0.1, 0.9]: {int(ps.between(0.1, 0.9).sum()):,}")
idc = F.groupby(["item", "day"])["promo"].agg(["min", "max"])
mixed = float(((idc["min"] == 0) & (idc["max"] == 1)).mean()); anyp = float((idc["max"] == 1).mean())
say(f"  item-day cells: {len(idc):,}; with any store promoting {100 * anyp:.1f}%; with some stores promoting and others not {100 * mixed:.1f}%")
say(f"  history rows (1 Oct-31 Dec 2016, same pairs): {len(H):,}; filled {100 * H['filled'].mean():.2f}%")
hol = pd.read_csv(P["holidays_events.csv"]); hol = hol.loc[(hol["date"] >= PAN_START) & (hol["date"] <= PAN_END)]
say("  holidays and events in the panel by locale: " + ", ".join(f"{k} {v}" for k, v in hol["locale"].value_counts().items()))
oil = pd.read_csv(P["oil.csv"]); oil = oil.loc[(oil["date"] >= SEL_START) & (oil["date"] <= PAN_END)]
say(f"  oil price: {len(oil)} dated rows from {SEL_START}, missing values {int(oil.iloc[:, 1].isna().sum())} (forward-filled in scripts 16-17)")
META["panel"] = {"rows": int(N), "products": int(F["item"].nunique()), "stores": int(F["store"].nunique()), "pairs": int(F["pid"].nunique()),
                 "filled_share": float(F["filled"].mean()), "promoted_share": float(F["promo"].mean()), "zero_sales_share": float((F["sales"] == 0).mean()),
                 "promo_missing_recorded": miss_promo, "negative_sales": neg, "fractional_sales_rows": int(frac.sum()), "fractional_sales_products": len(fr_items), "products_P1": len(est[1]), "products_P2": len(est[2]), "products_both": len(both),
                 "product_promo_share_q": [float(ps.quantile(q)) for q in (.05, .5, .95)], "item_day_any_promo": anyp, "item_day_mixed": mixed,
                 "history_rows": int(len(H)), "memory_gb": mem_gb()}

# =============================================================================
section("6. GO / NO-GO (pre-registration section 4)")
c1 = miss_promo == 0; c2 = 0.02 <= F["promo"].mean() <= 0.50; c3 = len(both) >= 100; c4 = F["filled"].mean() <= 0.20
check("1. promotion flag present on every recorded row", c1, f"(missing {miss_promo:,})")
check("2. promoted rows between 2% and 50%", c2, f"({100 * F['promo'].mean():.2f}%)")
check("3. at least 100 products with >= 30/30 rows in both halves", c3, f"({len(both):,})")
check("4. filled rows at most 20%", c4, f"({100 * F['filled'].mean():.2f}%)")
go = c1 and c2 and c3 and c4
say(f"  DECISION: {'GO' if go else 'NO-GO'}")
META["go"] = bool(go)

F.to_parquet("fav_f6.parquet", index=False); H.to_parquet("fav_f6_history.parquet", index=False)
META["checks"] = CHECKS; META["minutes"] = round((time.time() - T0) / 60, 1); META["peak_memory_gb"] = mem_gb()
json.dump(META, open("fav_14_meta.json", "w"), indent=1, default=str)
say(f"\nSaved fav_f6.parquet ({N:,} rows), fav_f6_history.parquet, fav_14_meta.json")
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {META['minutes']} min; peak memory {META['peak_memory_gb']} GB. Send ch6_14_log.txt back.")