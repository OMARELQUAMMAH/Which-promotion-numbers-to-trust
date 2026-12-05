# -*- coding: utf-8 -*-
"""
Created on Mon Oct 26 16:23:52 2026

@author: info
"""

# ch6_13b_productaware_period_v1.py   (version 1, 26 Oct 2026)
# ---------------------------------------------------------------
# Chapter 6, script 13b: EXPLORATORY follow-up to script 13 (product-aware streaming, simulation). NOT a test.
# Declared in claude/ch6-productaware-prereg.md section 10 (26 Oct 2026), after reading script 13's log and before
# this script was run. It cannot change HP1-HP4, and it is reported whatever it shows.
#
# Question: product-awareness turned the pooled stream's high-tier bias from -0.0198 to +0.0266. Does the bias come
#   from the period after 13 June, when the high tier's true effect halves (the encodings are past means)?
# Re-runs script 13's simulation exactly (same outcomes, encodings and streams; checked against ch6_13_results.json),
#   then reports, on the common scored set:
#   - per arm, bias and RMSE of the high- and rest-tier estimates on 4-12 June (truth high 0.30, rest 0.10) and
#     on 13-25 June (high 0.15, rest 0.10);
#   - per arm, the daily high-tier bias (mean over replications);
#   - in replication 0, the daily mean of the encoding gap e1 - e0 for high-tier and rest-tier events.
# Reading fixed in advance (prereg section 10): the "past encodings carry the old effect" reading predicts that A1-PA's
#   high-tier bias is small before 13 June and positive from 13 June, and that the high tier's encoding gap stays near
#   its pre-change level after 13 June. If A1-PA's high-tier bias before 13 June is more than half its size after
#   13 June (and positive), the reading is not supported.
#
# FOLDER (put this file here):  C:\Users\info\Desktop\PILLAR 3\chapter6\
# RUN:  python ch6_13b_productaware_period_v1.py
# INPUTS: ch6_sample.parquet and ch6_13_results.json (this folder); C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv
# OUTPUTS (this folder): ch6_13b_periods.csv, ch6_13b_daily.csv, ch6_13b_results.json, ch6_13b_log.txt  <-- send me this file
# CHECK VALUES: as script 13; every arm's overall summary equals script 13's (to 1e-9).
# Expected run time: about 20-30 minutes (script 13 took 19.5 min on your laptop); memory about 4.5 GB (close other programs).
# ---------------------------------------------------------------

import os, sys, json, time, platform, gc, math
import numpy as np
import pandas as pd
from scipy import sparse

VERSION = "ch6_13b_productaware_period_v1.py"
FOLDER = r"C:\Users\info\Desktop\PILLAR 3\chapter6"
EARLY = r"C:\Users\info\Desktop\CPS code\ijrdm_final_part_early_MarMay_product_effects.csv"
EARLY_PRODUCT_COL = None; EARLY_EFFECT_COL = None
if os.environ.get("CH6_TEST"):
    FOLDER = os.environ["CH6_TEST_FOLDER"]; EARLY = os.environ["CH6_TEST_EARLY"]
os.chdir(FOLDER)
R_REPS = int(os.environ.get("CH6_TEST_REPS", 100))
CLIP = 0.01; OVERLAP = 0.10; RIDGE = 1.0; REFRESH = 500; SEED = 42; SEED_PAST = 43; SHRINK = 20.0
MIN_LEARN = 10_000; LEARN_LAST_DAY = 3
TAU_REST, TAU_HIGH_1, TAU_HIGH_2, CHANGE_DAY = 0.10, 0.30, 0.15, 13
MID = (TAU_HIGH_1 + TAU_HIGH_2) / 2; WINDOW = 10_000; STAY = 1_000
EXO = ["holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]

LOG = open("ch6_13b_log.txt", "w", encoding="utf-8")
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
RES = {"script": VERSION, "status": "EXPLORATORY (prereg section 10)", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "replications": R_REPS,
       "truth": {"rest": TAU_REST, "high_1_12": TAU_HIGH_1, "high_13_25": TAU_HIGH_2, "change_day": CHANGE_DAY},
       "machine": {"platform": platform.platform(), "python": sys.version.split()[0], "numpy": np.__version__}}
say(f"{VERSION}   EXPLORATORY (declared before running; does not change HP1-HP4)   started {RES['started']}   replications {R_REPS}")
T0 = time.time()

# =============================================================================
# 1. DATA, COVARIATES, TIERS (as script 08)
# =============================================================================
section("1. DATA, COVARIATES AND TIERS (as script 08)")
df = pd.read_parquet("ch6_sample.parquet", columns=["order", "dt", "month", "product_id", "store_id", "first_category_id",
                     "second_category_id", "sale_amount", "T"] + EXO)
N = len(df); check("S6 rows", N, 4_394_583)
Yu = df["sale_amount"].to_numpy(float); Yl = np.log1p(np.maximum(Yu, 0.0)); Tall = df["T"].to_numpy().astype(int)
def build_X():
    c1 = pd.factorize(df["first_category_id"], sort=True)[0]; L1 = int(c1.max()) + 1
    dow = pd.to_datetime(df["dt"]).dt.dayofweek.to_numpy()
    X = np.empty((N, 6 + (L1 - 1) + 6 + 5), dtype=np.float64)
    for j, c in enumerate(EXO): X[:, j] = df[c].to_numpy(dtype=np.float64)
    col = 6
    for lev in range(1, L1): X[:, col] = (c1 == lev); col += 1
    for d_ in range(1, 7): X[:, col] = (dow == d_); col += 1
    def past_mean(key, v):
        g = pd.Series(v).groupby(key.to_numpy()); return ((g.cumsum() - v) / g.cumcount().replace(0, np.nan)).to_numpy()
    pp = past_mean(df["product_id"], Yu); ps = past_mean(df["store_id"], Yu); pdisc = past_mean(df["product_id"], Tall.astype(float))
    X[:, col] = np.nan_to_num(pp); X[:, col + 1] = np.nan_to_num(ps); X[:, col + 2] = np.nan_to_num(pdisc)
    X[:, col + 3] = ~np.isnan(pp); X[:, col + 4] = ~np.isnan(ps)
    return X
Xall = build_X(); check("covariates (Chapter 4)", Xall.shape[1], 45)
J = np.where(df["month"].to_numpy() == 6)[0]; check("June rows", len(J), 1_220_734)
X = Xall[J].copy()
T = Tall[J]; Yreal = Yl[J]; prod = df["product_id"].to_numpy()[J]; store = df["store_id"].to_numpy()[J]
dom = pd.to_datetime(df["dt"]).dt.day.to_numpy()[J]; NJ = len(J); order_J = df["order"].to_numpy()[J]
subcat_of = df.groupby("product_id")["second_category_id"].agg(lambda v: v.mode().iloc[0])
sid, scode = np.unique(store, return_inverse=True); G = len(sid)
pid, pcode = np.unique(prod, return_inverse=True); P = len(pid)
spcode = np.unique(scode.astype(np.int64) * 100_000 + pcode, return_inverse=True)[1]
DAYI = pd.factorize(df["dt"], sort=True)[0]; D = int(DAYI.max()) + 1
gpid, GP = np.unique(df["product_id"].to_numpy(), return_inverse=True); gsid, GS = np.unique(df["store_id"].to_numpy(), return_inverse=True)
PG, GG = len(gpid), len(gsid)
prod_all = df["product_id"].to_numpy(); store_all = df["store_id"].to_numpy()
del df; gc.collect()
check("rows are in day order", int((np.diff(DAYI) < 0).sum()), 0)

e = pd.read_csv(EARLY); cols = {c.lower(): c for c in e.columns}
pc = EARLY_PRODUCT_COL or cols.get("product_id") or next((c for c in e.columns if "product" in c.lower()), None)
ec = EARLY_EFFECT_COL
if ec is None:
    for nm in ["tau", "tau_hat", "effect", "estimate", "uplift_10pct", "uplift"]:
        if nm in cols: ec = cols[nm]; break
if pc is None or ec is None: sys.exit("Set EARLY_PRODUCT_COL / EARLY_EFFECT_COL at the top.")
e = e[[pc, ec]].rename(columns={pc: "product_id", ec: "tau_spring"}).dropna()
nR = len(e); check("Chapter 3 early part: ranked products", nR, 508)
e = e.sort_values("tau_spring", ascending=False).reset_index(drop=True)
kH = int(math.ceil(0.10 * nR)); kS = int(math.ceil(0.20 * nR))
high_P = set(e["product_id"].head(kH).astype(int))
e["subcat"] = e["product_id"].map(subcat_of); e["sub_mean"] = e.groupby("subcat")["tau_spring"].transform("mean")
high_S = set(e.sort_values(["sub_mean", "tau_spring"], ascending=[False, False])["product_id"].head(kS).astype(int))
hi = np.isin(prod, list(high_P)); hiS = np.isin(prod, list(high_S))
start = LEARN_LAST_DAY + 1
while min(int((m & (dom < start)).sum()) for m in (np.ones(NJ, bool), hi, ~hi, hiS, ~hiS)) < MIN_LEARN and start < 11: start += 1
can_score = dom >= start
say(f"  persistence high tier: top {kH} of {nR}; {100 * hi.mean():.2f}% of June events; scoring starts on {start} June")
RES["score_start_day"] = start; RES["k_high"] = kH

# =============================================================================
# 2. SYNTHETIC OUTCOME: f fitted on real June control rows (exactly script 08); June outcomes exactly script 08's
# =============================================================================
section("2. SYNTHETIC OUTCOME (as script 08) AND ITS SYNTHETIC PAST FROM 28 MARCH")
ctrl = T == 0
def demean2(M, pc_, sc_, tol=1e-8, maxit=500):
    M = np.array(M, dtype=np.float64, copy=True); M = M[:, None] if M.ndim == 1 else M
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
Xc, Yc = X[ctrl], Yreal[ctrl]
keep = np.where(Xc.std(0) > 1e-10)[0]
Xd = demean2(Xc[:, keep], pcC, scC); Yd = demean2(Yc, pcC, scC)[:, 0]
ok_ = Xd.std(0) > 1e-6 * Xc[:, keep].std(0)
keep, Xd = keep[ok_], Xd[:, ok_]
beta = np.zeros(X.shape[1]); beta[keep] = np.linalg.lstsq(Xd, Yd, rcond=None)[0]
say(f"  covariates in f: {len(keep)} of {X.shape[1]}")
r = Yc - Xc @ beta
a = np.zeros(P); d = np.zeros(G); c0 = r.mean(); rr = r - c0
for _ in range(500):
    a_new = np.bincount(pcC, weights=rr - d[scC], minlength=P) / np.maximum(np.bincount(pcC, minlength=P), 1)
    d_new = np.bincount(scC, weights=rr - a_new[pcC], minlength=G) / np.maximum(np.bincount(scC, minlength=G), 1)
    ch = max(np.abs(a_new - a).max(), np.abs(d_new - d).max()); a, d = a_new, d_new
    if ch < 1e-9: break
f = c0 + X @ beta + a[pcode] + d[scode]
resid = Yc - f[ctrl]
say(f"  control rows {ctrl.sum():,}; R2 of f on control rows {1 - resid.var() / Yc.var():.3f}; residual SD {resid.std():.3f}")
tau_true = np.where(hi, np.where(dom < CHANGE_DAY, TAU_HIGH_1, TAU_HIGH_2), TAU_REST)
del Xd, Yd, Xc, Yc; gc.collect()
# synthetic past (28 March - 31 May): same f; product / store effects of products and stores not in June are 0
pmap = {int(q): i for i, q in enumerate(pid)}; smap = {int(q): i for i, q in enumerate(sid)}
a_all = np.array([a[pmap[q]] if q in pmap else 0.0 for q in gpid])[GP]; d_all = np.array([d[smap[q]] if q in smap else 0.0 for q in gsid])[GS]
SP_ = np.where(~np.isin(np.arange(N), J))[0]                 # spring rows (all rows before June)
f_sp = c0 + Xall[SP_] @ beta + a_all[SP_] + d_all[SP_]
tau_sp = np.where(np.isin(prod_all[SP_], list(high_P)), TAU_HIGH_1, TAU_REST)
del Xall; gc.collect()
rng = np.random.default_rng(SEED)                            # June outcomes: the same draws as script 08
Ysyn = (f + tau_true * T)[:, None] + resid[rng.integers(0, len(resid), size=(NJ, R_REPS))]
say(f"  June synthetic outcomes: {NJ:,} x {R_REPS} ({Ysyn.nbytes / 1e9:.2f} GB), exactly as script 08")
# daily sums for the encodings, all replications: S0, C0 (full-price), S1, C1 (discounted) by product; SS, CS by store
S0 = np.zeros((PG, D, R_REPS)); S1 = np.zeros((PG, D, R_REPS)); SS = np.zeros((GG, D, R_REPS))
C0 = np.zeros((PG, D)); C1 = np.zeros((PG, D)); CS = np.zeros((GG, D))
rng_past = np.random.default_rng(SEED_PAST); Y0_all = np.empty(N)          # replication 0 on all rows, for a check
day_start = np.searchsorted(DAYI, np.arange(D)); day_end = np.searchsorted(DAYI, np.arange(D), side="right")
Jstart = int(J[0])
for dd in range(D):
    lo, hi_ = int(day_start[dd]), int(day_end[dd])
    if hi_ <= Jstart:                                       # spring day: draw its synthetic outcomes
        k0, k1 = lo, hi_                                     # SP_ is 0..Jstart-1 in order, so row i of SP_ is row i of S6
        Yd_ = (f_sp[k0:k1] + tau_sp[k0:k1] * Tall[lo:hi_])[:, None] + resid[rng_past.integers(0, len(resid), size=(hi_ - lo, R_REPS))]
    else:
        Yd_ = Ysyn[lo - Jstart:hi_ - Jstart]
    Y0_all[lo:hi_] = Yd_[:, 0]
    t_ = Tall[lo:hi_]; gp_ = GP[lo:hi_]; gs_ = GS[lo:hi_]; n_ = hi_ - lo
    for arm, S_, C_ in ((0, S0, C0), (1, S1, C1)):
        m_ = t_ == arm
        Mx = sparse.csr_matrix((np.ones(int(m_.sum())), (gp_[m_], np.arange(int(m_.sum())))), shape=(PG, int(m_.sum())))
        S_[:, dd, :] = Mx @ Yd_[m_]; C_[:, dd] = np.bincount(gp_[m_], minlength=PG)
    Ms = sparse.csr_matrix((np.ones(n_), (gs_, np.arange(n_))), shape=(GG, n_)); SS[:, dd, :] = Ms @ Yd_; CS[:, dd] = np.bincount(gs_, minlength=GG)
check("synthetic past ends where June begins", int(SP_[-1] + 1), Jstart)
del f_sp, tau_sp; gc.collect()
def shrink_enc(S_, C_):
    cS = np.concatenate([np.zeros_like(S_[:, :1]), np.cumsum(S_, axis=1)[:, :-1]], axis=1)
    cC = np.concatenate([np.zeros_like(C_[:, :1]), np.cumsum(C_, axis=1)[:, :-1]], axis=1)
    tot = cC.sum(0); M = np.where((tot > 0)[:, None], cS.sum(0) / np.maximum(tot, 1)[:, None], 0.0)       # (D, R)
    return (cS + SHRINK * M[None, :, :]) / (cC + SHRINK)[:, :, None]
E0 = shrink_enc(S0, C0); E1 = shrink_enc(S1, C1); ES = shrink_enc(SS, CS); del S0, S1, SS; gc.collect()
gpJ, gsJ, dJ = GP[J], GS[J], DAYI[J]
def enc_rows(j): return np.stack([E0[gpJ[j], dJ[j]], E1[gpJ[j], dJ[j]], ES[gsJ[j], dJ[j]]], axis=1)       # (R, 3)
# check: replication 0 = the single-outcome encodings of script 12
def encodings_single(Yv, Tv, gp, gs, dI, P_, G_, D_):
    def agg(code, n_, w): return np.bincount(code * D_ + dI, w, n_ * D_).reshape(n_, D_)
    S0_, C0_ = agg(gp, P_, Yv * (Tv == 0)), agg(gp, P_, (Tv == 0).astype(float))
    S1_, C1_ = agg(gp, P_, Yv * (Tv == 1)), agg(gp, P_, (Tv == 1).astype(float))
    SS_, CS_ = agg(gs, G_, Yv), agg(gs, G_, np.ones_like(Yv))
    def excl(M): c = np.cumsum(M, axis=1); return np.concatenate([np.zeros((M.shape[0], 1)), c[:, :-1]], axis=1)
    out = []
    for S_, C_, code in ((S0_, C0_, gp), (S1_, C1_, gp), (SS_, CS_, gs)):
        cS, cC = excl(S_), excl(C_); tot = cC.sum(0); M = np.where(tot > 0, cS.sum(0) / np.maximum(tot, 1), 0.0)
        out.append(((cS + SHRINK * M[None, :]) / (cC + SHRINK))[code, dI])
    return np.column_stack(out)
E_single = encodings_single(Y0_all, Tall.astype(float), GP, GS, DAYI, PG, GG, D)[J]
E_rep0 = np.column_stack([E0[gpJ, dJ, 0], E1[gpJ, dJ, 0], ES[gsJ, dJ, 0]])
check("encodings of replication 0 = single-outcome encodings (largest |difference|)", float(np.abs(E_single - E_rep0).max()), 0.0, tol=1e-9)
say(f"  June encodings, replication 0: e0 mean {E_rep0[:, 0].mean():.3f}, e1 mean {E_rep0[:, 1].mean():.3f}, e_s mean {E_rep0[:, 2].mean():.3f}")
del E_single, E_rep0, Y0_all; gc.collect()

# =============================================================================
# 3. VECTORISED CAUSALSTREAM (base, as script 08) AND PRODUCT-AWARE VERSION
# =============================================================================
class CSMulti:
    """script 08's vectorised CausalStream: propensity, standardiser and scored set shared; one outcome model per replication"""
    def __init__(s, k, n, R):
        K = k + 1; s.R = R
        s.n = 0; s.mx = np.zeros(k); s.M2x = np.zeros(k)
        s.wp = np.zeros(K); s.Gp = np.full(K, 1e-8)
        s.A = [np.eye(K) * RIDGE, np.eye(K) * RIDGE]; s.b = [np.zeros((K, R)), np.zeros((K, R))]
        s.w = [np.zeros((K, R)), np.zeros((K, R))]
        s.psi = np.full((n, R), np.nan, dtype=np.float32); s.scored = np.zeros(n, bool)
    def update(s, x, t, y, ok, j):
        if s.n > 1:
            sd = np.sqrt(s.M2x / (s.n - 1)); sd[sd < 1e-8] = 1.0; z = (x - s.mx) / sd
        else:
            z = np.zeros_like(x)
        s.n += 1; dl = x - s.mx; s.mx += dl / s.n; s.M2x += dl * (x - s.mx)
        z = np.append(z, 1.0)
        pr = 1 / (1 + np.exp(-np.clip(z @ s.wp, -30, 30))); pi = min(max(pr, CLIP), 1 - CLIP)
        if ok and OVERLAP <= pr <= 1 - OVERLAP:
            mu0 = z @ s.w[0]; mu1 = z @ s.w[1]
            s.psi[j] = t * (y - mu1) / pi - (1 - t) * (y - mu0) / (1 - pi) + mu1 - mu0; s.scored[j] = True
        g = (t - pr) * z; s.Gp += g * g; s.wp += 0.1 * g / np.sqrt(s.Gp)
        s.A[t] += np.outer(z, z); s.b[t] += np.outer(z, y)
        if s.n % REFRESH == 0:
            for a_ in (0, 1): s.w[a_] = np.linalg.solve(s.A[a_], s.b[a_])
class CSMultiPA:
    """product-aware vectorised CausalStream: shared propensity and covariate standardiser; per replication, the outcome
    models use [z, ze], ze = that replication's three encodings standardised online. Block normal equations:
    A = [[sum z z', sum z ze'], [sum ze z', sum ze ze']] + ridge I."""
    def __init__(s, k, n, R):
        K = k + 1; s.R = R; s.K = K
        s.n = 0; s.mx = np.zeros(k); s.M2x = np.zeros(k); s.me = np.zeros((R, 3)); s.M2e = np.zeros((R, 3))
        s.wp = np.zeros(K); s.Gp = np.full(K, 1e-8)
        s.Azz = [np.eye(K) * RIDGE, np.eye(K) * RIDGE]; s.Aze = [np.zeros((R, K, 3)), np.zeros((R, K, 3))]
        s.Aee = [np.tile(np.eye(3) * RIDGE, (R, 1, 1)), np.tile(np.eye(3) * RIDGE, (R, 1, 1))]
        s.bz = [np.zeros((K, R)), np.zeros((K, R))]; s.be = [np.zeros((R, 3)), np.zeros((R, 3))]
        s.wz = [np.zeros((R, K)), np.zeros((R, K))]; s.we = [np.zeros((R, 3)), np.zeros((R, 3))]
        s.psi = np.full((n, R), np.nan, dtype=np.float32); s.scored = np.zeros(n, bool)
    def update(s, x, ev, t, y, ok, j):
        if s.n > 1:
            sd = np.sqrt(s.M2x / (s.n - 1)); sd[sd < 1e-8] = 1.0; z = (x - s.mx) / sd
            sde = np.sqrt(s.M2e / (s.n - 1)); sde[sde < 1e-8] = 1.0; ze = (ev - s.me) / sde
        else:
            z = np.zeros_like(x); ze = np.zeros((s.R, 3))
        s.n += 1; dl = x - s.mx; s.mx += dl / s.n; s.M2x += dl * (x - s.mx)
        de = ev - s.me; s.me += de / s.n; s.M2e += de * (ev - s.me)
        z = np.append(z, 1.0)
        pr = 1 / (1 + np.exp(-np.clip(z @ s.wp, -30, 30))); pi = min(max(pr, CLIP), 1 - CLIP)
        if ok and OVERLAP <= pr <= 1 - OVERLAP:
            mu0 = s.wz[0] @ z + (ze * s.we[0]).sum(1); mu1 = s.wz[1] @ z + (ze * s.we[1]).sum(1)
            s.psi[j] = t * (y - mu1) / pi - (1 - t) * (y - mu0) / (1 - pi) + mu1 - mu0; s.scored[j] = True
        g = (t - pr) * z; s.Gp += g * g; s.wp += 0.1 * g / np.sqrt(s.Gp)
        s.Azz[t] += np.outer(z, z); s.Aze[t] += z[None, :, None] * ze[:, None, :]; s.Aee[t] += ze[:, :, None] * ze[:, None, :]
        s.bz[t] += np.outer(z, y); s.be[t] += ze * y[:, None]
        if s.n % REFRESH == 0:
            K = s.K
            for a_ in (0, 1):
                A = np.empty((s.R, K + 3, K + 3)); A[:, :K, :K] = s.Azz[a_]; A[:, :K, K:] = s.Aze[a_]
                A[:, K:, :K] = s.Aze[a_].transpose(0, 2, 1); A[:, K:, K:] = s.Aee[a_]
                b = np.concatenate([s.bz[a_].T, s.be[a_]], axis=1)[:, :, None]
                w = np.linalg.solve(A, b)[:, :, 0]; s.wz[a_] = w[:, :K]; s.we[a_] = w[:, K:]
class CSOne:
    """single-outcome reference (Chapter 4's arithmetic); ke = 3 gives the product-aware version (script 12's class)"""
    def __init__(s, k, ke):
        K = k + 1; KE = K + ke; s.ke = ke
        s.n = 0; s.mx = np.zeros(k); s.M2x = np.zeros(k); s.me = np.zeros(ke); s.M2e = np.zeros(ke)
        s.wp = np.zeros(K); s.Gp = np.full(K, 1e-8)
        s.A = [np.eye(KE) * RIDGE, np.eye(KE) * RIDGE]; s.b = [np.zeros(KE), np.zeros(KE)]; s.w = [np.zeros(KE), np.zeros(KE)]
        s.sum = 0.0; s.m = 0
    def update(s, x, ev, t, y, ok):
        if s.n > 1:
            sd = np.sqrt(s.M2x / (s.n - 1)); sd[sd < 1e-8] = 1.0; z = (x - s.mx) / sd
            if s.ke:
                sde = np.sqrt(s.M2e / (s.n - 1)); sde[sde < 1e-8] = 1.0; ze = (ev - s.me) / sde
        else:
            z = np.zeros_like(x); ze = np.zeros(s.ke)
        s.n += 1; dl = x - s.mx; s.mx += dl / s.n; s.M2x += dl * (x - s.mx)
        if s.ke: de = ev - s.me; s.me += de / s.n; s.M2e += de * (ev - s.me)
        z = np.append(z, 1.0); u = np.concatenate([z, ze]) if s.ke else z
        pr = 1 / (1 + np.exp(-np.clip(z @ s.wp, -30, 30))); pi = min(max(pr, CLIP), 1 - CLIP)
        if ok and OVERLAP <= pr <= 1 - OVERLAP:
            mu0 = u @ s.w[0]; mu1 = u @ s.w[1]
            s.sum += t * (y - mu1) / pi - (1 - t) * (y - mu0) / (1 - pi) + mu1 - mu0; s.m += 1
        g = (t - pr) * z; s.Gp += g * g; s.wp += 0.1 * g / np.sqrt(s.Gp)
        s.A[t] += np.outer(u, u); s.b[t] += y * u
        if s.n % REFRESH == 0:
            for a_ in (0, 1): s.w[a_] = np.linalg.solve(s.A[a_], s.b[a_])

# =============================================================================
# 4. STREAMS AND METRICS
# =============================================================================
SPEED = {}
def run(mask, label, pa, psi_out, sc_out):
    idx = np.where(mask)[0]; est = (CSMultiPA if pa else CSMulti)(X.shape[1], len(idx), R_REPS); t1 = time.perf_counter()
    if pa:
        for i, j in enumerate(idx): est.update(X[j], enc_rows(j), int(T[j]), Ysyn[j], can_score[j], i)
    else:
        for i, j in enumerate(idx): est.update(X[j], int(T[j]), Ysyn[j], can_score[j], i)
    sec = time.perf_counter() - t1; psi_out[idx] = est.psi; sc_out[idx] = est.scored
    say(f"  {label:18s}: {len(idx):>9,} events, scored {int(est.scored.sum()):>8,}, {sec / 60:.1f} min ({len(idx) / sec:,.0f} events/s)")
    SPEED[label] = len(idx) / sec
def cr1(code, w):
    s_ = np.bincount(code, weights=w); g_ = int(np.count_nonzero(np.bincount(code))); return g_ / (g_ - 1) * float(np.sum(s_ ** 2))
def est_se(psi_col, m):
    x = psi_col[m].astype(np.float64); n = len(x); mu = x.mean(); w = (x - mu) / n
    vs, vp, vsp = cr1(scode[m], w), cr1(pcode[m], w), cr1(spcode[m], w)
    return mu, float(np.sqrt(vs)), float(np.sqrt(max(vs + vp - vsp, vs, vp)))
ROWS = []; SUM = {}; PERIODS = {}; PROWS = []; DROWS = []
def metrics(arm, psi, sc_, mH, mR, truth_H, truth_R):
    hi_idx = np.where(mH)[0]; post = dom[hi_idx] >= CHANGE_DAY
    def delay(psi_col):
        x = psi_col[hi_idx].astype(np.float64); cs = np.concatenate([[0.0], np.cumsum(x)])
        k_ = np.arange(1, len(x) + 1); lo = np.maximum(0, k_ - WINDOW); wmean = (cs[k_] - cs[lo]) / (k_ - lo)
        first_post = int(np.argmax(post)) if post.any() else None
        if first_post is None: return np.nan, np.nan
        above = bool(wmean[first_post - 1] > MID) if first_post > 0 else False
        below = wmean < MID; run_ = 0
        for k2 in range(first_post, len(x)):
            run_ = run_ + 1 if below[k2] else 0
            if run_ >= STAY: return float(k2 - STAY + 1 - first_post), above
        return np.nan, above
    oH = sc_ & hi; tHo_true = float(tau_true[oH].mean())
    for rcol in range(R_REPS):
        tH, sH, sH2 = est_se(psi[:, rcol], mH); tR, sR, sR2 = est_se(psi[:, rcol], mR); tHo, sHo, _ = est_se(psi[:, rcol], oH)
        dly, above = delay(psi[:, rcol])
        ROWS.append({"arm": arm, "rep": rcol, "tau_high": tH, "se_high": sH, "se2_high": sH2, "tau_rest": tR, "se_rest": sR,
                     "cover_high": abs(tH - truth_H) <= 1.96 * sH, "cover_rest": abs(tR - truth_R) <= 1.96 * sR,
                     "cover2_high": abs(tH - truth_H) <= 1.96 * sH2, "cover2_rest": abs(tR - truth_R) <= 1.96 * sR2,
                     "delta": tH - tR, "delay_events": dly, "above_mid_at_change": above,
                     "own_tau_high": tHo, "own_truth_high": tHo_true, "own_cover_high": abs(tHo - tHo_true) <= 1.96 * sHo})
    q = pd.DataFrame([r_ for r_ in ROWS if r_["arm"] == arm]); truth_D = truth_H - truth_R
    SUM[arm] = {"bias_high": float(q["tau_high"].mean() - truth_H), "rmse_high": float(np.sqrt(((q["tau_high"] - truth_H) ** 2).mean())),
                "coverage_high": float(q["cover_high"].mean()), "bias_rest": float(q["tau_rest"].mean() - truth_R),
                "rmse_rest": float(np.sqrt(((q["tau_rest"] - truth_R) ** 2).mean())), "coverage_rest": float(q["cover_rest"].mean()),
                "bias_delta": float(q["delta"].mean() - truth_D), "rmse_delta": float(np.sqrt(((q["delta"] - truth_D) ** 2).mean())),
                "median_delay": float(q["delay_events"].median()), "share_detected": float(q["delay_events"].notna().mean()),
                "share_above_mid_at_change": float(q["above_mid_at_change"].mean()),
                "coverage2_high": float(q["cover2_high"].mean()), "coverage2_rest": float(q["cover2_rest"].mean()),
                "mean_se_high": float(q["se_high"].mean()), "sd_tau_high": float(q["tau_high"].std()),
                "own_rmse_high": float(np.sqrt(((q["own_tau_high"] - q["own_truth_high"]) ** 2).mean())), "own_coverage_high": float(q["own_cover_high"].mean())}
    PERIODS[arm] = {}
    for per, dmask, tH_, tR_ in (("4-12 June", dom < CHANGE_DAY, TAU_HIGH_1, TAU_REST), ("13-25 June", dom >= CHANGE_DAY, TAU_HIGH_2, TAU_REST)):
        mHp, mRp = mH & dmask, mR & dmask
        eh = psi[mHp].astype(np.float64).mean(0) - tH_; er = psi[mRp].astype(np.float64).mean(0) - tR_
        PERIODS[arm][per] = {"events_high": int(mHp.sum()), "events_rest": int(mRp.sum()), "bias_high": float(eh.mean()), "rmse_high": float(np.sqrt((eh ** 2).mean())),
                             "bias_rest": float(er.mean()), "rmse_rest": float(np.sqrt((er ** 2).mean()))}
        PROWS.append({"arm": arm, "period": per, **PERIODS[arm][per]})
    for day in range(start, int(dom.max()) + 1):
        m_ = mH & (dom == day)
        if m_.sum(): DROWS.append({"arm": arm, "day": day, "events_high": int(m_.sum()), "truth_high": float(tau_true[m_].mean()),
                                   "bias_high": float((psi[m_].astype(np.float64).mean(0) - tau_true[m_].mean()).mean())})
    s_ = SUM[arm]
    say(f"  {arm:6s}: high bias {s_['bias_high']:+.4f}, RMSE {s_['rmse_high']:.4f}, coverage {100 * s_['coverage_high']:.0f}% | rest bias "
        f"{s_['bias_rest']:+.4f}, RMSE {s_['rmse_rest']:.4f}, coverage {100 * s_['coverage_rest']:.0f}% | Delta bias {s_['bias_delta']:+.4f}, RMSE {s_['rmse_delta']:.4f}")
    say(f"          two-way CI coverage: high {100 * s_['coverage2_high']:.0f}%, rest {100 * s_['coverage2_rest']:.0f}% | mean store SE (high) "
        f"{s_['mean_se_high']:.4f} vs SD over replications {s_['sd_tau_high']:.4f} | own scored set: high RMSE {s_['own_rmse_high']:.4f}, "
        f"coverage {100 * s_['own_coverage_high']:.0f}% | detection: median delay {s_['median_delay']:,.0f} events, detected in "
        f"{100 * s_['share_detected']:.0f}%, above the midpoint at the change in {100 * s_['share_above_mid_at_change']:.0f}%")

section(f"4a. BASE STREAMS A1 AND A2 ({R_REPS} replications in one pass per stream; as script 08)")
psiA1 = np.empty((NJ, R_REPS), np.float32); scA1 = np.zeros(NJ, bool); run(np.ones(NJ, bool), "A1 pooled", False, psiA1, scA1)
psiA2 = np.empty((NJ, R_REPS), np.float32); scA2 = np.zeros(NJ, bool)
run(hi, "A2 high tier", False, psiA2, scA2); run(~hi, "A2 rest", False, psiA2, scA2); gc.collect()
if os.path.exists("ch6_07_scores.parquet"):
    s7 = pd.read_parquet("ch6_07_scores.parquet", columns=["order", "psi_A1", "psi_A2_persistence"])
    if len(s7) == NJ and (s7["order"].to_numpy() == order_J).all():
        check("scored events = script 07's (pooled stream)", int((s7["psi_A1"].notna().to_numpy() != scA1).sum()), 0)
        check("scored events = script 07's (stratified streams)", int((s7["psi_A2_persistence"].notna().to_numpy() != scA2).sum()), 0)
    del s7
common = scA1 & scA2; mH, mR = common & hi, common & ~hi
truth_H = float(tau_true[mH].mean()); truth_R = float(tau_true[mR].mean()); truth_D = truth_H - truth_R
say(f"  common scored events {common.sum():,} (high {mH.sum():,}, rest {mR.sum():,}); truth: high {truth_H:.4f}, rest {truth_R:.4f}, Delta {truth_D:.4f}")
metrics("A1", psiA1, scA1, mH, mR, truth_H, truth_R); metrics("A2", psiA2, scA2, mH, mR, truth_H, truth_R)
del psiA1, psiA2; gc.collect()

section(f"4b. PRODUCT-AWARE STREAMS A1-PA AND A2-PA ({R_REPS} replications in one pass per stream)")
for arm, masks_ in (("A1-PA", [np.ones(NJ, bool)]), ("A2-PA", [hi, ~hi])):
    psi_ = np.empty((NJ, R_REPS), np.float32); sc_ = np.zeros(NJ, bool)
    for m_, lab in zip(masks_, (["pooled"] if len(masks_) == 1 else ["high tier", "rest"])):
        run(m_, f"{arm} {lab}", True, psi_, sc_)
    check(f"{arm} scores exactly the events {arm[:2]} scores", int((sc_ != (scA1 if arm == 'A1-PA' else scA2)).sum()), 0)
    metrics(arm, psi_, sc_, mH, mR, truth_H, truth_R); del psi_; gc.collect()
reps = pd.DataFrame(ROWS)
pv = reps.pivot(index="rep", columns="arm"); err = (pv["tau_high"] - truth_H).abs()
PAIR = {"share_A1PA_smaller_error_high_than_A1": float((err["A1-PA"] < err["A1"]).mean()),
        "share_A2PA_smaller_error_high_than_A2": float((err["A2-PA"] < err["A2"]).mean())}
say(f"  paired over replications: A1-PA's high-tier error smaller than A1's in {100 * PAIR['share_A1PA_smaller_error_high_than_A1']:.0f}% of reps; "
    f"A2-PA's smaller than A2's in {100 * PAIR['share_A2PA_smaller_error_high_than_A2']:.0f}%")


# =============================================================================
# 5. CHECK AGAINST SCRIPT 13, AND THE PERIOD BREAKDOWN
# =============================================================================
section("5. CHECK: every arm's overall summary equals script 13's")
if os.path.exists("ch6_13_results.json"):
    R13 = json.load(open("ch6_13_results.json", encoding="utf-8"))
    if R13.get("replications") == R_REPS:
        worst = max(abs(R13["summary"][arm][k_] - SUM[arm][k_]) for arm in ("A1", "A2", "A1-PA", "A2-PA")
                    for k_ in ("bias_high", "rmse_high", "coverage_high", "bias_rest", "rmse_rest", "coverage_rest", "bias_delta", "median_delay"))
        check("all four arms reproduce script 13's summary (largest |difference|)", float(worst), 0.0, tol=1e-9)
    else:
        say(f"  ch6_13_results.json has {R13.get('replications')} replications, this run {R_REPS}: check skipped")
else:
    say("  ch6_13_results.json not in this folder: check against script 13 skipped")

section("6. BIAS BEFORE AND FROM 13 JUNE (common scored set; truth: high 0.30 on 4-12 June, 0.15 from 13 June; rest 0.10)")
for arm in ("A1", "A2", "A1-PA", "A2-PA"):
    a_, b_ = PERIODS[arm]["4-12 June"], PERIODS[arm]["13-25 June"]
    say(f"  {arm:6s}: high bias {a_['bias_high']:+.4f} (RMSE {a_['rmse_high']:.4f}; {a_['events_high']:,} events) on 4-12 June | "
        f"{b_['bias_high']:+.4f} (RMSE {b_['rmse_high']:.4f}; {b_['events_high']:,} events) from 13 June || rest bias {a_['bias_rest']:+.4f} | {b_['bias_rest']:+.4f}")
pd.DataFrame(PROWS).to_csv("ch6_13b_periods.csv", index=False)
DD = pd.DataFrame(DROWS); DD.to_csv("ch6_13b_daily.csv", index=False)
section("7. DAILY HIGH-TIER BIAS (mean over replications) AND THE ENCODING GAP e1 - e0 IN REPLICATION 0")
gap_hi = {}; gap_re = {}
gapJ = E1[gpJ, dJ, 0] - E0[gpJ, dJ, 0]
for day in range(start, int(dom.max()) + 1):
    gap_hi[day] = float(gapJ[hi & (dom == day)].mean()); gap_re[day] = float(gapJ[~hi & (dom == day)].mean())
piv = DD.pivot(index="day", columns="arm", values="bias_high")
say(f"  {'day':>4s} {'truth':>6s} " + " ".join(f"{a:>8s}" for a in ("A1", "A2", "A1-PA", "A2-PA")) + f" {'gap high':>9s} {'gap rest':>9s}")
for day in piv.index:
    tr = float(DD[(DD["arm"] == "A1") & (DD["day"] == day)]["truth_high"].iloc[0])
    say(f"  {day:>4d} {tr:>6.2f} " + " ".join(f"{piv.loc[day, a]:>+8.4f}" for a in ("A1", "A2", "A1-PA", "A2-PA")) + f" {gap_hi[day]:>+9.4f} {gap_re[day]:>+9.4f}")

section("8. READING FIXED IN ADVANCE (prereg section 10; exploratory)")
pre, post = PERIODS["A1-PA"]["4-12 June"]["bias_high"], PERIODS["A1-PA"]["13-25 June"]["bias_high"]
gpre = float(np.mean([gap_hi[d] for d in gap_hi if d < CHANGE_DAY])); gpost = float(np.mean([gap_hi[d] for d in gap_hi if d >= CHANGE_DAY]))
rejected = bool(pre > 0 and abs(pre) > 0.5 * abs(post))
say(f"  A1-PA high-tier bias: {pre:+.4f} on 4-12 June, {post:+.4f} from 13 June; high tier's encoding gap e1 - e0: {gpre:+.4f} before, {gpost:+.4f} from 13 June")
say(f"  -> the 'past encodings carry the old effect' reading is {'NOT SUPPORTED' if rejected else 'consistent with these numbers'} by the rule fixed in advance "
    f"(not supported if the bias before 13 June is positive and more than half its size after)")
RES.update({"speed": SPEED, "n_common": int(common.sum()), "summary": SUM, "periods": PERIODS, "daily_bias_high": DROWS,
            "encoding_gap_high_by_day": gap_hi, "encoding_gap_rest_by_day": gap_re,
            "reading": {"bias_high_pre": pre, "bias_high_post": post, "gap_high_pre": gpre, "gap_high_post": gpost, "reading_not_supported": rejected},
            "checks": CHECKS, "minutes": round((time.time() - T0) / 60, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(RES), open("ch6_13b_results.json", "w", encoding="utf-8"), indent=2)
say(f"Checks: {sum(c['pass'] for c in CHECKS)} PASS, {sum(not c['pass'] for c in CHECKS)} FAIL. Run time {RES['minutes']} min. Send ch6_13b_log.txt back.")
LOG.close()