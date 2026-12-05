# -*- coding: utf-8 -*-
"""
Created on Wed Oct 21 13:58:28 2026

@author: info
"""

# ccpe_twonode_v1.py   (version 1, 9 Oct 2026)
# ---------------------------------------------------------------
# ONE script for the two-machine (distributed) experiment. Copy it to BOTH laptops.
#
# FOLDER on YOUR laptop (producer):  C:\Users\info\Desktop\CCPE correction\   (needs eval_cache.pkl)
# FOLDER on FRIEND's laptop (worker): any folder, e.g. Desktop\CCPE worker\  (needs only this file)
#
# Three modes:
#   worker   (friend's laptop) : receives events, runs CausalStream, saves twonode_worker_results.json
#   producer (your laptop)     : streams all events to the worker, measures round-trip times,
#                                saves twonode_producer_results.json
#   local    (your laptop)     : runs the SAME estimator on the SAME events on one machine,
#                                saves twonode_local_results.json  (the single-node reference)
#
# Estimator = the corrected CausalStream used in all re-runs (learned online models,
# predict-then-learn, propensity trimmed, overlap 0.1-0.9, 10,000-event warm-up).
# Treatment = any price cut (discount < 1). Two outcomes are tracked at once:
#   sales units (sale_amount) and log(1 + sale_amount).
#
# ---------------- HOW TO RUN (see also the step-by-step list from Claude) ----------------
# 1) Friend's laptop:   python ccpe_twonode_v1.py worker
#    (it prints its IP address; allow Python through the Windows firewall if asked)
# 2) Your laptop:       python ccpe_twonode_v1.py producer --host <IP printed by the worker>
# 3) Your laptop, after: python ccpe_twonode_v1.py local
# ---------------------------------------------------------------

import os, sys, json, time, socket, argparse, platform
import numpy as np

VERSION = "ccpe_twonode_v1.py"
WARMUP = 10_000; CLIP = 0.01; OVERLAP = 0.10; RIDGE = 1.0; REFRESH = 500

# =============================================================================
# CausalStream estimator (identical on both machines)
# =============================================================================
class CausalStreamState:
    def __init__(s, k):
        K = k + 1
        s.n = 0; s.mx = np.zeros(k); s.M2x = np.zeros(k)
        s.wp = np.zeros(K); s.Gp = np.full(K, 1e-8)
        s.A = [np.eye(K) * RIDGE, np.eye(K) * RIDGE]; s.b = [np.zeros(K), np.zeros(K)]
        s.w = [np.zeros(K), np.zeros(K)]
        s.tau = 0.0; s.m = 0; s.M2 = 0.0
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
        if i >= WARMUP and OVERLAP <= pr <= 1 - OVERLAP:
            psi = t * (y - mu1) / pi - (1 - t) * (y - mu0) / (1 - pi) + mu1 - mu0
            s.m += 1; dd = psi - s.tau; s.tau += dd / s.m; s.M2 += dd * (psi - s.tau)
        g = (t - pr) * z; s.Gp += g * g; s.wp += 0.1 * g / np.sqrt(s.Gp)
        s.A[t] += np.outer(z, z); s.b[t] += y * z
        if s.n % REFRESH == 0:
            for a in (0, 1): s.w[a] = np.linalg.solve(s.A[a], s.b[a])
    def result(s):
        se = float(np.sqrt(s.M2 / (s.m - 1)) / np.sqrt(s.m)) if s.m > 1 else float("nan")
        return {"ate": float(s.tau), "se": se, "ci": [float(s.tau - 1.96 * se), float(s.tau + 1.96 * se)],
                "events_seen": int(s.n), "events_scored": int(s.m)}

class Pair:
    """Two estimators on the same events: sales units and log(1 + sales)."""
    def __init__(s, k): s.raw = CausalStreamState(k); s.log = CausalStreamState(k)
    def update(s, x, t, y):
        x = np.asarray(x, dtype=float); t = int(t)
        s.raw.update(x, t, y); s.log.update(x, t, float(np.log1p(max(y, 0.0))))
    def result(s): return {"sales_units": s.raw.result(), "log1p_sales": s.log.result()}

def mem_mb():
    try:
        import psutil; return round(psutil.Process(os.getpid()).memory_info().rss / 1e6, 1)
    except Exception:
        return None

def machine():
    return {"platform": platform.platform(), "processor": platform.processor(), "python": sys.version.split()[0],
            "host": socket.gethostname()}

# =============================================================================
# Events (built on YOUR laptop from eval_cache.pkl; same covariates as the main re-run)
# =============================================================================
def build_events(path):
    import pandas as pd
    df = pd.read_pickle(path) if path.endswith(".pkl") else pd.read_csv(path)
    df = df[df["discount"] > 0].copy()
    df["dt"] = pd.to_datetime(df["dt"]); df["_row"] = np.arange(len(df))
    df = df.sort_values(["dt", "_row"], kind="mergesort").reset_index(drop=True)
    Y = df["sale_amount"].astype(float).to_numpy(); T = (df["discount"] < 1).astype(int).to_numpy()
    parts = [df[["holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]].astype(float),
             pd.get_dummies(df["first_category_id"], prefix="cat1", drop_first=True).astype(float),
             pd.get_dummies(df["dt"].dt.dayofweek, prefix="dow", drop_first=True).astype(float)]
    def past_mean(key, v):
        g = pd.Series(v).groupby(key.to_numpy()); return ((g.cumsum() - v) / g.cumcount().replace(0, np.nan)).to_numpy()
    h = pd.DataFrame({"prod_past_sales": past_mean(df["product_id"], Y), "store_past_sales": past_mean(df["store_id"], Y),
                      "prod_past_disc": past_mean(df["product_id"], T.astype(float))})
    h["prod_seen"] = (~h["prod_past_sales"].isna()).astype(float); h["store_seen"] = (~h["store_past_sales"].isna()).astype(float)
    parts.append(h.fillna(0.0))
    X = pd.concat([p.reset_index(drop=True) for p in parts], axis=1).to_numpy(dtype=float)
    return X, T, Y

# =============================================================================
# WORKER
# =============================================================================
def run_worker(port):
    try:
        s_ = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s_.connect(("8.8.8.8", 80)); ip = s_.getsockname()[0]; s_.close()
    except Exception:
        ip = socket.gethostbyname(socket.gethostname())
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port)); srv.listen(1)
    print(f"[worker] {VERSION}")
    print(f"[worker] Waiting on port {port}.  >>> Type this on the producer laptop:  --host {ip}  <<<")
    conn, addr = srv.accept(); print(f"[worker] Producer connected from {addr}")
    est = None; buf = b""; n = 0; t_first = None; busy = 0.0; done = False
    while not done:
        chunk = conn.recv(1 << 20)
        if not chunk: break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if line.strip() == b"DONE": done = True; break
            msg = json.loads(line)
            if t_first is None: t_first = time.time()
            if est is None: est = Pair(len(msg["x"][0]))
            t0 = time.perf_counter()
            for x, t, y in zip(msg["x"], msg["t"], msg["y"]): est.update(x, t, y)
            busy += time.perf_counter() - t0; n += len(msg["t"])
            conn.sendall(b"ACK\n")
            if n % 50_000 < len(msg["t"]):
                r = est.result()["sales_units"]; print(f"[worker] {n:,} events  ATE(units) {r['ate']:+.4f}")
    wall = time.time() - t_first if t_first else float("nan")
    res = {"script": VERSION, "role": "worker", "machine": machine(), "events": n, "wall_seconds": wall,
           "compute_seconds": busy, "events_per_sec_wall": n / wall, "events_per_sec_compute": n / busy,
           "memory_mb_process": mem_mb(), "estimates": est.result()}
    conn.sendall((json.dumps(res) + "\n").encode()); conn.close(); srv.close()
    json.dump(res, open("twonode_worker_results.json", "w"), indent=2)
    print(json.dumps(res, indent=2)); print("[worker] Saved twonode_worker_results.json")

# =============================================================================
# PRODUCER
# =============================================================================
def run_producer(host, port, batch, data):
    print(f"[producer] {VERSION}: building events from {data} ...")
    X, T, Y = build_events(data); N = len(Y)
    print(f"[producer] {N:,} events, {X.shape[1]} covariates. Connecting to {host}:{port} ...")
    s = socket.create_connection((host, port)); f = s.makefile("rb")
    rtts = []; t_start = time.time()
    for a in range(0, N, batch):
        b = slice(a, a + batch)
        payload = (json.dumps({"x": np.round(X[b], 6).tolist(), "t": T[b].tolist(), "y": Y[b].tolist()}) + "\n").encode()
        t0 = time.perf_counter(); s.sendall(payload); ack = f.readline(); rtts.append(1000 * (time.perf_counter() - t0))
        if (a // batch) % 500 == 0: print(f"[producer] sent {min(a+batch, N):,}/{N:,}")
    s.sendall(b"DONE\n"); wall = time.time() - t_start
    worker_res = json.loads(f.readline()); s.close()
    r = np.array(rtts)
    res = {"script": VERSION, "role": "producer", "machine": machine(), "events": N, "batch_size": batch,
           "wall_seconds": wall, "events_per_sec": N / wall, "rtt_ms_mean": float(r.mean()),
           "rtt_ms_median": float(np.median(r)), "rtt_ms_p95": float(np.percentile(r, 95)),
           "rtt_ms_max": float(r.max()), "worker": worker_res}
    json.dump(res, open("twonode_producer_results.json", "w"), indent=2)
    e = worker_res["estimates"]
    print(f"\n[producer] DONE: {N:,} events in {wall:.1f} s = {N/wall:,.0f} events/s; batch RTT mean {r.mean():.2f} ms, "
          f"median {np.median(r):.2f}, 95th {np.percentile(r,95):.2f}")
    print(f"[producer] Distributed ATE (units) {e['sales_units']['ate']:+.4f} (SE {e['sales_units']['se']:.4f});  "
          f"log1p {e['log1p_sales']['ate']:+.4f} (SE {e['log1p_sales']['se']:.4f})")
    print("[producer] Saved twonode_producer_results.json. Now run:  python ccpe_twonode_v1.py local")

# =============================================================================
# LOCAL (single-node reference)
# =============================================================================
def run_local(data):
    X, T, Y = build_events(data); N = len(Y); est = Pair(X.shape[1])
    t0 = time.perf_counter()
    for i in range(N): est.update(X[i], T[i], Y[i])
    sec = time.perf_counter() - t0
    res = {"script": VERSION, "role": "local", "machine": machine(), "events": N, "seconds": sec,
           "events_per_sec": N / sec, "estimates": est.result()}
    json.dump(res, open("twonode_local_results.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
    if os.path.exists("twonode_producer_results.json"):
        d = json.load(open("twonode_producer_results.json"))["worker"]["estimates"]
        for k in ("sales_units", "log1p_sales"):
            print(f"[compare] {k}: distributed {d[k]['ate']:+.6f}  single-node {res['estimates'][k]['ate']:+.6f}  "
                  f"difference {d[k]['ate'] - res['estimates'][k]['ate']:+.2e}")
    print("[local] Saved twonode_local_results.json")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["worker", "producer", "local"])
    ap.add_argument("--host"); ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--data", default="eval_cache.pkl")
    a = ap.parse_args()
    if a.mode == "worker": run_worker(a.port)
    elif a.mode == "producer":
        if not a.host: sys.exit("Give the worker's IP:  python ccpe_twonode_v1.py producer --host 192.168.x.x")
        run_producer(a.host, a.port, a.batch, a.data)
    else: run_local(a.data)