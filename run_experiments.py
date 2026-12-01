"""Revised experiments: 30 independent channel realizations per scenario,
equal FE budget (3000) and population (30) for all metaheuristics."""
import json, time, sys
import numpy as np
from noma import MCNOMA
from optimizers import ALGOS, mfo

FE, RUNS, SEED0 = 3000, 30, 100   # evaluation seeds 100..129 (tuning used 0..9)
out = {}

def run(K, N, P_max, runs=RUNS, curves=False):
    R = {a: {"wsr": [], "time": []} for a in ALGOS}
    C = {a: np.zeros(FE) for a in ALGOS}
    for r in range(runs):
        m = MCNOMA(K=K, N=N, M=2, P_max=P_max, seed=SEED0 + r)
        for a, fn in ALGOS.items():
            t = time.perf_counter()
            _, f, c = fn(m.wsr, m.dim, max_fe=FE, seed=10_000 + r)
            R[a]["time"].append(time.perf_counter() - t)
            R[a]["wsr"].append(f / 1e6)                        # Mbit/s
            C[a] += c / 1e6 / runs
    if curves:
        return R, {a: C[a][::30].tolist() for a in ALGOS}
    return R

which = sys.argv[1:] or ["main", "pmax", "scale", "fixed", "sens"]

if "main" in which:
    R, curves = run(8, 8, 1.0, curves=True)
    out["main"] = {"res": R, "curves": curves}
if "fixed" in which:                      # algorithmic variability on one channel
    m = MCNOMA(K=8, N=8, M=2, P_max=1.0, seed=SEED0)
    out["fixed"] = {a: [fn(m.wsr, m.dim, max_fe=FE, seed=20_000 + r)[1] / 1e6
                        for r in range(RUNS)] for a, fn in ALGOS.items()}
if "pmax" in which:
    out["pmax"] = {str(p): run(8, 8, p) for p in
                   [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]}
if "scale" in which:
    out["scale"] = {f"{K}x{N}": run(K, N, 1.0) for K, N in
                    [(4, 4), (8, 8), (12, 12), (16, 16)]}
if "sens" in which:                       # one-at-a-time sensitivity, pilot seeds 0..9
    base = dict(alpha=0.5, beta=0.5, gamma=0.3, sigma_frac=0.3)
    grid = {"alpha": [0.25, 0.5, 1.0, 1.5], "beta": [0.25, 0.5, 1.0, 1.5],
            "gamma": [0.05, 0.1, 0.3, 0.5], "sigma_frac": [0.1, 0.3, 0.5, 1.0]}
    ms = [MCNOMA(K=8, N=8, M=2, P_max=1.0, seed=s) for s in range(10)]
    S = {}
    for k, vals in grid.items():
        for v in vals:
            p = dict(base, **{k: v})
            S[f"{k}={v}"] = float(np.mean([mfo(m.wsr, m.dim, max_fe=FE, seed=30_000 + i, **p)[1]
                                          for i, m in enumerate(ms)]) / 1e6)
    out["sens"] = S

json.dump(out, open(f"results/results_{'_'.join(which)}.json", "w"))
print("done", which)
