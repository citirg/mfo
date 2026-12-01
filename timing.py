"""Runtime of each optimizer (one process, idle machine), K=N=8, 30 runs."""
import json, time
import numpy as np
from noma import MCNOMA
from optimizers import ALGOS

T = {a: [] for a in ALGOS}
for r in range(30):
    m = MCNOMA(K=8, N=8, M=2, P_max=1.0, seed=100 + r)
    for a, fn in ALGOS.items():
        t = time.perf_counter()
        fn(m.wsr, m.dim, max_fe=3000, seed=10_000 + r)
        T[a].append(time.perf_counter() - t)
json.dump(T, open("results/results_timing.json", "w"))
print({a: round(float(np.mean(v)), 4) for a, v in T.items()})
