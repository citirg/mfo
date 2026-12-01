"""Example: maximize the WSR of one MC-NOMA instance with MFO and the baselines."""
from noma import MCNOMA
from optimizers import ALGOS

if __name__ == "__main__":
    m = MCNOMA(K=8, N=8, M=2, P_max=1.0, seed=100)
    for name, fn in ALGOS.items():
        _, f, _ = fn(m.wsr, m.dim, max_fe=3000, seed=1)
        print(f"{name:10s} WSR = {f / 1e6:.2f} Mbit/s")
