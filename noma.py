"""Downlink multicarrier NOMA (MC-NOMA) weighted-sum-rate (WSR) model.

K users share N orthogonal subcarriers of a single-cell base station. At most
M users are superposed on each subcarrier and decoded with successive
interference cancellation (SIC) in descending order of channel gain, so user k
on subcarrier n only sees interference from users with a stronger channel.

A candidate solution is a vector x in [0, 1]^(K*N). It is mapped to a feasible
joint subcarrier and power allocation by (i) keeping the M largest entries of
each subcarrier column (subcarrier assignment) and (ii) scaling the remaining
entries so that the total transmit power equals P_max (power allocation).
"""
import numpy as np


class MCNOMA:
    def __init__(self, K=8, N=8, M=2, P_max=1.0, B=5e6, cell_radius=500.0,
                 min_dist=50.0, noise_psd_dbm=-174.0, noise_figure_db=9.0,
                 seed=0):
        rng = np.random.default_rng(seed)
        self.K, self.N, self.M, self.P_max, self.B = K, N, M, P_max, B
        self.dim = K * N
        # user positions, path loss 128.1 + 37.6 log10(d[km]) dB, Rayleigh fading
        d = rng.uniform(min_dist, cell_radius, size=K)
        pl_db = 128.1 + 37.6 * np.log10(d / 1000.0)
        fading = rng.exponential(1.0, size=(K, N))
        self.g = (10 ** (-pl_db / 10))[:, None] * fading            # K x N
        noise_dbm = noise_psd_dbm + 10 * np.log10(B / N) + noise_figure_db
        self.noise = 10 ** ((noise_dbm - 30) / 10)                   # W per subcarrier
        self.w = rng.uniform(0.5, 1.5, size=K)                       # user weights
        self.w = self.w / self.w.mean()
        # SIC order per subcarrier (strongest first)
        self.order = np.argsort(-self.g, axis=0)
        self.g_sorted = np.take_along_axis(self.g, self.order, axis=0)
        self.n_evals = 0

    def allocate(self, x):
        """Map x in [0,1]^(K*N) to a feasible K x N power matrix."""
        P = np.clip(np.asarray(x, float).reshape(self.K, self.N), 0.0, None)
        if self.M < self.K:
            # keep exactly the top-M users per subcarrier
            rank = np.argsort(-P, axis=0, kind="stable")
            mask = np.zeros_like(P, bool)
            np.put_along_axis(mask, rank[:self.M], True, axis=0)
            P = np.where(mask, P, 0.0)
        s = P.sum()
        return P * (self.P_max / s) if s > 0 else P

    def rates(self, P):
        """Per-user rates (bit/s) for a K x N power matrix."""
        Ps = np.take_along_axis(P, self.order, axis=0)
        # interference from stronger users = exclusive cumulative power
        cum = np.cumsum(Ps, axis=0) - Ps
        sinr = self.g_sorted * Ps / (self.g_sorted * cum + self.noise)
        r_sorted = (self.B / self.N) * np.log2(1.0 + sinr)
        r = np.zeros_like(r_sorted)
        np.put_along_axis(r, self.order, r_sorted, axis=0)
        return r.sum(axis=1)

    def wsr(self, x):
        self.n_evals += 1
        return float(self.w @ self.rates(self.allocate(x)))
