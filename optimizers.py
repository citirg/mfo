"""MFO and baseline optimizers (maximization, box constraints [lb, ub]).

All optimizers share the same interface and stop after `max_fe` fitness
evaluations, so they are compared under an identical evaluation budget.
Each returns (best_x, best_f, curve) where curve[e] is the best fitness
found after e+1 evaluations.
"""
import numpy as np


class _Tracker:
    """Wraps the fitness function, enforces the FE budget, records the curve."""

    def __init__(self, f, max_fe):
        self.f, self.max_fe = f, max_fe
        self.curve = []
        self.best_f, self.best_x = -np.inf, None

    @property
    def done(self):
        return len(self.curve) >= self.max_fe

    def __call__(self, x):
        if self.done:
            return -np.inf
        v = self.f(x)
        if v > self.best_f:
            self.best_f, self.best_x = v, np.array(x, copy=True)
        self.curve.append(self.best_f)
        return v

    def result(self):
        c = np.array(self.curve)
        if len(c) < self.max_fe:                       # pad if stopped early
            c = np.concatenate([c, np.full(self.max_fe - len(c), self.best_f)])
        return self.best_x, self.best_f, c


def mfo(f, dim, lb=0.0, ub=1.0, max_fe=3000, pop=30, alpha=0.5, beta=0.5,
        gamma=0.3, sigma_frac=0.3, seed=None):
    """Mudik Flow Optimization.

    X_i <- X_i + (1-C_i)[alpha r1 (X_best - X_i) + beta r2 (X_group - X_i)]
               + C_i gamma r3 eps,      eps ~ N(0, (ub-lb)^2)
    C_i = 1/(P-1) sum_{j!=i} exp(-||X_i - X_j||^2 / sigma^2),
    sigma = sigma_frac * ||ub - lb||.
    """
    rng = np.random.default_rng(seed)
    T = _Tracker(f, max_fe)
    lb, ub = np.full(dim, lb, float), np.full(dim, ub, float)
    span = ub - lb
    sigma = sigma_frac * np.linalg.norm(span)
    X = lb + rng.random((pop, dim)) * span
    for x in X:
        T(x)
    while not T.done:
        group = X.mean(axis=0)
        d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        C = (np.exp(-d2 / sigma ** 2).sum(1) - 1.0) / (pop - 1)
        r1, r2, r3 = (rng.random((pop, 1)) for _ in range(3))
        eps = rng.standard_normal((pop, dim)) * span
        move = alpha * r1 * (T.best_x - X) + beta * r2 * (group - X)
        X = np.clip(X + (1 - C)[:, None] * move + C[:, None] * gamma * r3 * eps, lb, ub)
        for x in X:
            T(x)
    return T.result()


def pso(f, dim, lb=0.0, ub=1.0, max_fe=3000, pop=30, w=0.7298, c1=1.49618,
        c2=1.49618, vmax_frac=0.2, seed=None):
    rng = np.random.default_rng(seed)
    T = _Tracker(f, max_fe)
    lb, ub = np.full(dim, lb, float), np.full(dim, ub, float)
    span = ub - lb
    vmax = vmax_frac * span
    X = lb + rng.random((pop, dim)) * span
    V = np.zeros_like(X)
    F = np.array([T(x) for x in X])
    Pb, Pf = X.copy(), F.copy()
    while not T.done:
        g = Pb[np.argmax(Pf)]
        r1, r2 = rng.random((pop, dim)), rng.random((pop, dim))
        V = np.clip(w * V + c1 * r1 * (Pb - X) + c2 * r2 * (g - X), -vmax, vmax)
        X = np.clip(X + V, lb, ub)
        for i in range(pop):
            fi = T(X[i])
            if fi > Pf[i]:
                Pb[i], Pf[i] = X[i].copy(), fi
    return T.result()


def ga(f, dim, lb=0.0, ub=1.0, max_fe=3000, pop=30, pc=0.8, pm=0.1,
       mut_frac=0.1, seed=None):
    """Real-coded GA: binary tournament, arithmetic crossover, Gaussian
    mutation, one elite."""
    rng = np.random.default_rng(seed)
    T = _Tracker(f, max_fe)
    lb, ub = np.full(dim, lb, float), np.full(dim, ub, float)
    span = ub - lb
    X = lb + rng.random((pop, dim)) * span
    F = np.array([T(x) for x in X])
    while not T.done:
        elite = X[np.argmax(F)].copy()
        def tour():
            a, b = rng.integers(pop, size=2)
            return X[a] if F[a] >= F[b] else X[b]
        kids = [elite]
        while len(kids) < pop:
            p1, p2 = tour(), tour()
            if rng.random() < pc:
                a = rng.random(dim)
                c1, c2 = a * p1 + (1 - a) * p2, a * p2 + (1 - a) * p1
            else:
                c1, c2 = p1.copy(), p2.copy()
            for c in (c1, c2):
                m = rng.random(dim) < pm
                c[m] += rng.standard_normal(m.sum()) * mut_frac * span[m]
                kids.append(np.clip(c, lb, ub))
        X = np.array(kids[:pop])
        F = np.empty(pop)
        F[0] = T.best_f if np.allclose(X[0], T.best_x) else T(X[0])
        for i in range(1, pop):
            F[i] = T(X[i])
    return T.result()


def tlbo(f, dim, lb=0.0, ub=1.0, max_fe=3000, pop=30, seed=None):
    """Teaching-Learning-Based Optimization (two evaluations per learner)."""
    rng = np.random.default_rng(seed)
    T = _Tracker(f, max_fe)
    lb, ub = np.full(dim, lb, float), np.full(dim, ub, float)
    span = ub - lb
    X = lb + rng.random((pop, dim)) * span
    F = np.array([T(x) for x in X])
    while not T.done:
        mean = X.mean(axis=0)
        teacher = X[np.argmax(F)]
        for i in range(pop):                                   # teacher phase
            Tf = rng.integers(1, 3)
            xn = np.clip(X[i] + rng.random(dim) * (teacher - Tf * mean), lb, ub)
            fn = T(xn)
            if fn > F[i]:
                X[i], F[i] = xn, fn
        for i in range(pop):                                   # learner phase
            j = rng.integers(pop - 1)
            j += j >= i
            d = X[i] - X[j] if F[i] > F[j] else X[j] - X[i]
            xn = np.clip(X[i] + rng.random(dim) * d, lb, ub)
            fn = T(xn)
            if fn > F[i]:
                X[i], F[i] = xn, fn
    return T.result()


def grad(f, dim, lb=0.0, ub=1.0, max_fe=3000, step=0.05, h=1e-4, seed=None):
    """Projected gradient ascent with finite-difference gradients, step
    adaptation and random restarts (gradient-based JSPA baseline)."""
    rng = np.random.default_rng(seed)
    T = _Tracker(f, max_fe)
    lb, ub = np.full(dim, lb, float), np.full(dim, ub, float)
    span = ub - lb
    x = lb + rng.random(dim) * span
    fx = T(x)
    a = step
    while not T.done:
        gr = np.empty(dim)
        for d in range(dim):
            e = x.copy()
            e[d] = min(e[d] + h * span[d], ub[d])
            gr[d] = (T(e) - fx) / max(e[d] - x[d], 1e-12)
            if T.done:
                break
        n = np.linalg.norm(gr)
        if T.done or n == 0:
            break
        xn = np.clip(x + a * span * gr / n, lb, ub)
        fn = T(xn)
        if fn > fx:
            x, fx, a = xn, fn, min(a * 1.5, 0.5)
        else:
            a *= 0.5
            if a < 1e-4:                                        # restart
                x = lb + rng.random(dim) * span
                fx, a = T(x), step
    return T.result()


ALGOS = {"Grad-JSPA": grad, "PSO": pso, "GA": ga, "TLBO": tlbo, "MFO": mfo}
