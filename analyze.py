"""Tables (as LaTeX snippets) and figures for the revised manuscript."""
import json
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = ["Grad-JSPA", "PSO", "GA", "TLBO", "MFO"]
STY = {"Grad-JSPA": ("#7f7f7f", "s", "--"), "PSO": ("#1f77b4", "o", "-"),
       "GA": ("#2ca02c", "^", "-"), "TLBO": ("#9467bd", "D", "-"),
       "MFO": ("#d62728", "*", "-")}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True,
                     "grid.alpha": 0.3, "legend.fontsize": 7})

main = json.load(open("results/results_main.json"))["main"]
fixed = json.load(open("results/results_fixed.json"))["fixed"]
pmax = json.load(open("results/results_pmax.json"))["pmax"]
scale = json.load(open("results/results_scale.json"))["scale"]
sens = json.load(open("results/results_sens.json"))["sens"]
timing = json.load(open("results/results_timing.json"))
out = {}

# ---- main statistics
R = main["res"]
W = np.array([R[a]["wsr"] for a in A])
ranks = stats.rankdata(-W, axis=0).mean(axis=1)
fr = stats.friedmanchisquare(*W)
rows = []
for i, a in enumerate(A):
    w = W[i]
    p = "--" if a == "MFO" else stats.wilcoxon(W[A.index("MFO")], w).pvalue
    gap = 100 * (W[A.index("MFO")] - w) / w
    rows.append(dict(alg=a, mean=w.mean(), std=w.std(ddof=1), best=w.max(),
                     worst=w.min(), rank=ranks[i], p=p,
                     gap=None if a == "MFO" else gap.mean(),
                     win=None if a == "MFO" else int((W[A.index("MFO")] > w).sum())))
out["main"] = rows
out["friedman"] = (fr.statistic, fr.pvalue)

# ---- fixed channel (algorithmic variability)
out["fixed"] = {a: (np.mean(fixed[a]), np.std(fixed[a], ddof=1), np.min(fixed[a]),
                    np.max(fixed[a])) for a in A}

# ---- timing
out["timing"] = {a: (np.mean(timing[a]), np.std(timing[a], ddof=1)) for a in A}

# ---- scalability
out["scale"] = {}
for sc, R2 in scale.items():
    Wsc = np.array([R2[a]["wsr"] for a in A])
    rk = stats.rankdata(-Wsc, axis=0).mean(axis=1)
    out["scale"][sc] = {a: (Wsc[i].mean(), Wsc[i].std(ddof=1), rk[i],
                            "--" if a == "MFO" else stats.wilcoxon(Wsc[4], Wsc[i]).pvalue,
                            np.mean(R2[a]["time"])) for i, a in enumerate(A)}

# ---- pmax
P = sorted(pmax, key=float)
out["pmax"] = {a: [np.mean(pmax[p][a]["wsr"]) for p in P] for a in A}
out["sens"] = sens
json.dump(out, open("results/summary.json", "w"), indent=1, default=float)

# ---- Figure: convergence + WSR vs Pmax
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
fe = np.arange(len(main["curves"]["MFO"])) * 30 + 1
for a in A:
    c, m, ls = STY[a]
    ax[0].plot(fe, main["curves"][a], color=c, ls=ls, lw=1.3, label=a)
ax[0].set_xlabel("Function evaluations")
ax[0].set_ylabel("Mean best WSR (Mbit/s)")
ax[0].set_title("(a) Convergence ($K=N=8$, $P_{\\max}=1$ W)")
ax[0].set_ylim(bottom=40)
ax[0].legend(loc="lower right", ncol=2)
pv = [float(p) for p in P]
for a in A:
    c, m, ls = STY[a]
    ax[1].plot(pv, out["pmax"][a], color=c, marker=m, ms=4, ls=ls, lw=1.1, label=a)
ax[1].set_xlabel("$P_{\\max}$ (W)")
ax[1].set_ylabel("Mean WSR (Mbit/s)")
ax[1].set_title("(b) WSR versus $P_{\\max}$ (30 runs each)")
ax[1].legend(loc="lower right", ncol=2)
fig.tight_layout()
fig.savefig("fig_results.pdf")

# ---- Figure: per-run gap to best metaheuristic (box plot)
fig, ax = plt.subplots(figsize=(3.4, 2.2))
best = W[1:].max(axis=0)
gaps = [100 * (W[i] - best) / best for i in range(len(A))]
bp = ax.boxplot(gaps, tick_labels=A, patch_artist=True, widths=0.55,
                medianprops=dict(color="k"))
for patch, a in zip(bp["boxes"], A):
    patch.set_facecolor(STY[a][0]); patch.set_alpha(0.5)
ax.set_ylabel("Gap to best metaheuristic (%)")
ax.set_ylim(-60, 2)
fig.tight_layout()
fig.savefig("fig_box.pdf")
print(json.dumps(out, indent=1, default=float)[:4000])
