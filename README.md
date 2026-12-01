# MFO

Python implementation of **MFO**, a population-based metaheuristic, with
baselines (PSO, GA, TLBO, projected-gradient) and the experiments for
weighted sum rate (WSR) maximization in downlink multicarrier NOMA.

## Files

| File | Content |
|---|---|
| `mfo.py` | Shortcut: `from mfo import mfo` |
| `optimizers.py` | MFO, PSO, GA, TLBO and the gradient baseline (same interface, fixed evaluation budget) |
| `noma.py` | MC-NOMA WSR model: path loss, Rayleigh fading, SIC, top-M users per subcarrier |
| `demo.py` | Runs all methods on one channel realization |
| `run_experiments.py` | 30 channel realizations: main scenario, fixed channel, P_max sweep, scalability, sensitivity |
| `timing.py` | Runtime measurement |
| `analyze.py` | Statistics (Friedman, Wilcoxon) and figures |
| `results/` | Raw results (JSON) |

## Usage

```bash
pip install -r requirements.txt
python demo.py
python run_experiments.py          # all experiments (or: main fixed pmax scale sens)
python timing.py && python analyze.py
```

MFO parameters (defaults): `alpha=0.5`, `beta=0.5`, `gamma=0.3`, `sigma_frac=0.3`,
population 30, budget 3000 fitness evaluations.
