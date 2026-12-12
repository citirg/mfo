# Mudik Flow Optimization (MFO): A Human-Behavior-Inspired Metaheuristic for Weighted Sum Rate Maximization in Multicarrier NOMA Systems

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

## Citation

If you use this code, please cite the paper:

N. G. Akbari, M. F. Rafi, A. T. Abdalla, A. G. Putrada, A. S. Kurniasari, Wahidin, and S. A. M. Fiona,
"Mudik Flow Optimization (MFO): A Human-Behavior-Inspired Metaheuristic for Weighted Sum Rate
Maximization in Multicarrier NOMA Systems," *Jurnal TEKTRIKA*, 2026 (under review).

```bibtex
@article{akbari2026mfo,
  title   = {Mudik Flow Optimization ({MFO}): A Human-Behavior-Inspired Metaheuristic for Weighted Sum Rate Maximization in Multicarrier {NOMA} Systems},
  author  = {Akbari, Naufal Gazel and Rafi, Muhammad Fa'iz and Abdalla, Abdi T. and Putrada, Aji Gautama and Kurniasari, Andi Shafiradyah and Wahidin and Fiona, Sri Anggeny Marta},
  journal = {Jurnal TEKTRIKA},
  year    = {2026},
  note    = {Under review}
}
```
