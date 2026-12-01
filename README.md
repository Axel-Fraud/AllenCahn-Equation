# Allen–Cahn phase separation

Finite difference simulations for MATH550A at Colorado School of Mines. On a 64 × 64 cell-centered grid, the basic Allen–Cahn model develops a net negative phase from a seeded random field. A global mass correction keeps the grid sum within 4 × 10⁻¹³ of its initial value in the same experiment.

![Conservative phase separation from random initial data](results/problem2_conservative_snapshots.png)

## Reproduce the experiments

From the repository root, use a Python environment with NumPy, SciPy, and Matplotlib.

```sh
python -m pip install -r requirements.txt
python problem1.py
python problem2.py
python problem3.py
```

| Script | Initial field | Method |
| --- | --- | --- |
| problem1.py | Gaussian noise, seed 0 | Basic operator splitting |
| problem2.py | Same realization | Mass-conserving splitting |
| problem3.py | Smooth checkerboard | Mass-conserving splitting |

Each script uses the shared solver in `allen_cahn_core.py` and writes two figures and a CSV to `results/`. The CSV records the unweighted grid sum at every step, including the initial condition. Multiplication by the cell area gives the midpoint approximation to the phase integral.

## Report

Compile `main.tex` with pdfLaTeX from the repository root, or upload the source and the `results/` directory together to Overleaf. The report uses the six PNG figures directly.
