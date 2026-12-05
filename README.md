# Realizable, asymptotic-preserving schemes for radiation transport

Numerical schemes for radiation transport that stay **realizable** (positive energy, flux
bounded by energy) and **asymptotic-preserving** (correct in the diffusion limit) for any
mean free path and any time step. The current code covers the 1D telegraph
(Goldstein–Taylor) model, a first step toward the photon M1 system with T⁴ gas coupling.

$$
u_t + \frac{1}{\varepsilon} v_x = 0, \qquad
v_t + \frac{1}{\varepsilon} u_x = -\frac{\sigma}{\varepsilon^2} v
\qquad \text{on } [0,1) \text{, periodic,}
$$

written in characteristic variables $w^\pm = u \pm v$ (realizable iff $w^\pm \ge 0$).

## Results

![Error vs mean free path and grid refinement](results/telegraph_wb_results.png)

- **Matrix structure.** The fully implicit well-balanced (WB) upwind scheme has a matrix
  with non-positive off-diagonal entries (a Z-matrix) and unit row and column sums, for
  every ε and Δt checked (ε from 1 to 10⁻⁶, Δt/Δx² from 10⁻³ to 10³). That gives
  realizability, a discrete maximum principle and conservation with no step-size
  condition, and the ε → 0 limit is backward-Euler heat flow with D = 1/σ.
- **Diffusive regime.** At ε = 10⁻³ (N = 100), ordinary upwind schemes have about 98%
  relative error; the WB schemes have 0.07% (IMEX) and 0.11% (implicit).
- **Cost.** At ε = 10⁻⁴, explicit upwind needs 22,223 time steps; the implicit WB scheme
  needs 445.
- **Uniform accuracy.** The worst-case error over 25 values of ε ∈ [10⁻⁶, 1] falls from
  0.0841 to 0.00996 as N goes from 50 to 400 (observed order 1.01). The worst case is at
  ε = 0.1, the transition between transport and diffusion.
- **Local T⁴ step.** In 20,000 random states spanning many orders of magnitude, the
  implicit radiation–gas energy exchange solved by Newton's method stayed realizable, with
  monotone iterates and at most 43 Newton iterations.

Scope: the matrix-structure result is for the 1D linear model and is close to known work
(Jin & Levermore 1996; Gosse & Toscani 2002, 2003). Open questions this project targets:
an error estimate uniform in ε, whether the M-matrix property survives in 2D, and the
nonlinear M1 + T⁴ coupling.

## Repository layout

| Path | What it is |
| --- | --- |
| `telegraph_wb.py` | Four schemes (explicit/implicit upwind, WB IMEX, WB implicit); `python telegraph_wb.py` prints the main tables |
| `experiments/convergence_and_checks.py` | Regenerates the CSV tables in `results/` |
| `experiments/t4_local_solve.py` | Randomized realizability check of the local implicit T⁴ step |
| `experiments/plot_results.py` | Redraws `results/telegraph_wb_results.png` |
| `results/` | Saved tables and figure |
| `tests/` | pytest suite (matrix structure, realizability, accuracy, convergence order) |

## Run

```bash
pip install -r requirements.txt
python telegraph_wb.py                          # main tables (about a minute)
python experiments/convergence_and_checks.py    # regenerate results/*.csv
python experiments/t4_local_solve.py
pytest -q
```

Requires Python 3.9+ with NumPy, SciPy, pandas and Matplotlib.

## References

- S. Jin and C. D. Levermore, Numerical schemes for hyperbolic conservation laws with stiff
  relaxation terms, *J. Comput. Phys.* 126 (1996) 449–467. doi:10.1006/jcph.1996.0149
- L. Gosse and G. Toscani, An asymptotic-preserving well-balanced scheme for the hyperbolic
  heat equations, *C. R. Math.* 334 (2002) 337–342. doi:10.1016/S1631-073X(02)02257-4
- L. Gosse and G. Toscani, Space localization and well-balanced schemes for discrete kinetic
  models in diffusive regimes, *SIAM J. Numer. Anal.* 41 (2003) 641–658.
  doi:10.1137/S0036142901399392
- E. W. Larsen, J. E. Morel and W. F. Miller, Asymptotic solutions of numerical transport
  problems in optically thick, diffusive regimes, *J. Comput. Phys.* 69 (1987) 283–324.

## Author

Jake Bertellotti, Claremont Graduate University. MIT License (see `LICENSE`).
