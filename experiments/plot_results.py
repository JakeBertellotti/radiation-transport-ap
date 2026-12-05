"""Draw results/telegraph_wb_results.png from the schemes and the saved tables.

(a) relative error vs eps at N = 100 for implicit upwind and the two well-balanced schemes;
(b) error of the fully implicit WB scheme vs N for several eps, with the worst case over eps.

Run from the repository root after experiments/convergence_and_checks.py:
    python experiments/plot_results.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from telegraph_wb import run  # noqa: E402

RES = os.path.join(ROOT, "results")

if __name__ == "__main__":
    cv = pd.read_csv(os.path.join(RES, "convergence_wb_implicit.csv"), index_col=0)
    cv.columns = cv.columns.astype(int)
    sup = pd.read_csv(os.path.join(RES, "sup_over_eps.csv"))

    eps_d = np.logspace(-6, 0, 25)
    names = {"upwind_implicit": "implicit upwind", "wb_imex": "well-balanced IMEX",
             "wb_implicit": "well-balanced implicit"}
    cols = {"upwind_implicit": "#9a9a9a", "wb_imex": "#6baed6", "wb_implicit": "#08519c"}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(wspace=0.38))
    for sc in names:
        err = [run(sc, e)["relerr"] for e in eps_d]
        a1.loglog(eps_d, err, "-o", ms=2.5, lw=1.6 if sc == "wb_implicit" else 1.0,
                  color=cols[sc], label=names[sc])
    a1.set_xlabel("scaled mean free path ε")
    a1.set_ylabel("relative ℓ² error in u at t = 0.02")
    a1.set_title("(a) Well-balanced schemes stay accurate as ε → 0", loc="left", fontsize=8)
    a1.legend(frameon=False, fontsize=6, loc="center left")
    a1.set_ylim(1.8e-4, 2)

    Ns = np.array([50, 100, 200, 400])
    for e, c in zip([1.0, 1e-2, 1e-6], ["#c6dbef", "#6baed6", "#4292c6"]):
        row = cv.loc[cv.index[np.isclose(cv.index.values, e)][0], Ns].values
        a2.loglog(Ns, row, "-", color=c, lw=0.9)
        a2.text(Ns[-1] * 1.08, row[-1], f"ε = {e:g}", fontsize=6, va="center")
    a2.loglog(Ns, sup.sup_err.values, "-o", color="#08519c", lw=1.8, ms=3.5)
    a2.text(Ns[-1] * 1.08, sup.sup_err.values[-1], "worst case\n(ε = 0.1)", fontsize=6,
            va="center", color="#08519c")
    ref = sup.sup_err.values[0] * (Ns[0] / Ns) * 0.45
    a2.loglog(Ns, ref, "--", color="#555", lw=0.8)
    a2.text(Ns[2], ref[2] * 0.55, "slope −1", fontsize=6, color="#555", va="top")
    a2.set_xlabel("cells N")
    a2.set_ylabel("relative ℓ² error in u")
    a2.set_title("(b) Worst-case error converges at first order", loc="left", fontsize=8)
    a2.set_xlim(40, 1000)
    a2.set_xticks(Ns)
    a2.set_xticklabels([str(n) for n in Ns])
    a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    fig.savefig(os.path.join(RES, "telegraph_wb_results.png"), dpi=300, bbox_inches="tight")
    print("wrote", os.path.join(RES, "telegraph_wb_results.png"))
