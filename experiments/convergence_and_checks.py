"""Regenerate the result tables in results/ for the telegraph model.

Writes:
  results/mmatrix_checks.csv           Z-matrix / unit row and column sums / A^-1 >= 0 over (eps, dt)
  results/eps_sweep.csv                relative error vs eps at N = 100 for three schemes
  results/convergence_wb_implicit.csv  error of the fully implicit WB scheme vs N for several eps
  results/sup_over_eps.csv             worst-case error over 25 eps values vs N, with observed order

Run from the repository root:  python experiments/convergence_and_checks.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from telegraph_wb import operators, run  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def mmatrix_checks(N=100, sigma=1.0):
    dx = 1 / N
    recs = []
    for eps in [1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6]:
        for dtf in [1e-3, 0.45, 10, 1000]:  # dt = dtf * dx^2
            A, _ = operators(N, dx, dtf * dx**2, eps, sigma, "wb_implicit")
            Ad = A.toarray()
            off = Ad - np.diag(np.diag(Ad))
            Ainv = np.linalg.inv(Ad)
            recs.append(dict(
                eps=eps, dt_over_dx2=dtf, max_offdiag=off.max(),
                rowsum_dev=np.abs(Ad.sum(1) - 1).max(),
                colsum_dev=np.abs(Ad.sum(0) - 1).max(),
                min_inv=Ainv.min(), inf_norm_inv=np.abs(Ainv).sum(1).max()))
    return pd.DataFrame(recs)


def eps_sweep():
    epss = [1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-6]
    return pd.DataFrame([
        dict(eps=e, **{sc: run(sc, e)["relerr"] for sc in ["upwind_implicit", "wb_imex", "wb_implicit"]})
        for e in epss])


def convergence():
    rows = [dict(eps=e, N=n, err=run("wb_implicit", e, N=n)["relerr"])
            for e in [1, 1e-1, 1e-2, 1e-3, 1e-6] for n in [50, 100, 200, 400]]
    return pd.DataFrame(rows).pivot(index="eps", columns="N", values="err")


def sup_over_eps():
    eps_f = np.logspace(-6, 0, 25)
    sup = []
    for n in [50, 100, 200, 400]:
        errs = [run("wb_implicit", e, N=n)["relerr"] for e in eps_f]
        sup.append(dict(N=n, sup_err=max(errs), argmax_eps=eps_f[int(np.argmax(errs))]))
    sup = pd.DataFrame(sup)
    sup["order"] = np.r_[np.nan, np.log2(sup.sup_err.values[:-1] / sup.sup_err.values[1:])]
    return sup


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    mm = mmatrix_checks()
    print("max off-diagonal:", mm.max_offdiag.max(),
          "| max row/col sum deviation:", max(mm.rowsum_dev.max(), mm.colsum_dev.max()),
          "| min entry of A^-1:", mm.min_inv.min())
    mm.to_csv(os.path.join(OUT, "mmatrix_checks.csv"), index=False)

    sw = eps_sweep()
    print(sw.to_string(float_format=lambda v: "%.3g" % v))
    sw.to_csv(os.path.join(OUT, "eps_sweep.csv"), index=False)

    cv = convergence()
    print(cv.to_string(float_format=lambda v: "%.3g" % v))
    cv.to_csv(os.path.join(OUT, "convergence_wb_implicit.csv"))

    sup = sup_over_eps()
    print(sup.to_string(float_format=lambda v: "%.3g" % v))
    sup.to_csv(os.path.join(OUT, "sup_over_eps.csv"), index=False)
