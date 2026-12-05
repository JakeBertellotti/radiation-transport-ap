"""Telegraph (Goldstein-Taylor) model: upwind vs. well-balanced (WB) schemes.

Reproduces the tables in "A First Theorem" note:
  u_t + v_x/eps = 0,  v_t + u_x/eps = -(sigma/eps^2) v   on [0,1), periodic,
in characteristic variables w+- = u +- v (realizable iff w+- >= 0).
Run:  python telegraph_wb.py
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla

def shift(N, d):  # (S x)_j = x_{j+d}, periodic
    return sp.csr_matrix((np.ones(N), (np.arange(N), (np.arange(N) + d) % N)), shape=(N, N))

def operators(N, dx, dt, eps, sigma, scheme):
    """Return (A, B) with A w^{n+1} = B w^n."""
    I, Sm, Sp = sp.identity(N, format="csr"), shift(N, -1), shift(N, +1)
    lam, b = dt / (eps * dx), sigma * dt / (2 * eps**2)
    mu = 2 * eps / (2 * eps + sigma * dx)          # well-balanced factor
    lm, c = lam * mu, lam * (1 - mu)
    if scheme == "upwind_explicit":    # explicit upwind transport + implicit source
        A = sp.bmat([[(1 + b) * I, -b * I], [-b * I, (1 + b) * I]], format="csc")
        B = sp.bmat([[(1 - lam) * I + lam * Sm, None], [None, (1 - lam) * I + lam * Sp]], format="csr")
    elif scheme == "upwind_implicit":
        A = sp.bmat([[(1 + lam + b) * I - lam * Sm, -b * I], [-b * I, (1 + lam + b) * I - lam * Sp]], format="csc")
        B = sp.identity(2 * N, format="csr")
    elif scheme == "wb_imex":          # WB transport explicit, relaxation implicit (Prop. 3)
        A = sp.bmat([[(1 + c) * I, -c * I], [-c * I, (1 + c) * I]], format="csc")
        B = sp.bmat([[(1 - lm) * I + lm * Sm, None], [None, (1 - lm) * I + lm * Sp]], format="csr")
    elif scheme == "wb_implicit":      # fully implicit WB (Theorems 1-2)
        A = sp.bmat([[(1 + lam) * I - lm * Sm, -c * I], [-c * I, (1 + lam) * I - lm * Sp]], format="csc")
        B = sp.identity(2 * N, format="csr")
    return A, B

def default_dt(scheme, eps, dx, sigma, cfl=0.9):
    if scheme == "upwind_explicit": return cfl * eps * dx
    if scheme == "wb_imex": return cfl * (eps * dx + sigma * dx**2 / 2)
    return cfl * sigma * dx**2 / 2

def exact_mode(eps, sigma, k=2 * np.pi):
    A = np.array([[0, -1j * k / eps], [-1j * k / eps, -sigma / eps**2]])
    s, V = np.linalg.eig(A); i = np.argmax(s.real)
    return s[i], V[:, i] / V[0, i]

def run(scheme, eps, N=100, sigma=1.0, T=0.02, init="mode", dt=None):
    dx = 1.0 / N; x = (np.arange(N) + 0.5) * dx
    dt = default_dt(scheme, eps, dx, sigma) if dt is None else dt
    nsteps = int(np.ceil(T / dt)); dt = T / nsteps
    if init == "mode":
        s, vec = exact_mode(eps, sigma); ph = np.exp(2j * np.pi * x)
        u, v = (vec[0] * ph).real, (vec[1] * ph).real
    else:
        u, v = np.where(np.abs(x - 0.5) < 0.1, 1.0, 0.0), np.zeros(N)
    w = np.concatenate([u + v, u - v]); wmin = w.min()
    A, B = operators(N, dx, dt, eps, sigma, scheme); lu = spla.splu(A)
    for _ in range(nsteps):
        w = lu.solve(B @ w); wmin = min(wmin, w.min())
    out = dict(steps=nsteps, wmin=wmin)
    if init == "mode":
        u = 0.5 * (w[:N] + w[N:]); ue = (vec[0] * np.exp(s * T) * ph).real
        out["relerr"] = np.linalg.norm(u - ue) / np.linalg.norm(ue)
    return out

if __name__ == "__main__":
    print("scheme | steps@eps=1e-4 | rel. error@eps=1e-3 | min w+- (box data, eps=1..1e-4)")
    for sc in ["upwind_explicit", "upwind_implicit", "wb_imex", "wb_implicit"]:
        mins = min(run(sc, e, init="box")["wmin"] for e in [1, 1e-1, 1e-2, 1e-3, 1e-4])
        print(f"{sc:16s} | {run(sc, 1e-4)['steps']:6d} | {run(sc, 1e-3)['relerr']:.4g} | {mins:.3g}")
    # Theorem 1 check: Z-matrix, unit row/column sums, nonnegative inverse
    N = 100; dx = 1 / N; worst = 0.0; minv = np.inf
    for eps in [1, 1e-2, 1e-4, 1e-6]:
        for f in [1e-3, 0.45, 10, 1000]:
            A = operators(N, dx, f * dx**2, eps, 1.0, "wb_implicit")[0].toarray()
            off = A - np.diag(np.diag(A)); assert off.max() <= 0
            worst = max(worst, abs(A.sum(1) - 1).max(), abs(A.sum(0) - 1).max())
            minv = min(minv, np.linalg.inv(A).min())
    print(f"Theorem 1 check: max |row/col sum - 1| = {worst:.2e}, min entry of A^-1 = {minv:.3g}")
    # worst case over eps under refinement
    eps_grid = np.logspace(-6, 0, 25); prev = None
    for N in [50, 100, 200, 400]:
        e = max(run("wb_implicit", ep, N=N)["relerr"] for ep in eps_grid)
        print(f"N={N:4d}  sup_eps error = {e:.3g}" + ("" if prev is None else f"   order = {np.log2(prev / e):.2f}")); prev = e
