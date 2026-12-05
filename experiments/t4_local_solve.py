"""Randomized check of the local implicit T^4 exchange step (one cell, one time step).

Backward-Euler step of the gray energy exchange between radiation (E, F) and gas
temperature T with heat capacity Cv:

    E = (E* + beta * a T^4) / (1 + beta),      F = F* / (1 + beta_t),

where T solves the scalar equation
    h(T) = Cv (T - T^n) + beta (a T^4 + Cv T - E_tot) = 0,   E_tot = E* + Cv T^n,
with beta = c sigma_a dt, beta_t = c sigma_t dt >= beta.

Newton's method is started from T0 = max(T^n, E_tot / Cv), above the root. Because h is
increasing and convex for T > 0, the iterates should decrease monotonically to the root,
and the update should stay realizable (T > 0, E > 0, |F| <= E) for any realizable input.

This script samples 20,000 random states over many orders of magnitude and counts
realizability violations, non-monotone Newton steps and the maximum number of Newton
iterations. Run:  python experiments/t4_local_solve.py
"""
import numpy as np


def solve_cell(a, Cv, Tn, Es, Fs, beta, beta_t, tol=1e-14, maxit=200):
    Et = Es + Cv * Tn

    def h(T):
        return Cv * (T - Tn) + beta * (a * T**4 + Cv * T - Et)

    def dh(T):
        return Cv + beta * (4 * a * T**3 + Cv)

    T = max(Tn, Et / Cv)
    monotone = True
    for it in range(maxit):
        Tnew = T - h(T) / dh(T)
        if Tnew > T * (1 + 1e-12):
            monotone = False
            break
        if abs(Tnew - T) <= tol * T:
            T = Tnew
            break
        T = Tnew
    E = (Es + beta * a * T**4) / (1 + beta)
    F = Fs / (1 + beta_t)
    return T, E, F, it + 1, monotone


def random_trials(trials=20000, seed=0):
    rng = np.random.default_rng(seed)
    viol = nonmono = maxit = 0
    for _ in range(trials):
        a = 10 ** rng.uniform(-3, 1)
        Cv = 10 ** rng.uniform(-3, 2)
        Tn = 10 ** rng.uniform(-2, 1)
        Es = 10 ** rng.uniform(-4, 2)
        Fs = Es * rng.uniform(-1, 1)
        beta = 10 ** rng.uniform(-6, 12)
        beta_t = beta * (1 + 10 ** rng.uniform(-3, 2))  # sigma_t >= sigma_a
        T, E, F, its, mono = solve_cell(a, Cv, Tn, Es, Fs, beta, beta_t)
        nonmono += not mono
        maxit = max(maxit, its)
        if not (T > 0 and E > 0 and abs(F) <= E * (1 + 1e-12)):
            viol += 1
    return dict(trials=trials, violations=viol, non_monotone=nonmono, max_newton_its=maxit)


if __name__ == "__main__":
    r = random_trials()
    print(f"trials={r['trials']} realizability violations={r['violations']} "
          f"non-monotone Newton={r['non_monotone']} max Newton its={r['max_newton_its']}")
