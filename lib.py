"""Channels and robustness programs used by the scripts of this deposit (numpy + cvxpy).

chan_phase, chan_depol, chan_amp : qutrit noise channels, visibility exp(-kappa t)
tsr(asm, settings)               : temporal steering robustness (semidefinite program)
tnr(P)                           : temporal nonlocality robustness (linear program)

All published numbers were computed with MOSEK.  Without MOSEK the scripts fall back to SCS and some
numbers change (e.g. the CGLMP threshold found by bisection), so compute_curves.py refuses to run.
Note: chan_amp labels the levels in the opposite order to the paper (it damps towards |2>, the paper
towards |0>); the two conventions differ by the relabelling j -> 2-j, which leaves all reported numbers unchanged.
"""
from itertools import product
import numpy as np
import cvxpy as cp

DEFAULT_SOLVER = "MOSEK" if "MOSEK" in cp.installed_solvers() else "SCS"
if DEFAULT_SOLVER != "MOSEK":
    import warnings
    warnings.warn("MOSEK not available: falling back to SCS; the published values were computed with MOSEK")


def chan_phase(rho, t, kappa=1.0):
    """Phase damping: every off-diagonal element is multiplied by exp(-kappa t)."""
    e = np.exp(-kappa * t)
    out = rho.copy()
    for i, j in ((0, 1), (0, 2), (1, 2)):
        out[i, j] *= e
        out[j, i] *= e
    return out


def chan_depol(rho, t, kappa=1.0, d=3):
    """Depolarizing channel E(rho) = v rho + (1 - v) tr(rho) 1/d with v = exp(-kappa t)."""
    e = np.exp(-kappa * t)
    return e * rho + (1 - e) * np.eye(d) / d * np.trace(rho)


def chan_amp(rho, t, kappa=1.0):
    """Cascade amplitude damping of a qutrit (closed-form solution of the master equation)."""
    e = np.exp(-kappa * t)
    e2 = np.exp(-2 * kappa * t)
    e1h = np.exp(-kappa * t / 2)
    e3h = np.exp(-3 * kappa * t / 2)
    out = np.zeros_like(rho)
    out[0, 0] = e2 * rho[0, 0]
    out[0, 1] = e3h * rho[0, 1]
    out[0, 2] = e * rho[0, 2]
    out[1, 0] = e3h * rho[1, 0]
    out[1, 1] = 2 * (e - e2) * rho[0, 0] + e * rho[1, 1]
    out[1, 2] = np.sqrt(2) * (e1h - e3h) * rho[0, 1] + e1h * rho[1, 2]
    out[2, 0] = e * rho[2, 0]
    out[2, 1] = np.sqrt(2) * (e1h - e3h) * rho[1, 0] + e1h * rho[2, 1]
    out[2, 2] = (e2 - 2 * e + 1) * rho[0, 0] + (1 - e) * rho[1, 1] + rho[2, 2]
    return out


def tsr(asm, settings, solver=DEFAULT_SOLVER, solver_opts=None):
    """min sum_xi tr(sigma_xi) - 1  s.t.  sum_xi delta(a, xi_x) sigma_xi >= sigma_{a|x},  sigma_xi >= 0.
    asm[x][a]: 3x3 unnormalized conditional states; settings: only its shape (settings, outcomes) is used."""
    solver_opts = solver_opts or {}
    nx, na = len(settings), len(settings[0])
    xis = list(product(range(na), repeat=nx))
    sig = [cp.Variable((3, 3), hermitian=True) for _ in xis]
    cons = [s >> 0 for s in sig]
    for x in range(nx):
        for a in range(na):
            S = sum(sig[i] for i, xi in enumerate(xis) if xi[x] == a)
            cons.append(S - asm[x][a] >> 0)
    prob = cp.Problem(cp.Minimize(cp.real(cp.trace(sum(sig))) - 1), cons)
    prob.solve(solver=solver, **solver_opts)
    return float(prob.value) if prob.value is not None else np.nan


def tnr(P, solver=DEFAULT_SOLVER, solver_opts=None):
    """min sum r - 1 (normalized)  s.t.  sum_{mu,nu} r_{mu nu} D(a|x,mu) D(b|y,nu) >= P(a,b|x,y),  r >= 0.
    P has shape (settings of Alice, settings of Bob, outcomes of Alice, outcomes of Bob)."""
    solver_opts = solver_opts or {}
    nx, ny, na, nb = P.shape
    mus = list(product(range(na), repeat=nx))
    nus = list(product(range(nb), repeat=ny))
    r = cp.Variable((len(mus), len(nus)), nonneg=True)
    Dmu = np.zeros((nx, na, len(mus)))
    for mi, mu in enumerate(mus):
        for x in range(nx):
            Dmu[x, mu[x], mi] = 1.0
    Dnu = np.zeros((ny, nb, len(nus)))
    for ni, nu in enumerate(nus):
        for y in range(ny):
            Dnu[y, nu[y], ni] = 1.0
    cons = []
    for x in range(nx):
        for y in range(ny):
            for a in range(na):
                for b in range(nb):
                    cons.append(cp.sum(cp.multiply(np.outer(Dmu[x, a, :], Dnu[y, b, :]), r)) >= P[x, y, a, b])
    prob = cp.Problem(cp.Minimize(cp.sum(r) * nx * ny / float(P.sum()) - 1), cons)
    prob.solve(solver=solver, **solver_opts)
    return float(prob.value) if prob.value is not None else np.nan
