"""Core solvers for MBCM-EcoSolver.

Model (Lotka-Volterra with rat control):
    x' =  a x - b x y - E x      (x = rats, prey)
    y' = -c y + d x y            (y = barn owls, predator)

BCM (Banach Contraction Method): write X = X0 + N(X), N(X)(t) = int_0^t F(X) ds.
    u0 = X0, u1 = N(u0), un = N(u0+...+u_{n-1}) - N(u0+...+u_{n-2})
The partial sums are polynomials in t.

MBCM (Multistage BCM): split [0, T] into stages of length h, build the BCM
series on each stage in local time tau = t - t_k, and start the next stage
from the series value at tau = h.

References:
    Daftardar-Gejji, V., & Bhalekar, S. (2009). Solving nonlinear functional
        equations using Banach contraction principle. Far East Journal of
        Applied Mathematics, 34(3), 303-314.  (BCM)
    Selamat, M. S., Sharil, R., Mohamed, R., & Tokachil, M. N. (2024). A multistage
        Banach contraction method for approximate solution of Riccati equation.
        AIP Conference Proceedings, 3150, 030006. https://doi.org/10.1063/5.0228281  (MBCM)

Implementation note: partial sums use the telescoped form S_n = X0 + N(S_{n-1}),
truncated to degree n in t after each iteration.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.polynomial import polynomial as P


@dataclass
class Params:
    a: float = 1.0      # rat growth rate
    b: float = 0.1      # predation rate
    c: float = 1.5      # owl death rate
    d: float = 0.075    # owl gain from eating rats
    E: float = 0.0      # extra rat control effort
    x0: float = 40.0    # starting rats
    y0: float = 9.0     # owls released
    T: float = 50.0     # forecast horizon
    h: float = 0.1      # stage length
    n: int = 8          # BCM terms per stage


def _rhs_poly(xs, ys, p: Params):
    xy = P.polymul(xs, ys)
    fx = P.polysub((p.a - p.E) * np.asarray(xs), p.b * xy)
    fy = P.polyadd(-p.c * np.asarray(ys), p.d * xy)
    return fx, fy


def bcm_series(x0: float, y0: float, p: Params):
    """Coefficients (lowest order first) of the n-term BCM sum for x and y."""
    deg = p.n
    xs, ys = np.array([x0]), np.array([y0])
    for _ in range(p.n):
        fx, fy = _rhs_poly(xs, ys, p)
        xs = P.polyadd([x0], P.polyint(fx))[: deg + 1]
        ys = P.polyadd([y0], P.polyint(fy))[: deg + 1]
    return xs, ys


def mbcm_solve(p: Params, samples_per_stage: int = 4):
    """Multistage BCM. Returns t, x, y and the first-stage series."""
    n_stages = int(round(p.T / p.h))
    t, x, y = [0.0], [p.x0], [p.y0]
    xk, yk = p.x0, p.y0
    first = None
    taus = p.h * np.arange(1, samples_per_stage + 1) / samples_per_stage
    for k in range(n_stages):
        xs, ys = bcm_series(xk, yk, p)
        if first is None:
            first = (xs, ys)
        t.extend(k * p.h + taus)
        x.extend(P.polyval(taus, xs))
        y.extend(P.polyval(taus, ys))
        xk, yk = P.polyval(p.h, xs), P.polyval(p.h, ys)
    return np.array(t), np.array(x), np.array(y), first


def bcm_single(t: np.ndarray, p: Params):
    """Standard single-stage BCM over the whole interval."""
    xs, ys = bcm_series(p.x0, p.y0, p)
    return P.polyval(t, xs), P.polyval(t, ys)


def rk4_solve(p: Params, h: float, t_eval: np.ndarray):
    """Classical RK4 with step h, sampled at t_eval (reference solution)."""
    def f(X):
        return np.array([(p.a - p.E) * X[0] - p.b * X[0] * X[1],
                         -p.c * X[1] + p.d * X[0] * X[1]])
    n = int(round(p.T / h))
    X = np.array([p.x0, p.y0], dtype=float)
    ts, Xs = [0.0], [X.copy()]
    for s in range(n):
        k1 = f(X); k2 = f(X + h / 2 * k1); k3 = f(X + h / 2 * k2); k4 = f(X + h * k3)
        X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ts.append((s + 1) * h); Xs.append(X.copy())
    Xs = np.array(Xs)
    return np.interp(t_eval, ts, Xs[:, 0]), np.interp(t_eval, ts, Xs[:, 1])


def conserved_H(x, y, p: Params):
    """First integral of the model (exact when E = 0; with E, a becomes a - E)."""
    return p.d * x - p.c * np.log(x) + p.b * y - (p.a - p.E) * np.log(y)


def series_to_text(coeffs, var: str = "t", terms: int = 6) -> str:
    parts = []
    for i, c in enumerate(coeffs[:terms]):
        mag = f"{abs(c):.4g}"
        power = "" if i == 0 else (f" {var}" if i == 1 else f" {var}^{i}")
        sign = ("-" if c < 0 else "") if i == 0 else (" - " if c < 0 else " + ")
        parts.append(f"{sign}{mag}{power}")
    return "".join(parts) + " + ..."
