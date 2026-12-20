"""MBCM vs BCM vs RK4 on the Lotka-Volterra predator-prey model.

Prey x  = rats, predator y = barn owls (illustrative, scaled parameters).
  x' =  a x - b x y
  y' = -c y + d x y

BCM (Banach contraction method, Daftardar-Gejji & Bhalekar) for X = X0 + N(X),
N(X) = int_0^t F(X) ds, builds the series u0 = X0, u_n = N(S_{n-1}) - N(S_{n-2}),
whose partial sums S_n = X0 + N(S_{n-1}) are polynomials in t.
MBCM applies the same n-term BCM on successive subintervals of length h,
restarting from the value at the end of each subinterval.
"""
import json, time
import numpy as np
from numpy.polynomial import polynomial as P
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

a, b, c, d = 1.0, 0.1, 1.5, 0.075
X0 = np.array([40.0, 9.0])
T = 50.0
NTERMS = 8          # BCM iterations per stage
DEG = NTERMS        # truncation degree of the series


def F_poly(xp, yp):
    xy = P.polymul(xp, yp)
    fx = P.polysub(a * xp, b * xy)
    fy = P.polysub(-c * yp, -d * xy) if False else P.polyadd(-c * yp, d * xy)
    return fx, fy


def integ(p):
    return P.polyint(p)  # integral from 0


def trunc(p, deg):
    p = np.atleast_1d(p)
    return p[: deg + 1]


def bcm_series(x0, y0, n=NTERMS, deg=DEG):
    """Return polynomial coefficients (in local time) of the n-term BCM sum."""
    xs, ys = np.array([x0]), np.array([y0])
    for _ in range(n):
        fx, fy = F_poly(xs, ys)
        xs = trunc(P.polyadd([x0], integ(fx)), deg)
        ys = trunc(P.polyadd([y0], integ(fy)), deg)
    return xs, ys


def bcm_single(t):
    xs, ys = bcm_series(*X0)
    return P.polyval(t, xs), P.polyval(t, ys)


def mbcm(t_eval, h):
    nst = int(round(T / h))
    xv = np.empty_like(t_eval); yv = np.empty_like(t_eval)
    x0, y0 = X0
    k = 0
    for s in range(nst):
        t0 = s * h
        xs, ys = bcm_series(x0, y0)
        while k < len(t_eval) and t_eval[k] <= t0 + h + 1e-12:
            tau = t_eval[k] - t0
            xv[k] = P.polyval(tau, xs); yv[k] = P.polyval(tau, ys)
            k += 1
        x0, y0 = P.polyval(h, xs), P.polyval(h, ys)
    return xv, yv


def rk4(t_eval, h):
    f = lambda X: np.array([a*X[0]-b*X[0]*X[1], -c*X[1]+d*X[0]*X[1]])
    nst = int(round(T / h)); X = X0.copy(); out = {0.0: X.copy()}
    ts = [0.0]; Xs = [X.copy()]
    for s in range(nst):
        k1 = f(X); k2 = f(X+h/2*k1); k3 = f(X+h/2*k2); k4 = f(X+h*k3)
        X = X + h/6*(k1+2*k2+2*k3+k4); ts.append((s+1)*h); Xs.append(X.copy())
    Xs = np.array(Xs)
    return np.interp(t_eval, ts, Xs[:, 0]), np.interp(t_eval, ts, Xs[:, 1])


def H(x, y):  # first integral (conserved quantity)
    return d*x - c*np.log(x) + b*y - a*np.log(y)


t = np.round(np.arange(0, T + 1e-9, 0.1), 10)
ref = solve_ivp(lambda s, X: [a*X[0]-b*X[0]*X[1], -c*X[1]+d*X[0]*X[1]],
                (0, T), X0, t_eval=t, rtol=1e-13, atol=1e-13, method="DOP853")
xr, yr = ref.y

xb, yb = bcm_single(t)
h = 0.1
t0 = time.perf_counter()
for _ in range(5): xm, ym = mbcm(t, h)
tm = (time.perf_counter() - t0) / 5
t0 = time.perf_counter()
for _ in range(5): xk, yk = rk4(t, h)
tk = (time.perf_counter() - t0) / 5

err = lambda u, v: np.abs(u - v)
rows = []
for tt in [1, 5, 10, 20, 30, 40, 50]:
    i = int(round(tt / 0.1))
    rows.append(dict(t=tt, x_ref=xr[i], y_ref=yr[i],
                     bcm_x=float(err(xb[i], xr[i])), mbcm_x=float(err(xm[i], xr[i])),
                     rk4_x=float(err(xk[i], xr[i])), mbcm_y=float(err(ym[i], yr[i])),
                     rk4_y=float(err(yk[i], yr[i]))))
H0 = H(*X0)
res = dict(params=dict(a=a, b=b, c=c, d=d, x0=X0[0], y0=X0[1], T=T, h=h, nterms=NTERMS),
           rows=rows,
           max_err_mbcm=float(max(err(xm, xr).max(), err(ym, yr).max())),
           max_err_rk4=float(max(err(xk, xr).max(), err(yk, yr).max())),
           H_drift_mbcm=float(np.abs(H(xm, ym) - H0).max()),
           H_drift_rk4=float(np.abs(H(xk, yk) - H0).max()),
           bcm_valid_until=float(t[np.argmax(err(xb, xr) > 1.0)]),
           cpu_mbcm_s=tm, cpu_rk4_s=tk)
json.dump(res, open("results.json", "w"), indent=1)
print(json.dumps(res, indent=1))

# ---- figures ----
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#1f6f50", "#c0392b", "#555555"

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(t, xr, color=C3, lw=4, alpha=.35, label="Reference (high-precision)")
ax.plot(t, xm, color=C1, lw=1.8, label="MBCM (h = 0.1)")
mask = np.abs(xb) < 200
ax.plot(t[mask], xb[mask], color=C2, lw=1.8, ls="--", label="Standard BCM")
ax.set_ylim(-20, 160); ax.set_xlabel("Time"); ax.set_ylabel("Rat population (prey)")
ax.set_title("Standard BCM fails after a short time; MBCM stays accurate")
ax.legend(frameon=False, loc="upper right"); fig.tight_layout()
fig.savefig("fig1_bcm_vs_mbcm.png", dpi=180)

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(t, xm, color=C1, lw=2, label="Rats (prey)")
ax.plot(t, ym, color="#8e5a1e", lw=2, label="Barn owls (predator)")
ax.set_xlabel("Time"); ax.set_ylabel("Population")
ax.set_title("MBCM solution: long-term predator–prey cycles")
ax.legend(frameon=False); fig.tight_layout()
fig.savefig("fig2_populations.png", dpi=180)

fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot(xm, ym, color=C1, lw=1.5)
ax.plot(*X0, "o", color=C2)
ax.set_xlabel("Rats (prey)"); ax.set_ylabel("Barn owls (predator)")
ax.set_title("Phase portrait (MBCM)"); fig.tight_layout()
fig.savefig("fig3_phase.png", dpi=180)

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.semilogy(t[1:], err(xm, xr)[1:] + 1e-16, color=C1, lw=1.8, label="MBCM")
ax.semilogy(t[1:], err(xk, xr)[1:] + 1e-16, color=C3, lw=1.8, label="RK4 (same step h = 0.1)")
ax.set_xlabel("Time"); ax.set_ylabel("Absolute error (prey)")
ax.set_title("Error over long time: MBCM vs RK4"); ax.legend(frameon=False, loc="center right")
fig.tight_layout(); fig.savefig("fig4_error.png", dpi=180)
