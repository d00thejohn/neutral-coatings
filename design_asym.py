"""Order-N neutral double-coated inclusion (L = 2) around a core without symmetry (car-shaped core of Example 4.7).

Unknowns  x = (gamma_1, log sigma_1, log sigma_2, Re c_{1,1..N}, Im c_{1,1..N}, Re c_{2,1..N}, Im c_{2,1..N})  (4N+3 reals),
equations Re/Im of F^(1)_{1n}, F^(2)_{1n}, n = 1..N, in the scaled form F/(4 pi n gamma_2^n)  (4N reals, one of
which, Im F^(2)_{11}, vanishes identically).
Same solver, admissibility and continuation as design_double.py.
"""
import json, sys, time
import numpy as np
import fpt_tools as T
from design_double import concentric_start, scaled

import os
C0 = [complex(v) for v in os.environ.get("ASYM_C0", "0.41-0.08j,0.05-0.1j,0.01j,-0.01+0.07j,-0.02,-0.02j,-0.01j,0.01").split(",")]
S0 = 3.0


def unpack(x, c0, gamma2, N):
    c1 = x[3:3 + N] + 1j * x[3 + N:3 + 2 * N]
    c2 = x[3 + 2 * N:3 + 3 * N] + 1j * x[3 + 3 * N:3 + 4 * N]
    return [(1.0, list(c0)), (float(x[0]), c1), (gamma2, c2)], [S0, float(np.exp(x[1])), float(np.exp(x[2])), 1.0]


def fpts(x, c0, gamma2, N, nmax, n_pts):
    cv, sig = unpack(x, c0, gamma2, N)
    sol = T.solve_bie(cv, sig, n_pts)
    F1, F2 = T.fpt_row1_bie(sol, T.laurent(1.0, c0), nmax)
    return F1, F2, sol


def residual(x, c0, gamma2, N, n_pts):
    F1, F2, _ = fpts(x, c0, gamma2, N, N, n_pts)
    r1, r2 = scaled(F1, gamma2), scaled(F2, gamma2)
    return np.r_[r1.real, r1.imag, r2.real, r2.imag]


def feasible(x, c0, gamma2, N, min_clear=0.03):
    if not np.all(np.isfinite(x)) or abs(x[1]) > 12 or abs(x[2]) > 12:
        return False
    cv, sig = unpack(x, c0, gamma2, N)
    if any(abs(sig[j] - sig[j + 1]) < 1e-6 for j in range(3)) or not (1.0 < cv[1][0] < gamma2):
        return False
    return T.check_geometry(cv, n_check=384, min_clear=min_clear)[0]


def solve(x, c0, gamma2, N, n_pts=256, max_iter=60, tol=1e-13):
    k = np.arange(1, N + 1)
    W = np.r_[1.0, 1.0, 1.0, np.tile(1.0 + k ** 2, 4)]
    f = residual(x, c0, gamma2, N, n_pts); mu = 1e-4
    for _ in range(max_iter):
        nf = np.linalg.norm(f)
        if nf < tol:
            break
        J = np.empty((f.size, x.size))
        for i in range(x.size):
            xp = x.copy(); h = 1e-7 * max(1.0, abs(x[i])); xp[i] += h
            J[:, i] = (residual(xp, c0, gamma2, N, n_pts) - f) / h
        ok = False
        for _ in range(14):
            cands = [-np.linalg.solve(J.T @ J + mu * np.diag(W), J.T @ f)]
            if mu < 1e-6:
                cands.append(-np.linalg.lstsq(J, f, rcond=1e-12)[0])
            for dx in cands:
                xc = x + dx
                if feasible(xc, c0, gamma2, N):
                    fc = residual(xc, c0, gamma2, N, n_pts)
                    if np.all(np.isfinite(fc)) and np.linalg.norm(fc) < nf:
                        x, f, ok = xc, fc, True
                        break
            if ok:
                mu = max(mu * 0.3, 1e-14); break
            mu *= 5.0
        if not ok:
            break
    return x, np.linalg.norm(f)


def pad(x, N, Nn):
    parts = [x[3 + i * N:3 + (i + 1) * N] for i in range(4)]
    return np.r_[x[:3], np.concatenate([np.r_[p, np.zeros(Nn - N)] for p in parts])]


def main():
    N, g = 8, 2.4; n_shape = 8
    x0 = concentric_start(S0, 1.7, g, 0.2, N)
    x = np.r_[x0[:3], np.zeros(4 * N)]
    t0 = time.time()
    for t in np.linspace(1 / n_shape, 1, n_shape):
        x, res = solve(x, [t * c for c in C0], g, N)
        print(f"t={t:.3f} |r|={res:.1e} ({time.time()-t0:.0f}s)", flush=True)
    g_end = float(os.environ.get("ASYM_GL", 1.8))
    while g > g_end + 1e-9:
        gn = max(round(g - 0.05, 10), g_end)
        x[0] = min(x[0], gn - 0.05)
        x, res = solve(x, C0, gn, N); g = gn
        print(f"g2={g:.2f} |r|={res:.1e} gamma1={x[0]:.4f} sig={np.exp(x[1:3])} ({time.time()-t0:.0f}s)", flush=True)
    for Nn in (12, 16):
        x = pad(x, N, Nn); N = Nn
        x, res = solve(x, C0, g, N, n_pts=384, max_iter=80)
        print(f"N={N} |r|={res:.1e} ({time.time()-t0:.0f}s)", flush=True)
    x, res = solve(x, C0, g, N, n_pts=512, max_iter=15)
    print(f"final |r|={res:.1e}", flush=True)
    json.dump(dict(core="asym", L=2, N=N, gammaL=g, c0=[[c.real, c.imag] for c in C0], sigma0=S0, x=list(map(float, x))),
              open(os.environ.get("ASYM_OUT", "designs/design_car_N16_g180.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
