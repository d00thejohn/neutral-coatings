"""
Order-N neutral multi-coated inclusion with L coatings around a fixed core (L = 3, kite-shaped core of Example 4.6).

Unknowns  x = (gamma_1, ..., gamma_{L-1}, log sigma_1, ..., log sigma_L, c_{1,1..N}, ..., c_{L,1..N}),
gamma_0 = 1 and gamma_L fixed.  Equations F^(i)_{1n} = 0 (n <= N) in the scaled form of design_double.
Start: concentric neutral coated disk (Hashin), core homotopy disk -> core, then gamma_L continuation, then order raising.
"""
import json, sys
import numpy as np
import fpt_tools as T
from design_double import CORES, scaled

L = 3


def unpack(x, c0, s0, gL, N):
    g = [1.0] + list(x[:L - 1]) + [gL]
    sig = [s0] + list(np.exp(x[L - 1:2 * L - 1])) + [1.0]
    cs = [list(c0)] + [x[2 * L - 1 + i * N: 2 * L - 1 + (i + 1) * N] for i in range(L)]
    return [(float(g[j]), cs[j]) for j in range(L + 1)], [float(v) for v in sig]


def residual(x, c0, s0, gL, N, n_pts):
    curves, sig = unpack(x, c0, s0, gL, N)
    sol = T.solve_bie(curves, sig, n_pts)
    F1, F2 = T.fpt_row1_bie(sol, T.laurent(1.0, c0), N)
    return np.r_[scaled(F1, gL).real, scaled(F2, gL).real]


def feasible(x, c0, s0, gL, N, min_clear=0.03):
    if not np.all(np.isfinite(x)) or np.any(np.abs(x[L - 1:2 * L - 1]) > 12):
        return False
    curves, sig = unpack(x, c0, s0, gL, N)
    if any(abs(sig[j] - sig[j + 1]) < 1e-6 for j in range(L + 1)):
        return False
    g = [c[0] for c in curves]
    if not all(g[j] < g[j + 1] for j in range(L)):
        return False
    return T.check_geometry(curves, n_check=384, min_clear=min_clear)[0]


def solve(x, c0, s0, gL, N, n_pts=256, max_iter=60, tol=1e-13):
    k = np.arange(1, N + 1)
    W = np.r_[np.ones(2 * L - 1), np.tile((1 + k ** 2).astype(float), L)]
    f = residual(x, c0, s0, gL, N, n_pts); mu = 1e-4
    for _ in range(max_iter):
        nf = np.linalg.norm(f)
        if nf < tol:
            break
        J = np.empty((f.size, x.size))
        for i in range(x.size):
            xp = x.copy(); h = 1e-7 * max(1.0, abs(x[i])); xp[i] += h
            J[:, i] = (residual(xp, c0, s0, gL, N, n_pts) - f) / h
        ok = False
        for _ in range(14):
            cands = [-np.linalg.solve(J.T @ J + mu * np.diag(W), J.T @ f)]
            if mu < 1e-6:
                cands.append(-np.linalg.lstsq(J, f, rcond=1e-12)[0])
            for dx in cands:
                xc = x + dx
                if feasible(xc, c0, s0, gL, N):
                    fc = residual(xc, c0, s0, gL, N, n_pts)
                    if np.all(np.isfinite(fc)) and np.linalg.norm(fc) < nf:
                        x, f, ok = xc, fc, True
                        break
            if ok:
                mu = max(mu * 0.3, 1e-14)
                break
            mu *= 5.0
        if not ok:
            break
    return x, np.linalg.norm(f)


def disk_start(s0, gammas, sig_inner, N):
    """Concentric disks: choose sigma_1..sigma_{L-1}, solve sigma_L so that the coated disk is neutral."""
    def eff(s_in, s_c, r):            # effective conductivity of a disk s_in coated by s_c, radius ratio^2 = r
        return s_c * ((s_in + s_c) + r * (s_in - s_c)) / ((s_in + s_c) - r * (s_in - s_c))
    s = s0
    for j, sj in enumerate(sig_inner):
        s = eff(s, sj, (gammas[j] / gammas[j + 1]) ** 2)
    r = (gammas[L - 1] / gammas[L]) ** 2
    a, b, c = 1 - r, (s - 1) * (1 + r), -s * (1 - r)
    sL = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    return np.r_[gammas[1:L], np.log(sig_inner), np.log(sL), np.zeros(L * N)]


def main():
    p = CORES["kite"]; c0, s0 = p["c0"], p["sigma0"]
    N = 8; g_start = 2.4; g_target = float(sys.argv[1]) if len(sys.argv) > 1 else 1.65
    gam = [1.0, 1.6, 2.0, g_start]
    x = disk_start(s0, gam, [0.08, 10.0], N)
    print("start sigma", np.exp(x[L - 1:2 * L - 1]), flush=True)
    for t in np.linspace(1 / p["n_shape"], 1, p["n_shape"]):
        x, res = solve(x, [t * c for c in c0], s0, g_start, N)
        print(f"t={t:.3f} |r|={res:.1e}", flush=True)
    g, step = g_start, 0.05
    while g > g_target + 1e-9 and step > 0.004:
        gn = max(round(g - step, 10), g_target)
        best = None
        for shrink in (True, False):
            xt = x.copy()
            if shrink:
                xt[:L - 1] = 1 + (xt[:L - 1] - 1) * (gn - 1) / (g - 1)    # shrink the inner radii proportionally
            if not feasible(xt, c0, s0, gn, N):
                continue
            xt, res = solve(xt, c0, s0, gn, N)
            if res < 1e-11:
                best = (xt, res); break
        if best is None:
            step /= 2; print(f"step -> {step}", flush=True); continue
        x, res = best; g = gn
        print(f"gL={g:.4f} |r|={res:.1e} gammas={x[:L-1]} sigma={np.exp(x[L-1:2*L-1])}", flush=True)
    for Nn in (12, 16):
        xs = [x[:2 * L - 1]]
        for i in range(L):
            ci = x[2 * L - 1 + i * N: 2 * L - 1 + (i + 1) * N]
            xs.append(np.r_[ci, np.zeros(Nn - N)])
        x, N = np.concatenate(xs), Nn
        x, res = solve(x, c0, s0, g, N, n_pts=384, max_iter=80)
        print(f"N={N} |r|={res:.1e}", flush=True)
    x, res = solve(x, c0, s0, g, N, n_pts=512, max_iter=15)
    print(f"final |r|={res:.1e}", flush=True)
    json.dump(dict(core="kite", L=L, N=N, gammaL=g, c0=c0, sigma0=s0, x=list(map(float, x))),
              open(f"designs/design_kite_L3_N{N}_g{int(round(100 * g))}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
