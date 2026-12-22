"""
Order-N neutral double-coated inclusions (L = 2) around a fixed core of general shape.

Unknowns  x = (gamma_1, log sigma_1, log sigma_2, c_{1,1..N}, c_{2,1..N}),
interfaces Psi_j(gamma_j e^{it}) = gamma_j (e^{it} + sum_k c_{j,k} e^{-ikt}),  gamma_0 = 1, gamma_2 fixed.
Equations  F^(1)_{1n} = F^(2)_{1n} = 0, n = 1..N, written as the scaled residual
           r_n^(i) = F^(i)_{1n} / (4 pi n gamma_2^n)      (2N real equations, cores symmetric in the real axis).
FPTs are computed by the periodic Nystrom BIE and Faber polynomials of the core (fpt_tools.fpt_row1_bie).

Usage
  python design_double.py --optimize --core ellipse            # continuation, writes designs/designs_ellipse_N8.json
  python design_double.py --core ellipse --N 8 --raise-to 16  # order continuation, writes designs/designs_ellipse_N16.json
"""
import argparse, json, time
import numpy as np
import fpt_tools as T

CORES = {   # core coefficients c_{0,k} (gamma_0 = 1), core conductivity, initial sigma_1, core-homotopy steps
    "ellipse": dict(c0=[0.25], sigma0=5.0, sigma1_init=0.20, n_shape=5),
    "kite":    dict(c0=[0.1, 0.25, -0.05, 0.05, -0.04, 0.02], sigma0=100.0, sigma1_init=0.08, n_shape=12),
}
GAMMA2_REPORT = (2.00, 1.80, 1.65)


# ---------------------------------------------------------------------------
def unpack(x, c0, sigma0, gamma2, N):
    curves = [(1.0, list(c0)), (float(x[0]), x[3:3 + N]), (gamma2, x[3 + N:3 + 2 * N])]
    return curves, [sigma0, float(np.exp(x[1])), float(np.exp(x[2])), 1.0]


def fpts(x, c0, sigma0, gamma2, N, nmax, n_pts):
    curves, sig = unpack(x, c0, sigma0, gamma2, N)
    sol = T.solve_bie(curves, sig, n_pts)
    F1, F2 = T.fpt_row1_bie(sol, T.laurent(1.0, c0), nmax)
    return F1, F2, sol


def scaled(F, gamma2):
    n = np.arange(1, len(F) + 1)
    return F / (4 * np.pi * n * gamma2 ** n)


def residual(x, c0, sigma0, gamma2, N, n_pts):
    F1, F2, _ = fpts(x, c0, sigma0, gamma2, N, N, n_pts)
    return np.r_[scaled(F1, gamma2).real, scaled(F2, gamma2).real]


def feasible(x, c0, sigma0, gamma2, N, min_clear):
    if not np.all(np.isfinite(x)) or abs(x[1]) > 12 or abs(x[2]) > 12:
        return False
    curves, sig = unpack(x, c0, sigma0, gamma2, N)
    if any(abs(sig[j] - sig[j + 1]) < 1e-6 for j in range(3)):
        return False
    if not (1.0 < curves[1][0] < gamma2):
        return False
    return T.check_geometry(curves, n_check=384, min_clear=min_clear)[0]


def solve(x, c0, sigma0, gamma2, N, n_pts=256, max_iter=60, tol=1e-13, s=1.0, min_clear=0.03):
    """Sobolev-damped Levenberg-Marquardt, then minimum-norm Gauss-Newton polishing."""
    k = np.arange(1, N + 1)
    W = np.r_[1.0, 1.0, 1.0, (1 + k ** 2) ** s, (1 + k ** 2) ** s]
    f = residual(x, c0, sigma0, gamma2, N, n_pts)
    mu = 1e-4
    for it in range(max_iter):
        nf = np.linalg.norm(f)
        if nf < tol:
            break
        J = np.empty((f.size, x.size))
        for i in range(x.size):
            xp = x.copy(); step = 1e-7 * max(1.0, abs(x[i])); xp[i] += step
            J[:, i] = (residual(xp, c0, sigma0, gamma2, N, n_pts) - f) / step
        accepted = False
        for _ in range(14):
            for dx in (-np.linalg.solve(J.T @ J + mu * np.diag(W), J.T @ f),
                       -np.linalg.lstsq(J, f, rcond=1e-12)[0] if mu < 1e-6 else None):
                if dx is None:
                    continue
                xc = x + dx
                if feasible(xc, c0, sigma0, gamma2, N, min_clear):
                    fc = residual(xc, c0, sigma0, gamma2, N, n_pts)
                    if np.all(np.isfinite(fc)) and np.linalg.norm(fc) < nf:
                        x, f, accepted = xc, fc, True
                        break
            if accepted:
                mu = max(mu * 0.3, 1e-14)
                break
            mu *= 5.0
        if not accepted:
            break
    return x, np.linalg.norm(f)


def concentric_start(sigma0, gamma1, gamma2, sigma1, N):
    r1 = (1.0 / gamma1) ** 2
    s1 = sigma1 * ((sigma0 + sigma1) + r1 * (sigma0 - sigma1)) / ((sigma0 + sigma1) - r1 * (sigma0 - sigma1))
    r2 = (gamma1 / gamma2) ** 2
    a, b, c = 1 - r2, (s1 - 1) * (1 + r2), -s1 * (1 - r2)
    sigma2 = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    return np.r_[gamma1, np.log(sigma1), np.log(sigma2), np.zeros(2 * N)]


def evaluate(x, c0, sigma0, gamma2, N, n_pts=512, nmax=40):
    """Full report of one design: scaled FPT rows (n <= nmax), exterior error on 1.06*Gamma_2, clearance."""
    F1, F2, sol = fpts(x, c0, sigma0, gamma2, N, nmax, n_pts)
    curves, sig = unpack(x, c0, sigma0, gamma2, N)
    th = 2 * np.pi * np.arange(720) / 720
    z2 = T.eval_curve(gamma2, curves[2][1], th)[0]
    p1, p2 = T.exterior_perturbation(1.06 * z2, sol)
    ok, dmin = T.check_geometry(curves, n_check=1024, min_clear=0.0)
    r1, r2 = scaled(F1, gamma2), scaled(F2, gamma2)
    return dict(gamma1=float(x[0]), sigma1=sig[1], sigma2=sig[2], c1=list(map(float, x[3:3 + N])),
                c2=list(map(float, x[3 + N:])), eps_N=float(max(np.abs(r1[:N]).max(), np.abs(r2[:N]).max())),
                eps_next=float(max(np.abs(r1[N:N + 4]).max(), np.abs(r2[N:N + 4]).max())),
                eps_ext=float(max(np.abs(p1).max(), np.abs(p2).max())), d_min=float(dmin), geometry_ok=bool(ok),
                imag_max=float(max(np.abs(F1.imag).max(), np.abs(F2.imag).max())),
                r1=[float(v) for v in np.abs(r1)], r2=[float(v) for v in np.abs(r2)])


def run_core(name, N=8, gamma2_start=2.4, dg=0.05, log=print):
    p = CORES[name]; c0, sigma0 = p["c0"], p["sigma0"]
    x = concentric_start(sigma0, 0.5 * (1 + gamma2_start), gamma2_start, p["sigma1_init"], N)
    for t in np.linspace(1.0 / p["n_shape"], 1.0, p["n_shape"]):          # core homotopy: disk -> core
        x, res = solve(x, [t * c for c in c0], sigma0, gamma2_start, N)
        log(f"[{name}] core homotopy t={t:.3f}, gamma2={gamma2_start:.2f}: |r| = {res:.2e}")
    out = {}
    g2 = gamma2_start
    targets = sorted(GAMMA2_REPORT, reverse=True)
    while g2 > min(targets) + 1e-9:                                         # gamma2 continuation
        g2n = max(round(g2 - dg, 10), min(targets))
        for tg in targets:
            if g2 - 1e-9 > tg > g2n + 1e-9:
                g2n = tg
        x[0] = min(x[0], g2n - 0.05)
        x, res = solve(x, c0, sigma0, g2n, N)
        g2 = g2n
        log(f"[{name}] gamma2={g2:.3f}: |r| = {res:.2e}, gamma1={x[0]:.4f}")
        if any(abs(g2 - tg) < 1e-9 for tg in targets):
            x, res = solve(x, c0, sigma0, g2, N, n_pts=512, max_iter=12)     # polish on the fine grid
            rep = evaluate(x, c0, sigma0, g2, N)
            rep["x"] = list(map(float, x))
            out[f"{g2:.2f}"] = rep
            log(f"[{name}] REPORT gamma2={g2:.2f}: eps_N={rep['eps_N']:.2e} eps_next={rep['eps_next']:.2e} "
                f"eps_ext={rep['eps_ext']:.2e} d_min={rep['d_min']:.4f} sigma=({rep['sigma1']:.4f},{rep['sigma2']:.4f})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--core", choices=list(CORES), default="ellipse")
    ap.add_argument("--N", type=int, default=8)
    ap.add_argument("--raise-to", type=int, default=0)
    a = ap.parse_args()
    if a.raise_to:
        raise_order(a.core, a.N, a.raise_to)
    elif a.optimize:
        t = time.time()
        out = run_core(a.core, N=a.N)
        json.dump(dict(core=a.core, N=a.N, **CORES[a.core], designs=out), open(f"designs/designs_{a.core}_N{a.N}.json", "w"), indent=1)
        print("done", a.core, f"{time.time() - t:.0f}s")


def raise_order(name, N_from=8, N_to=16, step=4, log=print):
    """Continuation in the order N: pad the coefficient vectors with zeros and re-solve at each reported gamma_2."""
    D = json.load(open(f"designs/designs_{name}_N{N_from}.json"))
    c0, sigma0 = D["c0"], D["sigma0"]
    out = {}
    for key, d in D["designs"].items():
        g2 = float(key); x = np.array(d["x"]); N = N_from
        while N < N_to:
            Nn = min(N + step, N_to)
            xn = np.r_[x[:3], x[3:3 + N], np.zeros(Nn - N), x[3 + N:3 + 2 * N], np.zeros(Nn - N)]
            xn, res = solve(xn, c0, sigma0, g2, Nn, n_pts=384, max_iter=80)
            log(f"[{name}] gamma2={g2:.2f} N={Nn}: |r| = {res:.2e}")
            x, N = xn, Nn
        x, res = solve(x, c0, sigma0, g2, N, n_pts=512, max_iter=15)
        rep = evaluate(x, c0, sigma0, g2, N)
        rep["x"] = list(map(float, x))
        out[key] = rep
        log(f"[{name}] REPORT gamma2={g2:.2f} N={N}: eps_N={rep['eps_N']:.2e} eps_next={rep['eps_next']:.2e} "
            f"eps_ext={rep['eps_ext']:.2e} d_min={rep['d_min']:.4f} sigma=({rep['sigma1']:.4f},{rep['sigma2']:.4f})")
    json.dump(dict(core=name, N=N_to, c0=c0, sigma0=sigma0, designs=out), open(f"designs/designs_{name}_N{N_to}.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    main()
