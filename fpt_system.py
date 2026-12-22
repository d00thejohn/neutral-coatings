"""
Coupled interface system for the FPTs (Theorem 3.6), truncated as in Corollary 3.7.

For each interface Gamma_j (j = 0..L) the unknowns are the normalized coefficients
    mu_j, nu_j  (modes 0..K)  : interior parts  P_j^phi = sum_k mu_{j,k} F_k^j,  P_j^psi likewise,
    xi_j, eta_j (modes 1..K)  : exterior parts  E_{j+1}^phi = sum_k xi_{j,k} Phi_j^{-k}, E_{j+1}^psi likewise,
normalized by  mu~_{j,k} = mu_{j,k} gamma_j^k  and  xi~_{j,k} = xi_{j,k} gamma_j^{-k}.
The equations are the Fourier modes -K..K on |w| = gamma_j of
    phi_j - 2 lam_j phi_{j+1} - conj(psi_{j+1}) = 0,   psi_j - 2 lam_j psi_{j+1} - conj(phi_{j+1}) = 0,
with phi_j = P_j^phi + E_j^phi (E_0 = 0), phi_{L+1} = F_m + E_{L+1}^phi, psi_{L+1} = E_{L+1}^psi.
The system is real-linear (conjugation) and is solved in real form.
"""
import numpy as np
import fpt_tools as T


def _basis_on_circle(j, curves, bs, K, nth):
    """Values on w = gamma_j e^{it} of the normalized basis functions that live near Gamma_j."""
    g = curves[j][0]
    t = 2 * np.pi * np.arange(nth) / nth
    z = T.psi(bs[j], g * np.exp(1j * t))
    out = {"z": z, "t": t}
    # interior part of layer j (Faber polynomials of Gamma_j), normalized by gamma_j^k
    F = T.faber_vals(bs[j], z, K) / (g ** np.arange(1, K + 1))[:, None]
    out["Pj"] = np.vstack([np.ones(nth), F])
    # exterior part of layer j+1 (powers of Phi_j): exactly e^{-ikt}
    out["Ej1"] = np.exp(-1j * np.outer(np.arange(1, K + 1), t))
    # exterior part of layer j (powers of Phi_{j-1}), normalized by gamma_{j-1}^{-k}
    if j >= 1:
        gp = curves[j - 1][0]
        u = T.phi_inv(bs[j - 1], z, z) / gp
        out["Ej"] = np.array([u ** (-k) for k in range(1, K + 1)])
    # interior part of layer j+1 (Faber polynomials of Gamma_{j+1}), normalized by gamma_{j+1}^k
    if j + 1 < len(curves):
        gn = curves[j + 1][0]
        F = T.faber_vals(bs[j + 1], z, K) / (gn ** np.arange(1, K + 1))[:, None]
        out["Pj1"] = np.vstack([np.ones(nth), F])
    return out


def assemble(curves, sigmas, K, m=1, nth=None):
    L = len(curves) - 1
    nth = nth or max(1024, 8 * K)
    bs = [T.laurent(g, c) for g, c in curves]
    nb = 2 * K + 1                     # unknowns per function per interface: K+1 interior + K exterior
    nu = 2 * nb * (L + 1)              # phi- and psi-unknowns on every interface
    # unknown layout per interface j: [mu_j (K+1), xi_j (K), nu_j (K+1), eta_j (K)]
    def idx(j, part):
        base = j * 2 * nb
        return {"mu": slice(base, base + K + 1), "xi": slice(base + K + 1, base + nb),
                "nu": slice(base + nb, base + nb + K + 1), "eta": slice(base + nb + K + 1, base + 2 * nb)}[part]
    A1 = np.zeros((nu, nu), complex); A2 = np.zeros((nu, nu), complex); b = np.zeros(nu, complex)
    modes = np.r_[np.arange(0, K + 1), -np.arange(1, K + 1)]           # Fourier modes kept
    fft = lambda v: (np.fft.fft(v, axis=-1) / nth)[..., modes % nth]
    core_b = bs[0]
    for j in range(L + 1):
        lam = (sigmas[j] + sigmas[j + 1]) / (2 * (sigmas[j] - sigmas[j + 1]))
        B = _basis_on_circle(j, curves, bs, K, nth)
        rows = {"phi": slice(j * 2 * nb, j * 2 * nb + nb), "psi": slice(j * 2 * nb + nb, (j + 1) * 2 * nb)}
        for eq, (own_P, own_E, oth_P, oth_E) in {"phi": ("mu", "xi", "nu", "eta"),
                                                  "psi": ("nu", "eta", "mu", "xi")}.items():
            r = rows[eq]
            # + phi_j  (own function on layer j)
            A1[r, idx(j, own_P)] += fft(B["Pj"]).T
            if j >= 1:
                A1[r, idx(j - 1, own_E)] += fft(B["Ej"]).T
            # - 2 lam phi_{j+1}
            A1[r, idx(j, own_E)] += -2 * lam * fft(B["Ej1"]).T
            if j < L:
                A1[r, idx(j + 1, own_P)] += -2 * lam * fft(B["Pj1"]).T
            # - conj(psi_{j+1}):  coefficient multiplies conj(unknown)
            A2[r, idx(j, oth_E)] += -fft(np.conj(B["Ej1"])).T
            if j < L:
                A2[r, idx(j + 1, oth_P)] += -fft(np.conj(B["Pj1"])).T
            # data from F_m in phi_{L+1}
            if j == L:
                Fm = T.faber_vals(core_b, B["z"], m)[m - 1]
                if eq == "phi":
                    b[r] += 2 * lam * fft(Fm)
                else:
                    b[r] += fft(np.conj(Fm))
    return A1, A2, b, idx, bs


def solve_real(A1, A2, b):
    R = np.block([[A1.real + A2.real, -A1.imag + A2.imag], [A1.imag + A2.imag, A1.real - A2.real]])
    x = np.linalg.solve(R, np.r_[b.real, b.imag])
    n = len(b)
    return x[:n] + 1j * x[n:], np.linalg.cond(R)


def fpt_row_system(curves, sigmas, K=32, m=1, nmax=12, nth_out=2048):
    """Row m of F^(1), F^(2) (n = 1..nmax) from the coupled interface system truncated at K modes."""
    L = len(curves) - 1
    A1, A2, b, idx, bs = assemble(curves, sigmas, K, m)
    X, cond = solve_real(A1, A2, b)
    gL = curves[L][0]
    xi = X[idx(L, "xi")] * gL ** np.arange(1, K + 1)       # un-normalize
    eta = X[idx(L, "eta")] * gL ** np.arange(1, K + 1)
    # re-expand E = sum_k xi_k Phi_L^{-k} in powers of Phi on a large circle |w| = R
    zL = T.psi(bs[L], gL * np.exp(2j * np.pi * np.arange(512) / 512))
    R = 1.5 * np.abs(T.phi_inv(bs[0], zL, zL)).max()
    w = R * np.exp(2j * np.pi * np.arange(nth_out) / nth_out)
    z = T.psi(bs[0], w)
    uL = T.phi_inv(bs[L], z, z)
    P = np.array([uL ** (-k) for k in range(1, K + 1)])
    E1, E2 = xi @ P, eta @ P
    n = np.arange(1, nmax + 1)
    c1 = (np.fft.fft(E1) / nth_out)[-n] * R ** n
    c2 = (np.fft.fft(E2) / nth_out)[-n] * R ** n
    return -4 * np.pi * n * c1, -4 * np.pi * n * c2, cond
