"""
Core numerical tools for multi-coated inclusions with general analytic interfaces.

Interfaces (j = 0, ..., L) are given by truncated exterior conformal maps in normalized form
    Psi_j(gamma_j e^{it}) = gamma_j ( e^{it} + sum_{k>=1} c_{j,k} e^{-ikt} ),
i.e. Psi_j(w) = w + sum_k a_k^j w^{-k} with a_k^j = c_{j,k} gamma_j^{k+1}.

Two independent ways of computing the first rows F^(1)_{1n}, F^(2)_{1n} of the FPTs are provided:
  * fpt_row1_bie     : boundary integral equation (periodic Nystrom) + Faber moments,
  * fpt_row1_matrix  : the transfer-matrix formula of Theorem 3.4 (truncated).
"""
import numpy as np

# ---------------------------------------------------------------------------
# conformal maps, Faber polynomials, Grunsky coefficients
# ---------------------------------------------------------------------------

def laurent(gamma, c):
    """Laurent coefficients b = [a_0, a_1, ..., a_K] (a_0 = 0) of Psi(w) = w + sum a_k w^{-k}."""
    c = np.asarray(c, complex)
    k = np.arange(1, len(c) + 1)
    return np.r_[0.0, c * gamma ** (k + 1)]


def psi(b, w):
    out = w + b[0]
    for k in range(1, len(b)):
        if b[k] != 0.0:
            out = out + b[k] * w ** (-k)
    return out


def dpsi(b, w):
    out = np.ones_like(w)
    for k in range(1, len(b)):
        if b[k] != 0.0:
            out = out - k * b[k] * w ** (-k - 1)
    return out


def phi_inv(b, z, w0, it=60):
    """Newton iteration for Phi = Psi^{-1}, started from w0."""
    w = np.array(w0, dtype=complex)
    for _ in range(it):
        dw = (psi(b, w) - z) / dpsi(b, w)
        w = w - dw
        if np.max(np.abs(dw)) < 1e-15 * np.max(np.abs(w)):
            break
    return w


def faber_vals(b, z, N):
    """F_1, ..., F_N at points z for Psi(w) = w + b0 + sum_k b_k w^{-k}."""
    bb = np.r_[np.asarray(b, complex), np.zeros(N + 2)]
    F = [np.ones_like(z, dtype=complex), z - bb[0]]
    for m in range(1, N):
        acc = (z - bb[0]) * F[m] - m * bb[m]
        for k in range(1, m + 1):
            if bb[k] != 0:
                acc = acc - bb[k] * F[m - k]
        F.append(acc)
    return np.array(F[1:N + 1])


def grunsky(b, N, R, nth=None):
    """Grunsky matrix C = (c_mn)_{m,n<=N} from F_m(Psi(w)) = w^m + sum_n c_mn w^{-n}.
    For a Laurent-polynomial map F_m(Psi(w)) is a Laurent polynomial, so the FFT on |w| = R is exact."""
    nth = nth or max(2048, 16 * N * max(1, len(b) - 1))
    t = 2 * np.pi * np.arange(nth) / nth
    w = np.exp(1j * t)
    F = faber_vals(b, psi(b, R * w), N)
    c = np.fft.fft(F, axis=-1) / nth
    n = np.arange(1, N + 1)
    return c[:, -n] * R ** n[None, :]


def laurent_coeffs(vals, R, N):
    """Coefficients of sum_{k} f_k w^k from samples on |w| = R: returns (f_1..f_N, f_{-1}..f_{-N})."""
    nth = vals.shape[-1]
    c = np.fft.fft(vals, axis=-1) / nth
    k = np.arange(1, N + 1)
    return c[..., k] * R ** (-k), c[..., -k] * R ** k


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def eval_curve(gamma, c, theta):
    """z, dz/dt, d2z/dt2, speed, outward unit normal (complex) of Psi(gamma e^{it})."""
    e = np.exp(1j * theta)
    z, dz, ddz = e.copy(), 1j * e, -e
    for k, ck in enumerate(c, start=1):
        if ck != 0.0:
            ek = np.exp(-1j * k * theta)
            z = z + ck * ek
            dz = dz - 1j * k * ck * ek
            ddz = ddz - k * k * ck * ek
    z, dz, ddz = gamma * z, gamma * dz, gamma * ddz
    speed = np.abs(dz)
    return z, dz, ddz, speed, -1j * dz / speed


def is_jordan(z):
    """True if the closed polygon through the nodes z has no self-intersection."""
    a, b = z, np.roll(z, -1)
    n = len(z)
    d = b - a

    def cross(u, v):
        return u.real * v.imag - u.imag * v.real
    # segment i vs segment j (non-adjacent)
    P = a[:, None]; R = d[:, None]; Qp = a[None, :]; S = d[None, :]
    den = cross(R, S)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = cross(Qp - P, S) / den
        u = cross(Qp - P, R) / den
    hit = (np.abs(den) > 1e-300) & (t > 0) & (t < 1) & (u > 0) & (u < 1)
    idx = np.arange(n)
    adj = (np.abs(idx[:, None] - idx[None, :]) <= 1) | (np.abs(idx[:, None] - idx[None, :]) == n - 1)
    return not np.any(hit & ~adj)


def winding(pt, z):
    return int(np.round(np.sum(np.angle(np.roll(z - pt, -1) / (z - pt))) / (2 * np.pi)))


def check_geometry(curves, n_check=512, min_deriv=0.10, min_clear=0.02):
    """Simple, nested, non-degenerate interfaces with clearance >= min_clear. Returns (ok, d_min)."""
    th = 2 * np.pi * np.arange(n_check) / n_check
    zs = []
    for j, (g, c) in enumerate(curves):
        z, dz, _, sp, _ = eval_curve(g, c, th)
        if not np.all(np.isfinite(z)):
            return False, 0.0
        if j > 0 and np.min(sp / g) < min_deriv:      # |Psi_j'| on |w| = gamma_j
            return False, 0.0
        if not is_jordan(z):
            return False, 0.0
        zs.append(z)
    dmin = np.inf
    for j in range(len(zs) - 1):
        dj = np.min(np.abs(zs[j][:, None] - zs[j + 1][None, :]))
        dmin = min(dmin, dj)
        if any(winding(p, zs[j + 1]) != 1 for p in zs[j][::16]):
            return False, dmin
    return dmin >= min_clear, dmin


# ---------------------------------------------------------------------------
# boundary integral equation  (lambda_j I - K*) phi = dH/dnu  on Gamma_0 u ... u Gamma_L
# ---------------------------------------------------------------------------

def solve_bie(curves, sigmas, n_pts=256):
    nc = len(curves)
    th = 2 * np.pi * np.arange(n_pts) / n_pts
    h = 2 * np.pi / n_pts
    geom = [eval_curve(g, c, th) for g, c in curves]
    Z = np.concatenate([g[0] for g in geom]); NU = np.concatenate([g[4] for g in geom])
    W = np.concatenate([g[3] for g in geom]) * h
    D = Z[:, None] - Z[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        Kmat = np.real(D * np.conj(NU)[:, None]) / np.abs(D) ** 2 * W[None, :] / (2 * np.pi)
    lam = np.empty(nc * n_pts)
    for i, (z, dz, ddz, sp, nu) in enumerate(geom):
        s = slice(i * n_pts, (i + 1) * n_pts)
        kap = np.imag(np.conj(dz) * ddz) / sp ** 3
        Kmat[s, s][np.diag_indices(n_pts)] = kap * sp * h / (4 * np.pi)
        lam[s] = (sigmas[i] + sigmas[i + 1]) / (2 * (sigmas[i] - sigmas[i + 1]))
    A = np.diag(lam) - Kmat
    phi = np.linalg.solve(A, np.column_stack([NU.real, NU.imag]))   # H = x1, H = x2
    return dict(Z=Z, W=W, phi1=phi[:, 0], phi2=phi[:, 1], n=n_pts, nc=nc)


def fpt_row1_bie(sol, core_b, nmax):
    """F^(1)_{1n}, F^(2)_{1n}, n = 1..nmax, from int F_n phi ds (core Faber polynomials)."""
    Fn = faber_vals(core_b, sol['Z'], nmax)
    P = Fn @ (sol['W'] * sol['phi1'])        # H = x1 = 2Re[F_1/2] + const : P = (F1 + F2)/2
    R = Fn @ (sol['W'] * sol['phi2'])        # H = x2 = 2Re[-i F_1/2] + const : R = i(F2 - F1)/2
    return P + 1j * R, P - 1j * R


def exterior_perturbation(zpts, sol, upsample=4):
    """u - H at points outside the inclusion, for H = x1 and H = x2.
    Densities are spectrally interpolated to a finer grid before quadrature."""
    n, nc = sol['n'], sol['nc']
    m = n * upsample
    out1 = np.zeros(np.size(zpts)); out2 = np.zeros(np.size(zpts))
    zf = np.asarray(zpts, complex).ravel()
    for j in range(nc):
        s = slice(j * n, (j + 1) * n)
        # fine nodes of curve j recovered by spectral interpolation of z, |dz| and phi
        def up(v):
            V = np.fft.fft(v); Vf = np.zeros(m, complex)
            Vf[:n // 2] = V[:n // 2]; Vf[-n // 2:] = V[-n // 2:]
            return np.fft.ifft(Vf) * upsample
        Zf = up(sol['Z'][s]); Wf = np.real(up(sol['W'][s])) / upsample
        p1 = np.real(up(sol['phi1'][s])); p2 = np.real(up(sol['phi2'][s]))
        for a in range(0, zf.size, 2000):
            L = np.log(np.abs(zf[a:a + 2000, None] - Zf[None, :])) / (2 * np.pi)
            out1[a:a + 2000] += L @ (Wf * p1)
            out2[a:a + 2000] += L @ (Wf * p2)
    return out1.reshape(np.shape(zpts)), out2.reshape(np.shape(zpts))


# ---------------------------------------------------------------------------
# Theorem 3.4: transfer-matrix formula, truncated to K x K blocks
# ---------------------------------------------------------------------------

def _scaled_transfer(faber_b, g_f, inv_b, g_i, b_in, g_in, K, nth=4096):
    """Scaled transfer blocks (Fourier coefficients on the circles themselves):
       Mt[m,k] = [F_m(Psi_in(g_in e^{it})) / g_f^m]_k,  Nt[m,k] = [same]_{-k},
       Kt[n,k] = [(Phi(Psi_in(g_in e^{it})) / g_i)^{-n}]_{-k}.
    These equal  g_in^k M_mk g_f^{-m},  g_in^{-k} N_mk g_f^{-m},  g_in^{-k} K_nk g_i^{n}."""
    t = 2 * np.pi * np.arange(nth) / nth
    w = g_in * np.exp(1j * t)
    z = psi(b_in, w)
    F = faber_vals(faber_b, z, K) / (g_f ** np.arange(1, K + 1))[:, None]
    c = np.fft.fft(F, axis=-1) / nth
    k = np.arange(1, K + 1)
    Mt, Nt = c[:, k], c[:, -k]
    u = phi_inv(inv_b, z, z) / g_i
    c = np.fft.fft(np.array([u ** (-n) for n in k]), axis=-1) / nth
    return Mt, Nt, c[:, -k]


def _scaled_K_from_U(b_in, g_in, b_out, g_out, K, nth=4096):
    """Scaled K_j = U_j^{-1} for an inner curve (b_in, g_in) = Gamma_{j-1} and an outer curve
    (b_out, g_out) = Gamma_j.  U_j is computed on |w| = g_out, where Phi_{j-1} o Psi_j is defined:
       Ut[k,n] = [(Phi_{j-1}(Psi_j(g_out e^{it})) / g_in)^{-k}]_{-n} = g_in^k U_kn g_out^{-n}.
    Since U_j is upper triangular, the K x K section of its inverse is the inverse of its
    K x K section, and Kt = Ut^{-1} has entries g_out^n K_nk g_in^{-k}."""
    t = 2 * np.pi * np.arange(nth) / nth
    z = psi(b_out, g_out * np.exp(1j * t))
    u = phi_inv(b_in, z, z) / g_in
    k = np.arange(1, K + 1)
    c = np.fft.fft(np.array([u ** (-m) for m in k]), axis=-1) / nth
    Ut = np.triu(c[:, -k])
    return np.linalg.solve(Ut, np.eye(K))


def fpt_row1_matrix(curves, sigmas, K=40):
    """First rows of F^(1), F^(2) from the transfer product Q of Theorem 3.4 (K x K blocks).
    All blocks are written in coefficients normalized on the circles |w| = gamma_j, i.e. Q is
    replaced by the similar matrix S Q S^{-1} with real diagonal S, which leaves the formula of
    Theorem 3.4 unchanged and removes the factors gamma_j^{+-2n}.
    curves = [(gamma_j, c_j)] for j = 0..L (normalized coefficients), sigmas = [s_0, ..., s_L, 1]."""
    L = len(curves) - 1
    bs = [laurent(g, c) for g, c in curves]
    gs = [g for g, _ in curves]
    I = np.eye(K); Z0 = np.zeros((K, K)); Z2 = np.zeros((2 * K, 2 * K))
    n = np.arange(1, K + 1)

    def Bmat(Mt, Nt, Kt, Ct):
        top = np.block([[Mt.T, Z0], [Nt.T - Kt.T @ Ct.T, Kt.T]])
        return np.block([[top, Z2], [Z2, np.conj(top)]])

    def Tmat(j):
        lam = (sigmas[j] + sigmas[j + 1]) / (2 * (sigmas[j] - sigmas[j + 1]))
        return np.block([[2 * lam * I, Z0, Z0, I], [Z0, 2 * lam * I, I, Z0],
                         [Z0, I, 2 * lam * I, Z0], [I, Z0, Z0, 2 * lam * I]])

    def Ct(j):                       # scaled Grunsky matrix of Gamma_j on |w| = gamma_j
        _, Nt, _ = _scaled_transfer(bs[j], gs[j], bs[j], gs[j], bs[j], gs[j], K)
        return Nt

    Q = Bmat(I, Z0, I, Ct(0)).astype(complex)                     # B_0
    for j in range(0, L + 1):
        Q = Q @ Tmat(j)
        if j < L:                                                  # B_{j+1}
            Mt, Nt, _ = _scaled_transfer(bs[j + 1], gs[j + 1], bs[j + 1], gs[j + 1], bs[j], gs[j], K)
            Kt = _scaled_K_from_U(bs[j], gs[j], bs[j + 1], gs[j + 1], K)
            Q = Q @ Bmat(Mt, Nt, Kt, Ct(j + 1))
    # B_{L+1}: core Faber polynomials and core inverse map on Gamma_L (scaled by gamma_L), C_{L+1} = 0
    Mt, Nt, Kt = _scaled_transfer(bs[0], gs[L], bs[0], gs[L], bs[L], gs[L], K)
    Q = Q @ Bmat(Mt, Nt, Kt, Z0)
    Q21, Q22, Q23, Q24 = (Q[K:2 * K, i * K:(i + 1) * K] for i in range(4))
    cQ22 = np.conj(Q22)
    S = Q22 - Q24 @ np.linalg.solve(cQ22, np.conj(Q24))
    X1 = np.linalg.solve(S, Q21 - Q24 @ np.linalg.solve(cQ22, np.conj(Q23)))
    X2 = np.linalg.solve(S, Q23 - Q24 @ np.linalg.solve(cQ22, np.conj(Q21)))
    # column m = 1 of the input block carries the factor gamma_L; unknowns are F_{1n} / (4 pi n gamma_L^n)
    scale = 4 * np.pi * n * gs[L] ** n * gs[L]
    return X1[:, 0] * scale, X2[:, 0] * scale, Q
