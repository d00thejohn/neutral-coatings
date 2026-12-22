"""Remark 4.4: Theorem 3.4 (truncated to K x K blocks) and Corollary 3.7 against the boundary integral method."""
import numpy as np
import fpt_tools as T, fpt_system as S, design_double as M

c0 = M.CORES["kite"]["c0"]; cb = T.laurent(1.0, c0); k = np.arange(1, len(c0) + 1)
sig = [5.0, 0.3, 3.0, 1.0]
level = [(1.0, c0)] + [(g, list(np.array(c0) / g ** (k + 1))) for g in (1.3, 1.6)]
general = [(1.0, c0), (1.4, [-0.05, 0.02]), (1.8, [0.03, 0.0, 0.01])]
for name, cv, Ks in (("level-curve coatings", level, (16, 24, 32)), ("general coatings", general, (16, 64, 112, 128, 160))):
    F1, F2 = T.fpt_row1_bie(T.solve_bie(cv, sig, 1536), cb, 12)
    n = np.arange(1, 13); sc = 4 * np.pi * n * cv[-1][0] ** n
    err = lambda G1, G2: max(np.abs((G1[:12] - F1) / sc).max(), np.abs((G2[:12] - F2) / sc).max())
    print(name)
    for K in Ks:
        G1, G2, cond = S.fpt_row_system(cv, sig, K=K, nth_out=4096)
        with np.errstate(all="ignore"):
            H1, H2, Q = T.fpt_row1_matrix(cv, sig, K=K)
        print(f"  K={K:3d}  Theorem 3.4 {err(H1, H2):.1e}  Corollary 3.7 {err(G1, G2):.1e}  cond {cond:.1f}  max|Q| {np.abs(Q).max():.1e}", flush=True)
