"""Examples 4.5-4.7: re-evaluation of the stored designs with 1024 nodes per interface.

Prints gamma_j, sigma_j, eps_N, the largest scaled FPT with N < n <= N + 4, eps_ext for the coated and the uncoated
core, and, where the paper quotes it, the difference between Corollary 3.7 (K = 96) and the boundary integral method."""
import json
import numpy as np
import fpt_tools as T, fpt_system as S
from make_figures import design

CASES = [("Example 4.5, gamma_2 = 1.65, N = 16", "designs_ellipse_N16.json", 1.65, False),
         ("Example 4.5, gamma_2 = 2, N = 8", "designs_ellipse_N8.json", 2.0, False),
         ("Example 4.5, gamma_2 = 2, N = 16", "designs_ellipse_N16.json", 2.0, False),
         ("Example 4.5, gamma_2 = 2, N = 24", "designs_ellipse_N24.json", 2.0, False),
         ("Figure 1, gamma_2 = 2.6, N = 16", "designs_ellipse_N16_g26.json", 2.6, False),
         ("Example 4.6, three coatings", "design_kite_L3_N16_g165.json", 1.65, True),
         ("Example 4.6, two coatings", "designs_kite_N16.json", 1.65, False),
         ("Example 4.7", "design_car_N16_g180.json", 1.8, True)]

for name, fn, gL, section in CASES:
    D = json.load(open("designs/" + fn)); N = D["N"]
    curves, sig, _ = design(D, gL); c0 = curves[0][1]
    n = np.arange(1, N + 5); sc = 4 * np.pi * n * gL ** n
    sol = T.solve_bie(curves, sig, 1024)
    F1, F2 = T.fpt_row1_bie(sol, T.laurent(1.0, c0), N + 4)
    r = np.maximum(np.abs(F1), np.abs(F2)) / sc
    z = 1.06 * T.eval_curve(gL, curves[-1][1], 2 * np.pi * np.arange(720) / 720)[0]
    ext = lambda s: max(np.abs(p).max() for p in T.exterior_perturbation(z, s))
    print(name)
    print("  gamma", [round(float(g), 5) for g, _ in curves[1:]], " sigma", [round(float(s), 5) for s in sig[1:-1]])
    print(f"  eps_N {r[:N].max():.1e}  next entries {r[N:].max():.1e}  eps_ext {ext(sol):.1e}  "
          f"uncoated {ext(T.solve_bie([(1.0, c0)], [sig[0], 1.0], 1024)):.1e}")
    if section:
        G1, G2, _ = S.fpt_row_system(curves, sig, K=96, nmax=16, nth_out=4096)
        print(f"  Corollary 3.7 vs boundary integral: {max(np.abs((G1 - F1[:16]) / sc[:16]).max(), np.abs((G2 - F2[:16]) / sc[:16]).max()):.1e}")
