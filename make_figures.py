"""Figures of the paper, drawn from the designs stored in designs/."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.path import Path
from matplotlib.colors import LinearSegmentedColormap, Normalize
import fpt_tools as T
import design_double as M

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "font.family": "serif",
                     "mathtext.fontset": "cm", "pdf.fonttype": 42})

# diverging map for log10(sigma) relative to the background sigma = 1
CMAP = LinearSegmentedColormap.from_list("cond", [(0.0, "#164476"), (0.25, "#4e98ce"), (0.375, "#bae0f5"),
                                                  (0.5, "#f8fafc"), (0.625, "#fdd4b2"), (0.75, "#ea784a"),
                                                  (1.0, "#94221c")])
NORM = Normalize(-2.0, 2.0)


def color(sigma):
    return CMAP(NORM(np.clip(np.log10(sigma), -2, 2)))


def design(D, g2):
    if D.get("core") == "asym":                    # core without symmetry, from design_asym.py
        import design_asym as DA
        c0 = [complex(a, b) for a, b in D["c0"]]
        curves, sig = DA.unpack(np.array(D["x"]), c0, D["gammaL"], D["N"])
        return curves, sig, D
    if "L" in D:                                   # triple-coated design from design_triple.py
        import design_triple as D3
        curves, sig = D3.unpack(np.array(D["x"]), D["c0"], D["sigma0"], D["gammaL"], D["N"])
        return curves, sig, D
    d = D["designs"][f"{g2:.2f}"]
    x = np.array(d["x"])
    curves, sig = M.unpack(x, D["c0"], D["sigma0"], g2, D["N"])
    return curves, sig, d


def outline(gamma, c, n=600):
    return T.eval_curve(gamma, c, 2 * np.pi * np.arange(n) / n)[0]


def fig_geometry(D, g2=2.6, path="fig_geometry.pdf"):
    curves, sig, _ = design(D, g2)
    z0, z1, z2 = (outline(*c) for c in curves)
    lim = 1.05 * np.abs(z2).max()
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    for j, z in ((2, z2), (1, z1), (0, z0)):
        ax.add_patch(Polygon(np.c_[z.real, z.imag], closed=True, facecolor=str(0.93 - 0.2 * (2 - j)),
                             edgecolor="k", lw=1.0))
    ax.text(0.0, 0.0, r"$\Omega_0=D$", ha="center", va="center")
    y0, y1, y2 = (np.abs(z.imag).max() for z in (z0, z1, z2))
    ax.text(0.0, -0.5 * (y0 + y1), r"$\Omega_1$", ha="center", va="center")
    ax.text(0.0, -0.5 * (y1 + y2), r"$\Omega_2$", ha="center", va="center")
    ax.text(0.8 * lim, 0.85 * lim, r"$\Omega_3$", ha="center", va="center")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_equipotential_all(Ds, g2=1.65, path="fig_equipotential.pdf", lim=3.0, ng=241):
    """Rows: ellipse, kite, asymmetric core. Columns: uncoated / coated for H = x1, then uncoated / coated for H = x2."""
    g = np.linspace(-lim, lim, ng)
    X, Y = np.meshgrid(g, g); Z = X + 1j * Y
    pts = np.c_[X.ravel(), Y.ravel()]
    levels = np.arange(-2.8, 2.81, 0.2)
    fig, axs = plt.subplots(3, 4, figsize=(6.6, 5.2))
    for r, (name, D) in enumerate(Ds.items()):
        curves, sig, d = design(D, g2)
        c0, s0 = curves[0][1], D["sigma0"]
        sols = [T.solve_bie([(1.0, c0)], [s0, 1.0], 512), T.solve_bie(curves, sig, 512)]
        geos = [([(1.0, c0)], [s0]), (curves, sig)]
        pert = []
        for sol, (cv, sg) in zip(sols, geos):
            zo = outline(*cv[-1])
            mask = Path(np.c_[zo.real, zo.imag]).contains_points(pts, radius=-0.01).reshape(X.shape)
            p1, p2 = np.zeros_like(X), np.zeros_like(X)
            a, b = T.exterior_perturbation(Z[~mask], sol); p1[~mask], p2[~mask] = a, b
            pert.append((mask, p1, p2))
        for c in range(4):
            ax = axs[r, c]
            k = c % 2; H = X if c < 2 else Y
            mask, p1, p2 = pert[k]; p = p1 if c < 2 else p2
            cv, sg = geos[k]
            ax.contour(X, Y, H, levels=levels, colors="#d5dce6", linewidths=0.4, linestyles="solid", zorder=1)
            ax.contour(X, Y, np.ma.array(H + p, mask=mask), levels=levels, colors="#1f2a3a", linewidths=0.5,
                       linestyles="solid", zorder=2)
            for j in range(len(cv) - 1, -1, -1):
                z = outline(*cv[j])
                ax.add_patch(Polygon(np.c_[z.real, z.imag], closed=True, facecolor=color(sg[j]), edgecolor="k",
                                     lw=0.6, zorder=4 + (len(cv) - j)))
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.11, wspace=0.04, hspace=0.04)
    cax = fig.add_axes([0.25, 0.045, 0.5, 0.02])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation="horizontal")
    cb.set_ticks([-2, -1, 0, 1, 2]); cb.set_ticklabels([r"$10^{-2}$", r"$10^{-1}$", r"$1$", r"$10$", r"$10^{2}$"])
    cb.set_label(r"conductivity $\sigma$", labelpad=1)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    read = lambda f: json.load(open("designs/" + f))
    fig_geometry(read("designs_ellipse_N16_g26.json"))
    fig_equipotential_all({"ellipse": read("designs_ellipse_N16.json"),
                           "kite": read("design_kite_L3_N16_g165.json"),     # three coatings
                           "car": read("design_car_N16_g180.json")})         # core without symmetry
    print("figures written")
