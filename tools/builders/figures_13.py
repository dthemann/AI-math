"""Figures for the Module 13 concept guide — Linear Models and Regularisation.

Writes SVG files into part-5-learning-theory/13-linear-models-and-regularization/figures/,
where README.md embeds them. Every number drawn is a worked-example number from
the guide, recomputed here and checked against the value the guide prints, so
picture and text agree exactly. The only randomness is in bias-variance-at-a-point,
which replays the lesson notebook's bias_variance() draw for draw (seed 0, 200
training sets of 30 points), so its numbers are the ones the guide quotes.

    python tools/builders/figures_13.py                            # (re)write every figure
    python tools/builders/figures_13.py lasso-vs-ridge-geometry    # only the named figure(s)
    python tools/builders/figures_13.py --preview DIR              # also write PNG previews to DIR
"""
import argparse
import pathlib
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repo root (tools/builders/ -> repo)
sys.path.insert(0, str(ROOT / "tools"))
from figbuild import plt, arrow, save, label, right_angle, GREY  # noqa: E402,F401

import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Polygon, Rectangle  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.special import expit  # noqa: E402

FIG_DIR = ROOT / "part-5-learning-theory/13-linear-models-and-regularization/figures"

WHITE_BOX = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9)  # lifts text off lines and fills
# Text colours: darker than the C1 / C2 / GREY fills and lines they label, so small text keeps its contrast
GREY_TEXT, DARK_ORANGE, DARK_GREEN = "0.4", "#b35806", "#1e7b1e"


def check(value, guide, tol):
    """Return `value` after confirming that it matches the number the guide prints (to `tol`)."""
    if abs(float(value) - guide) > tol:
        raise AssertionError(f"recomputed {float(value)!r}, but the guide prints {guide}")
    return value


def boxed(ax, xy, text, color="k", offset=(0, 0), fontsize=9.5, ha="center", va="center"):
    """Like figbuild.label, but on a translucent white card so it stays readable over fills and lines."""
    ax.annotate(text, xy, textcoords="offset points", xytext=offset, color=color, fontsize=fontsize,
                ha=ha, va=va, bbox=WHITE_BOX, zorder=6)


def leader(ax, xy, xytext, text, color="k", fontsize=9, ha="center", va="center", card=False):
    """Text at `xytext` with a thin line to the data point `xy`, for objects too small to hold their own label."""
    ax.annotate(text, xy, xytext=xytext, color=color, fontsize=fontsize, ha=ha, va=va, zorder=6,
                bbox=WHITE_BOX if card else None,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=1, shrinkB=1))


def minus(text):
    """Typographic minus signs in plain (non-maths) text."""
    return text.replace("-", "−")


def tint(color, amount):
    """`color` mixed with white: amount 1 is the colour itself, 0 is white (an opaque light fill)."""
    return tuple(amount * c + (1 - amount) for c in to_rgb(color))


def diagram(ax, xlim, ylim, title, xlabel):
    """A diagram panel: equal aspect, no ticks, no frame, no grid; title and xlabel carry the words."""
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title)
    ax.set_xlabel(xlabel, fontsize=9.5)


# ============================================================================
# The guide's worked examples, shared by several figures
# ============================================================================
G = np.array([[1.0, 0.9], [0.9, 1.0]])      # Section 4: X^T X of two standardised features with correlation 0.9
XTY = np.array([1.0, 0.8])                  # ... and X^T y; Section 5 reuses the pair for coordinate descent
V1 = np.array([1.0, 1.0]) / np.sqrt(2)      # eigenvectors of X^T X: the "shared" direction ...
V2 = np.array([1.0, -1.0]) / np.sqrt(2)     # ... and the "difference" direction
D2 = np.array([V1 @ G @ V1, V2 @ G @ V2])   # their eigenvalues d_j^2 = 1.9 and 0.1
assert np.allclose(G @ V1, D2[0] * V1) and np.allclose(G @ V2, D2[1] * V2)

X5 = np.arange(1.0, 6.0)                    # Section 2: the five-point OLS example
Y5 = np.array([2.0, 3.0, 5.0, 4.0, 6.0])

XL = np.arange(-2.0, 3.0)                   # Section 6: the logistic-regression example
YL = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
YSEP = np.array([0.0, 0.0, 0.0, 1.0, 1.0])  # ... and its separable relabelling


def ridge(lam):
    """Section 4: (X^T X + lam I)^{-1} X^T y for the collinear pair; lam = 0 is OLS."""
    return np.linalg.solve(G + lam * np.eye(2), XTY)


def ridge_sign_change():
    """Section 4: the one lam > 0 where ridge's beta_2 = ((G_00 + lam) X^T y_1 - G_01 X^T y_0) / det is zero."""
    return G[0, 1] * XTY[0] / XTY[1] - G[0, 0]


def soft(z, lam):
    """Section 5: the soft-thresholding operator S_lam(z) = sign(z) max(|z| - lam, 0)."""
    return np.sign(z) * np.maximum(np.abs(z) - lam, 0.0) + 0.0      # + 0.0 turns -0.0 into 0.0


def lasso_cd(lam, sweeps=400):
    """Section 5: coordinate descent on 1/2 ||y - X b||^2 + lam ||b||_1, from b = 0, using X^T X and X^T y only."""
    b = np.zeros(2)
    for _ in range(sweeps):
        for j in range(2):
            k = 1 - j
            b[j] = soft(XTY[j] - G[j, k] * b[k], lam) / G[j, j]
    return b


def rss_level(b, ols):
    """(b - OLS)^T X^T X (b - OLS): the residual sum of squares minus its minimum."""
    d = np.atleast_2d(b) - ols
    return np.einsum("ij,jk,ik->i", d, G, d)


def rss_contour(q, ols, n=721):
    """The level set rss_level = q: an ellipse round OLS with semi-axes sqrt(q / d_j^2) along v_j."""
    t = np.linspace(0, 2 * np.pi, n)
    return ols + np.outer(np.cos(t), np.sqrt(q / D2[1]) * V2) + np.outer(np.sin(t), np.sqrt(q / D2[0]) * V1)


def ols_line(x, y):
    """Intercept and slope of the least-squares line, with the hat-matrix diagonal and the residuals."""
    X = np.c_[np.ones_like(x), x]
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    h = np.einsum("ij,jk,ik->i", X, np.linalg.inv(X.T @ X), X)
    return beta, h, y - X @ beta


def logistic_nll(beta, x, y):
    """Section 6: NLL(beta) = sum log(1 + e^eta) - y eta, with eta = beta_0 + beta_1 x."""
    eta = beta[0] + beta[1] * x
    return np.sum(np.logaddexp(0.0, eta) - y * eta)


def logistic_newton(x, y, steps):
    """Section 6: Newton / IRLS from beta = 0; returns every iterate."""
    X = np.c_[np.ones_like(x), x]
    b = np.zeros(2)
    out = [b.copy()]
    for _ in range(steps):
        p = expit(X @ b)
        b = b + np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
        out.append(b.copy())
    return out


def bias_variance(degree, n_train=30, n_rep=200, sigma=0.3, seed=0):
    """Section 8: the lesson notebook's simulation, replayed draw for draw (including the test-noise draws)."""
    g = np.random.default_rng(seed)
    x_grid = np.linspace(0, 1, 101)
    f_grid = np.sin(2 * np.pi * x_grid)
    preds = np.empty((n_rep, len(x_grid)))
    for r in range(n_rep):
        x = g.uniform(0, 1, n_train)
        y = np.sin(2 * np.pi * x) + sigma * g.normal(size=n_train)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                   # degree 9 is badly conditioned on 30 points
            coef = np.polyfit(x, y, degree)
        preds[r] = np.polyval(coef, x_grid)
        g.normal(size=len(x_grid))                            # the lesson's fresh test noise: keeps the stream in step
    bias2 = float(np.mean((preds.mean(axis=0) - f_grid) ** 2))
    var = float(np.mean(preds.var(axis=0)))
    return bias2, var, preds, x_grid


# ============================================================================
# FIGURES (one function per file; each returns the matplotlib Figure)
# ============================================================================
def fig_ridge_svd_filter():
    """Section 4: OLS split along the eigen-directions of X^T X; ridge keeps 0.79 of one part and 0.17 of the other."""
    ols = ridge(0.0)
    check(ols[0], 1.474, 5e-4); check(ols[1], -0.526, 5e-4)
    check(D2[0], 1.9, 1e-12); check(D2[1], 0.1, 1e-12)
    lam = 0.5
    b = ridge(lam)
    check(b[0], 0.542, 5e-4); check(b[1], 0.208, 5e-4)
    filt = D2 / (D2 + lam)
    check(filt[0], 0.79, 5e-3); check(filt[1], 0.17, 5e-3)
    df = check(filt.sum(), 0.96, 5e-3)
    check(np.linalg.norm(b), 0.58, 5e-3); check(np.linalg.norm(ols), 1.56, 5e-3)
    b01 = ridge(0.1)
    check(b01[0], 0.95, 1e-12); check(b01[1], -0.05, 1e-12)
    ols_parts = [(v @ XTY) / d * v for v, d in zip((V1, V2), D2)]    # <v_j, X^T y> / d_j^2 along v_j
    ridge_parts = [f * p for f, p in zip(filt, ols_parts)]
    assert np.allclose(sum(ols_parts), ols) and np.allclose(sum(ridge_parts), b)
    lam_cross = check(ridge_sign_change(), 0.125, 1e-12)              # beta_2 = 0 where 0.8 (1 + lam) = 0.9
    assert abs(ridge(lam_cross)[1]) < 1e-12

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    # (a) the two eigen-directions, the parts of OLS and of ridge along them, and the ridge path
    s = np.array([-3.0, 3.0])
    ax1.plot(s * V1[0], s * V1[1], color="C2", lw=1.3, zorder=1)
    ax1.plot(s * V2[0], s * V2[1], color="C3", lw=1.3, ls="--", zorder=1)
    lams = np.concatenate([[0.0], np.geomspace(1e-3, 1e4, 600)])
    path = np.array([ridge(v) for v in lams])
    ax1.plot(path[:, 0], path[:, 1], color="C1", lw=1.2, zorder=2)
    ax1.plot(*np.array([ridge(v) for v in (0.1, lam_cross, 1, 2, 5)]).T, "o", color="C1", ms=3.5, zorder=3)
    for parts, pt, col in [(ols_parts, ols, "k"), (ridge_parts, b, "C1")]:
        ax1.plot([parts[0][0], pt[0], parts[1][0]], [parts[0][1], pt[1], parts[1][1]], ls=":", color=col, lw=1.2,
                 zorder=2)
        ax1.plot(*np.array(parts).T, "o", ms=5, mfc="white", mec=col, mew=1.3, zorder=4)
    for k, (col, txt, off) in enumerate([("C2", f"×{filt[0]:.2f}", (-12, 2)), ("C3", f"×{filt[1]:.2f}", (8, 8))]):
        ax1.annotate("", xy=ridge_parts[k], xytext=ols_parts[k], zorder=5,
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=2, shrinkA=3, shrinkB=3, mutation_scale=12))
        mid = (ridge_parts[k] + ols_parts[k]) / 2
        boxed(ax1, mid, txt, color=DARK_GREEN if col == "C2" else col, offset=off, fontsize=10,
              ha="right" if k == 0 else "left", va="center" if k == 0 else "bottom")
    ax1.plot(*ols, "o", color="k", ms=7, zorder=6)
    label(ax1, ols, minus(f"OLS\n({ols[0]:.2f}, {ols[1]:.2f})"), offset=(8, 0), va="center", fontsize=9.5)
    ax1.plot(*b, "s", color="C1", mec="k", ms=7, zorder=6)
    leader(ax1, b, (0.86, 0.5), f"ridge, λ = {lam:g}: ({b[0]:.2f}, {b[1]:.2f})", color=DARK_ORANGE, fontsize=9.5,
           ha="left")
    # each direction is named where its line leaves the panel
    label(ax1, (-0.22, 0.58), f"shared $v_1$:  $d_1^2 = {D2[0]:g}$", color=DARK_GREEN, offset=(0, 0), va="center",
          fontsize=9.5)
    label(ax1, (1.2, -1.05), f"difference $v_2$:  $d_2^2 = {D2[1]:g}$", color="C3", offset=(0, 0), va="center",
          fontsize=9.5)
    ax1.legend(handles=[Line2D([], [], color="C1", lw=1.2, marker="o", ms=3.5, label="ridge path, λ from 0 to ∞"),
                        Line2D([], [], color="k", lw=1.2, ls=":", marker="o", ms=5, mfc="white",
                               label="parts along $v_1$ and $v_2$")],
               loc="lower left", fontsize=8.5, handlelength=1.4)
    ax1.set_xlim(-0.25, 2.1); ax1.set_ylim(-1.15, 0.65); ax1.set_aspect("equal")
    ax1.set_title("(a) Ridge shrinks each eigen-direction\nby its own factor")
    ax1.set_xlabel(r"$\beta_1$"); ax1.set_ylabel(r"$\beta_2$")

    # (b) the filter factors and their sum, the effective degrees of freedom
    lg = np.geomspace(0.01, 100, 400)
    f1, f2 = D2[0] / (D2[0] + lg), D2[1] / (D2[1] + lg)
    ax2.semilogx(lg, f1, color="C2", lw=1.8, label=f"shared: ${D2[0]:g}/({D2[0]:g} + \\lambda)$")
    ax2.semilogx(lg, f2, color="C3", lw=1.8, ls="--", label=f"difference: ${D2[1]:g}/({D2[1]:g} + \\lambda)$")
    ax2.semilogx(lg, f1 + f2, color="k", lw=2, label=r"df$(\lambda)$ = their sum")
    ax2.axvline(lam, color=GREY, ls=":", lw=1.2)
    ax2.axhline(0.5, color=GREY, ls=":", lw=1.0, zorder=1)
    ax2.plot([lam] * 3, [filt[0], filt[1], df], "o", color="k", ms=5, zorder=5)
    boxed(ax2, (lam, df), f"df({lam:g}) = {filt[0]:.2f} + {filt[1]:.2f} = {df:.2f}", offset=(8, 10), ha="left",
          fontsize=9.5)
    ax2.plot(D2, [0.5, 0.5], "o", mfc="white", mec="k", ms=7, mew=1.3, zorder=5)
    label(ax2, (0.0115, 0.36), "halved where\n" r"$\lambda = d_j^2$", offset=(0, 0), ha="left", va="center",
          fontsize=9.5)
    ax2.set_xlim(0.01, 100); ax2.set_ylim(0, 2.05)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.set_title(r"(b) Filter factors $d_j^2/(d_j^2 + \lambda)$ and df($\lambda$)")
    ax2.set_xlabel(r"$\lambda$ (log scale)"); ax2.set_ylabel("fraction kept / degrees of freedom")
    fig.tight_layout()
    return fig


def fig_lasso_vs_ridge_geometry():
    """Section 5: RSS ellipses meet the L1 diamond at a corner (lasso) and the L2 disc at a smooth point (ridge)."""
    ols = ridge(0.0)
    check(np.abs(ols).sum(), 2.0, 1e-12)
    lam_l, lam_r = 0.3, 0.5
    # the worked example's coordinate descent from 0: sweep 1 gives (0.7, 0), and later sweeps change nothing
    b1 = check(soft(XTY[0] - G[0, 1] * 0.0, lam_l) / G[0, 0], 0.7, 1e-12)      # x_1^T r = 1
    r2 = check(XTY[1] - G[1, 0] * b1, 0.17, 1e-12)                              # x_2^T r = 0.8 - 0.9 * 0.7
    check(soft(r2, lam_l), 0.0, 0)
    bl = lasso_cd(lam_l)
    check(bl[0], 0.7, 1e-12); check(bl[1], 0.0, 0)
    g_l = XTY - G @ bl                                       # -grad of the smooth part, (0.30, 0.17)
    check(g_l[0], 0.3, 1e-12); check(g_l[1], 0.17, 1e-12)
    assert abs(g_l[1]) <= g_l[0]                             # inside the 90-degree normal cone of the corner
    budget = np.abs(bl).sum()                                # the constrained form's t = 0.7
    br = ridge(lam_r)
    radius = check(np.linalg.norm(br), 0.58, 5e-3)
    g_r = XTY - G @ br                                       # = lam * beta: radial, normal to the circle
    assert np.allclose(g_r, lam_r * br)
    q_l, q_r = rss_level(bl, ols)[0], rss_level(br, ols)[0]
    th = np.linspace(0, 2 * np.pi, 200_001)                  # the touching levels are the minima on the boundaries
    u = np.c_[np.cos(th), np.sin(th)]
    assert abs(rss_level(budget * u / np.abs(u).sum(axis=1, keepdims=True), ols).min() - q_l) < 1e-9
    assert abs(rss_level(radius * u, ols).min() - q_r) < 1e-9
    # the lasso path from the KKT conditions: both coefficients move until beta_2 = 0, then beta = (1 - lam, 0)
    step = np.linalg.solve(G, np.array([1.0, -1.0]))         # d beta / d lam = -G^{-1} sign(beta) while both are active
    lam_kink = ols[1] / step[1]                              # 1/19
    check(lam_kink, 1 / 19, 1e-12)
    kink = ols - lam_kink * step
    check(kink[0], 0.947, 5e-4)
    for v in (0.02, lam_kink, 0.1, 0.3, 0.6, 1.0, 1.2):     # the formula agrees with coordinate descent
        want = ols - v * step if v <= lam_kink else np.array([max(XTY[0] - v, 0.0), 0.0])
        assert np.allclose(lasso_cd(v, sweeps=2000), want, atol=1e-9)
    lam_end = XTY[0] / G[0, 0]                               # beta_1 = (X^T y_1 - lam) / G_00 reaches 0 at lam = 1
    lasso_path = np.array([ols, kink, [0.0, 0.0]])
    lam_cross = ridge_sign_change()                          # ridge crosses beta_2 = 0 once, at lam = 0.125
    cross = ridge(lam_cross)
    lams = np.concatenate([[0.0], np.geomspace(1e-3, 1e4, 600)])
    ridge_path = np.array([ridge(v) for v in lams])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax in (ax1, ax2):
        ax.axhline(0, color=GREY, lw=0.8, zorder=0); ax.axvline(0, color=GREY, lw=0.8, zorder=0)
        for q in (0.01, 0.05):
            e = rss_contour(q, ols)
            ax.plot(e[:, 0], e[:, 1], color=GREY, lw=0.9, zorder=1)
        ax.plot(*ols, "o", color="k", ms=6, zorder=6)
        # one line in the empty band below the diamond / disc, so no card covers the touching (black) ellipse
        leader(ax, ols, (0.78, -0.95), minus(f"OLS ({ols[0]:.2f}, {ols[1]:.2f})"), fontsize=9.5)
        ax.set_xlim(-0.9, 2.5); ax.set_ylim(-1.55, 0.9); ax.set_aspect("equal")   # room for (b)'s whole ellipse
        ax.set_xlabel(r"$\beta_1$"); ax.set_ylabel(r"$\beta_2$")

    # (a) lasso: the diamond, the touching ellipse, the normal cone of the corner, the path
    dia = np.array([[budget, 0], [0, budget], [-budget, 0], [0, -budget]])
    ax1.add_patch(Polygon(dia, closed=True, fc="C0", alpha=0.15, lw=0, zorder=1))
    ax1.add_patch(Polygon(dia, closed=True, fc="none", ec="C0", lw=1.6, zorder=2))
    label(ax1, (-0.85, 0.78), f"$|\\beta_1| + |\\beta_2| \\leq {budget:g}$", color="C0", offset=(0, 0), va="center",
          fontsize=10.5)
    e = rss_contour(q_l, ols)
    ax1.plot(e[:, 0], e[:, 1], color="k", lw=1.6, zorder=3)
    ax1.plot(lasso_path[:, 0], lasso_path[:, 1], color="C0", lw=2.5, alpha=0.55, solid_capstyle="round", zorder=2)
    cone = 0.4 / np.sqrt(2)
    ax1.add_patch(Polygon([bl, bl + cone * np.array([1, 1]), bl + cone * np.array([1, -1])], closed=True,
                          fc="C3", alpha=0.08, lw=0, zorder=1))
    for sgn in (1, -1):
        ax1.plot([bl[0], bl[0] + cone], [0, sgn * cone], color="C3", ls="--", lw=1.1, zorder=3)
    arrow(ax1, g_l, start=bl, color="C3", lw=1.8, zorder=5)
    label(ax1, (0.86, 0.36), f"$-\\nabla = ({g_l[0]:.2f},\\ {g_l[1]:.2f})$ lies in the\n"
          f"90° cone: $|{g_l[1]:g}| \\leq {lam_l:g}$", color="C3", offset=(0, 0), fontsize=9.5)
    ax1.plot(*bl, "*", color="C3", mec="k", mew=0.6, ms=14, zorder=7)
    boxed(ax1, bl, f"({bl[0]:g}, {bl[1]:g})", color="C3", offset=(-14, -6), ha="right", va="top", fontsize=9.5)
    ax1.legend(handles=[Line2D([], [], color=GREY, lw=0.9, label="RSS contours (black: first touch)"),
                        Line2D([], [], color="C0", lw=2.5, alpha=0.55, label=f"lasso path, λ from 0 to {lam_end:g}")],
               loc="lower left", fontsize=8.5)
    ax1.set_title(f"(a) Lasso, λ = {lam_l:g}: the ellipse meets a corner")

    # (b) ridge: the disc, the touching ellipse, the radial gradient, the path that crosses the axis once
    ax2.add_patch(Circle((0, 0), radius, fc="C1", alpha=0.15, lw=0, zorder=1))
    ax2.add_patch(Circle((0, 0), radius, fc="none", ec="C1", lw=1.6, ls="--", zorder=2))
    label(ax2, (-0.85, 0.78), f"$\\|\\beta\\| \\leq {radius:.2f}$", color=DARK_ORANGE, offset=(0, 0), va="center",
          fontsize=10.5)
    e = rss_contour(q_r, ols)
    ax2.plot(e[:, 0], e[:, 1], color="k", lw=1.6, zorder=3)
    ax2.plot(ridge_path[:, 0], ridge_path[:, 1], color="C1", lw=2.5, alpha=0.55, solid_capstyle="round", zorder=2)
    ax2.plot(*cross, "o", mfc="white", mec="C1", mew=1.6, ms=7, zorder=6)
    leader(ax2, cross, (1.35, 0.2), f"$\\beta_2 = 0$ only at\n$\\lambda = {lam_cross:g}$", color=DARK_ORANGE,
           fontsize=9.5, ha="left")
    arrow(ax2, g_r, start=br, color="C3", lw=1.8, zorder=5)
    leader(ax2, br + g_r, (0.80, 0.62), f"$-\\nabla = {lam_r:g}\\,\\beta$: along the radius", color="C3",
           fontsize=9.5, ha="left")
    ax2.plot(*br, "s", color="C1", mec="k", mew=0.8, ms=8, zorder=7)
    leader(ax2, br, (0.15, 0.72), f"({br[0]:.2f}, {br[1]:.2f})", color=DARK_ORANGE, fontsize=9.5)
    ax2.legend(handles=[Line2D([], [], color=GREY, lw=0.9, label="RSS contours (black: first touch)"),
                        Line2D([], [], color="C1", lw=2.5, alpha=0.55, label="ridge path, λ from 0 to ∞")],
               loc="lower left", fontsize=8.5)
    ax2.set_title(f"(b) Ridge, λ = {lam_r:g}: the ellipse meets the round ball")
    fig.tight_layout()
    return fig


def fig_soft_threshold():
    """Section 5: the kink that makes 0 optimal for z = -0.5, and both shrinkage rules on the worked coefficients."""
    lam = 1.0
    z = -0.5
    data = lambda b: 0.5 * (b - z) ** 2                                  # noqa: E731
    lasso = lambda b: data(b) + lam * np.abs(b)                          # noqa: E731
    ridge1 = lambda b: data(b) + 0.5 * lam * b ** 2                      # noqa: E731  minimiser z / (1 + lam)
    check(lasso(0.0), 0.125, 1e-12)
    check(soft(z, lam), 0.0, 0)
    r_min = check(z / (1 + lam), -0.25, 1e-12)
    check(ridge1(r_min), 0.0625, 1e-12)
    left, right = (0 - z) - lam, (0 - z) + lam                           # one-sided slopes of the lasso objective at 0
    check(left, -0.5, 1e-12); check(right, 1.5, 1e-12)
    coefs = np.array([3.0, -0.5, 1.2])
    las, rid = soft(coefs, lam), coefs / (1 + lam)
    for got, want in zip(las, (2, 0, 0.2)):
        check(got, want, 1e-12)
    for got, want in zip(rid, (1.5, -0.25, 0.6)):
        check(got, want, 1e-12)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.9))

    # (a) the one-dimensional problem for the killed coefficient
    bb = np.linspace(-1.25, 0.75, 401)
    ax1.plot(bb, data(bb), color=GREY, ls=":", lw=1.8, label=f"data term $\\frac{{1}}{{2}}(\\beta + {-z:g})^2$")
    ax1.plot(bb, lasso(bb), color="C0", lw=2, label=r"lasso: $+\,|\beta|$")
    ax1.plot(bb, ridge1(bb), color="C1", lw=2, ls="--", label=r"ridge: $+\,\frac{1}{2}\beta^2$")
    ax1.plot(z, 0, "o", color=GREY, ms=6, zorder=5, clip_on=False)
    leader(ax1, (z, 0.012), (-0.86, 0.2), "OLS", color=GREY_TEXT, fontsize=9.5)
    for slope, sx in [(left, -0.45), (right, 0.4)]:                   # the two one-sided tangents: a V, not a U
        ax1.plot([0, sx], [lasso(0.0), lasso(0.0) + slope * sx], color="k", lw=1.2, ls=(0, (4, 2)), zorder=4)
    ax1.plot(0, lasso(0.0), "*", color="C0", mec="k", mew=0.6, ms=14, zorder=6)
    ax1.plot(r_min, ridge1(r_min), "s", color="C1", mec="k", mew=0.6, ms=7, zorder=6)
    ax1.annotate(minus(f"slopes at 0:\n{left:g} on the left,\n+{right:g} on the right:\nuphill both ways"),
                 (0.0, lasso(0.0) + 0.02), xytext=(-0.17, 0.8), ha="center", va="center", fontsize=9, zorder=6,
                 bbox=WHITE_BOX, arrowprops=dict(arrowstyle="-|>", color="k", lw=1, shrinkA=2, shrinkB=4))
    ax1.set_xlim(-1.25, 0.75); ax1.set_ylim(0, 1.6)
    ax1.legend(loc="upper center", fontsize=9)
    ax1.set_title(f"(a) One coordinate: $z = {z:g}$, $\\lambda = {lam:g}$")
    ax1.set_xlabel(r"$\beta$"); ax1.set_ylabel("objective")

    # (b) the two shrinkage rules, with the worked example's three coefficients
    zz = np.linspace(-3.5, 3.5, 701)
    ax2.axvspan(-lam, lam, color=GREY, alpha=0.15, lw=0)
    label(ax2, (0, 2.55), "dead zone:\nlasso gives\nexactly 0", color=GREY_TEXT, offset=(0, 0), ha="center",
          va="center", fontsize=9)
    ax2.plot(zz, zz, color=GREY, ls=":", lw=1.5)
    ax2.plot(zz, soft(zz, lam), color="C0", lw=2)
    ax2.plot(zz, zz / (1 + lam), color="C1", lw=2, ls="--")
    for c, l_, r_ in zip(coefs, las, rid):
        ax2.plot([c, c], [c, min(l_, r_) if c > 0 else max(l_, r_)], color=GREY, lw=1, zorder=2)
        ax2.plot(c, c, "o", color=GREY, ms=4, zorder=3)
        ax2.plot(c, l_, "*", color="C0", mec="k", mew=0.5, ms=12, zorder=5)
        ax2.plot(c, r_, "s", color="C1", mec="k", mew=0.5, ms=6, zorder=5)
    for (c, l_, r_), xy, ha, va in zip(zip(coefs, las, rid), [(2.85, 3.3), (-0.68, 0.22), (1.32, -0.12)],
                                       ["right", "right", "left"], ["center", "bottom", "top"]):
        label(ax2, xy, minus(f"{c:g} → {l_:g} / {r_:g}"), offset=(0, 0), ha=ha, va=va, fontsize=9)
    ax2.set_xlim(-3.5, 3.5); ax2.set_ylim(-3.5, 3.5); ax2.set_aspect("equal")
    ax2.legend(handles=[Line2D([], [], color=GREY, ls=":", lw=1.5, marker="o", ms=4, label="no penalty: $z$"),
                        Line2D([], [], color="C0", lw=2, marker="*", ms=11, mec="k", mew=0.5, label=r"lasso $S_1(z)$"),
                        Line2D([], [], color="C1", lw=2, ls="--", marker="s", ms=6, mec="k", mew=0.5,
                               label=r"ridge $z/2$")],
               loc="lower right", fontsize=9, title="$z$ → lasso / ridge", title_fontsize=9)
    ax2.set_title(f"(b) Shrinkage rules, $\\lambda = {lam:g}$")
    ax2.set_xlabel("OLS coefficient $z$"); ax2.set_ylabel("penalised coefficient")
    fig.tight_layout()
    return fig


def fig_logistic_separable():
    """Section 6: the fitted sigmoid against a straight line; separable labels have no finite MLE."""
    it = logistic_newton(XL, YL, 10)
    check(it[1][0], 0.4, 1e-12); check(it[1][1], 0.8, 1e-12)
    beta = it[-1]
    check(beta[0], 0.623, 5e-4); check(beta[1], 1.090, 5e-4)
    check(-logistic_nll(np.zeros(2), XL, YL), -3.47, 5e-3); check(-logistic_nll(beta, XL, YL), -2.42, 5e-3)
    boundary = check(-beta[0] / beta[1], -0.57, 5e-3)
    p0 = check(expit(beta[0]), 0.65, 5e-3)
    odds0, odds1 = np.exp(beta[0]), np.exp(beta[0] + beta[1])
    ratio = check(odds1 / odds0, 2.98, 5e-3)
    p_hat = expit(beta[0] + beta[1] * XL)
    check(p_hat.sum(), YL.sum(), 1e-9)                                # calibration-in-the-large
    ls = np.polyfit(XL, YL, 1)                                        # the least-squares line 0.6 + 0.2 x
    check(ls[1], 0.6, 1e-12); check(ls[0], 0.2, 1e-12)
    direction = np.array([-0.5, 1.0])                                 # separates (0, 0, 0, 1, 1) at x = 0.5
    cs = (1, 3, 10)
    nll_sep = [logistic_nll(c * direction, XL, YSEP) for c in cs]
    for got, want in zip(nll_sep, (1.43, 0.43, 0.013)):
        check(got, want, 5e-3 if want > 0.1 else 5e-4)
    assert np.all(np.diff([logistic_nll(c * direction, XL, YSEP) for c in np.linspace(0, 40, 81)]) < 0)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 3.7))
    xs = np.linspace(-4, 4, 401)

    # (a) the fitted model on the guide's labels
    ax1.axhspan(1, 1.45, color=GREY, alpha=0.18, lw=0); ax1.axhspan(-0.3, 0, color=GREY, alpha=0.18, lw=0)
    label(ax1, (-3.9, 1.32), "impossible probabilities", color=GREY_TEXT, offset=(0, 0), va="center", fontsize=8.5)
    ax1.plot(xs, np.polyval(ls, xs), color="C1", lw=1.6, ls="--", label="least squares")
    ax1.plot(xs, expit(beta[0] + beta[1] * xs), color="C0", lw=2, label="logistic fit")
    ax1.plot(XL, YL, "o", color="k", ms=6, zorder=5)
    ax1.axvline(boundary, color=GREY, ls=":", lw=1.3)
    ax1.plot(boundary, 0.5, "o", mfc="white", mec="C0", mew=1.4, ms=6, zorder=6)
    label(ax1, (-0.75, 0.55), minus(f"p = 0.5 at\nx = {boundary:.2f}"), color="C0", offset=(0, 0), ha="right",
          va="bottom", fontsize=9)
    ax1.plot(0, p0, "s", color="C0", mec="k", mew=0.6, ms=6, zorder=6)
    label(ax1, (0, p0), f"p(0) = {p0:.2f}", color="C0", offset=(6, -5), va="top", fontsize=9)
    label(ax1, (0.0, 0.25), f"odds {odds0:.2f} → {odds1:.2f}:\n×{ratio:.2f} per unit of x", color="C0", offset=(0, 0),
          va="center", fontsize=8.5)
    ax1.set_xlim(-4, 4); ax1.set_ylim(-0.3, 1.45)
    ax1.legend(loc="lower right", fontsize=8, borderpad=0.3, labelspacing=0.25, handlelength=1.2, borderaxespad=0.25)
    ax1.set_title("(a) The fitted model")
    ax1.set_xlabel("$x$"); ax1.set_ylabel("$P(y = 1)$")

    # (b) separable labels: every steeper sigmoid fits better
    ax2.plot([-4, 0.5, 0.5, 4], [0, 0, 1, 1], color=GREY, lw=1.4, zorder=1)
    for c, v, lsty in zip(cs, nll_sep, (":", "--", "-")):
        ax2.plot(xs, expit(c * (xs - 0.5)), color="C3", lw=1.8, ls=lsty,
                 label=f"c = {c}: {v:.2f}" if v > 0.1 else f"c = {c}: {v:.3f}")
    ax2.plot(XL, YSEP, "o", color="k", ms=6, zorder=5)
    leader(ax2, (0.5, 0.3), (1.0, 0.3), "limit\n(grey step):\nNLL → 0,\nnever reached", color=GREY_TEXT,
           fontsize=8.5, ha="left")
    ax2.set_xlim(-4, 4); ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc="upper left", fontsize=8.5, title="NLL", title_fontsize=8.5, handlelength=1.5)
    ax2.set_title("(b) Separable labels:\nsteeper is always better")
    ax2.set_xlabel("$x$"); ax2.set_ylabel(r"$\sigma(c\,(x - 0.5))$")

    # (c) the NLL along a ray: a minimum on the guide's labels, none on the separable ones
    rr = np.linspace(0, 12, 481)
    unit = beta / np.linalg.norm(beta)
    ax3.axhline(0, color=GREY, ls="--", lw=1)
    label(ax3, (11.8, 0), "infimum 0", color=GREY_TEXT, offset=(0, -3), ha="right", va="top", fontsize=8.5)
    ax3.plot(rr, [logistic_nll(r * unit, XL, YL) for r in rr], color="C0", lw=2,
             label="labels (" + ", ".join(f"{v:g}" for v in YL) + ")")
    ax3.plot(rr, [logistic_nll(r * direction / np.linalg.norm(direction), XL, YSEP) for r in rr], color="C3", lw=2,
             label="labels (" + ", ".join(f"{v:g}" for v in YSEP) + ")")
    ax3.plot(np.linalg.norm(beta), logistic_nll(beta, XL, YL), "o", color="C0", mec="k", ms=7, zorder=5)
    label(ax3, (np.linalg.norm(beta), logistic_nll(beta, XL, YL)), "MLE", color="C0", offset=(0, -14), ha="center",
          fontsize=9)
    for c, v in zip(cs, nll_sep):
        ax3.plot(c * np.linalg.norm(direction), v, "o", color="C3", ms=5, zorder=5)
        label(ax3, (c * np.linalg.norm(direction), v), f"c = {c}", color="C3", offset=(3, 5),
              ha="right" if c == 10 else "left", fontsize=8.5)
    ax3.set_xlim(0, 12); ax3.set_ylim(-0.4, 3.8)
    ax3.legend(loc="center right", fontsize=8.5)
    ax3.set_title("(c) NLL along a ray:\na minimum, or none")
    ax3.set_xlabel(r"$\|\beta\|$"); ax3.set_ylabel("NLL")
    fig.tight_layout()
    return fig


def fig_glm_families():
    """Section 7: three GLMs, each with its mean curve and the distribution of Y at three inputs drawn sideways."""
    beta5, _, e5 = ols_line(X5, Y5)
    check(beta5[0], 1.3, 1e-12); check(beta5[1], 0.9, 1e-12)
    s2 = check(e5 @ e5 / (len(X5) - 2), 0.633, 5e-4)
    sd = np.sqrt(s2)
    beta_l = logistic_newton(XL, YL, 10)[-1]
    check(beta_l[0], 0.623, 5e-4); check(beta_l[1], 1.090, 5e-4)       # panel (b)'s title prints them to 3 decimals
    c0, c1 = -2.0, 0.5                                                # Section 7: log mu = -2 + 0.5 x
    mu_p = lambda x: np.exp(c0 + c1 * x)                               # noqa: E731
    check(mu_p(2), 0.368, 5e-4); check(mu_p(4), 1.0, 1e-12)
    rate = check(np.exp(c1), 1.65, 5e-3)                               # the rate ratio per unit of x

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 3.6))

    # (a) Gaussian, identity link
    xs = np.linspace(0, 6.5, 200)
    scale = 1.6                                                        # x-units per unit of density
    for x0 in (1, 3, 5):
        mu = beta5[0] + beta5[1] * x0
        yy = np.linspace(mu - 3 * sd, mu + 3 * sd, 200)
        w = scale * stats.norm.pdf(yy, mu, sd)
        ax1.fill_betweenx(yy, x0, x0 + w, color="C0", alpha=0.2, lw=0)
        ax1.plot(x0 + w, yy, color="C0", lw=1)
        ax1.plot([x0, x0], [yy[0], yy[-1]], color="C0", lw=0.8)
        ax1.plot(x0, mu, "o", color="C0", ms=6, mec="white", mew=1.0, zorder=7)   # the mean, above its curve (the data dots sit on top of it)
    ax1.plot(xs, beta5[0] + beta5[1] * xs, color="C0", lw=2.2)
    ax1.plot(X5, Y5, "o", color="k", ms=4, mec="white", mew=0.6, zorder=8)    # small, on top of the means
    ax1.plot([0.3, 0.3 + scale * 0.5], [7.6, 7.6], color="k", lw=2)
    label(ax1, (0.3, 7.6), "density 0.5", offset=(0, 4), fontsize=8.5)
    label(ax1, (6.4, 0.2), f"Var = σ̂² = {s2:.3f}\nat every x", offset=(0, 0), ha="right", va="bottom", fontsize=8.5)
    ax1.set_xlim(0, 6.5); ax1.set_ylim(-0.6, 8.5)
    ax1.set_title(f"(a) Gaussian, identity link:\n$\\mu = {beta5[0]:g} + {beta5[1]:g}x$")
    ax1.set_xlabel("$x$"); ax1.set_ylabel("$y$")

    # (b) Bernoulli, logit link
    xs = np.linspace(-3, 3.4, 300)
    scale = 1.3
    ps = []
    for x0 in (-2, 0, 2):
        p = expit(beta_l[0] + beta_l[1] * x0)
        ps.append(p)
        ax2.barh([0, 1], [scale * (1 - p), scale * p], left=x0, height=0.1, color="C1", alpha=0.7, lw=0)
        ax2.plot([x0, x0], [-0.08, 1.08], color="C1", lw=0.8)
        ax2.plot(x0, p, "o", color="C1", ms=6, mec="white", mew=1.0, zorder=7)
    for got, want in zip(ps, (0.17, 0.65, 0.94)):
        check(got, want, 5e-3)
    ax2.plot(xs, expit(beta_l[0] + beta_l[1] * xs), color="C1", lw=2.2)
    ax2.plot(XL, YL, "o", color="k", ms=4, mec="white", mew=0.6, zorder=8)    # same data marker as (a)
    ax2.plot([-2.9, -2.9 + scale * 0.5], [1.15, 1.15], color="k", lw=2)            # low enough for the label to
    label(ax2, (-2.9, 1.15), "probability 0.5", offset=(0, 3), fontsize=8.5)         # clear the top spine
    var_b = [p * (1 - p) for p in ps]
    label(ax2, (-2.9, -0.165), "Var = p(1 − p): " + ", ".join(f"{v:.2f}" for v in var_b), offset=(0, 0),
          va="center", fontsize=8.5)
    ax2.set_xlim(-3, 3.4); ax2.set_ylim(-0.25, 1.3)
    ax2.set_title(f"(b) Bernoulli, logit link:\n$p = \\sigma({beta_l[0]:.3f} + {beta_l[1]:.3f}x)$")
    ax2.set_xlabel("$x$"); ax2.set_ylabel("$y$")

    # (c) Poisson, log link
    xs = np.linspace(0, 8.2, 300)
    scale = 2.4
    mus = []
    for x0 in (2, 4, 6):
        mu = mu_p(x0)
        mus.append(mu)
        k = np.arange(0, 8)
        pmf = stats.poisson.pmf(k, mu)
        ax3.barh(k, scale * pmf, left=x0, height=0.7, color="C2", alpha=0.45, lw=0)
        ax3.plot([x0, x0], [-0.45, k[pmf >= 1e-3].max() + 0.45], color="C2", lw=0.8)   # baseline over the visible bars
        ax3.plot(x0, mu, "o", color="C2", ms=6, mec="white", mew=1.0, zorder=7)
    check(mus[2], 2.72, 5e-3)
    ax3.plot(xs, mu_p(xs), color="C2", lw=2.2)
    ax3.plot([0.2, 0.2 + scale * 0.5], [7.15, 7.15], color="k", lw=2)
    label(ax3, (0.2, 7.15), "probability 0.5", offset=(0, 4), fontsize=8.5)
    label(ax3, (0.2, 6.3), "Var = μ = " + ", ".join(f"{m:.2g}" if m < 0.5 else f"{m:.3g}" for m in mus)
          + f"\n×{rate:.2f} per unit of x", offset=(0, 0), va="center", fontsize=8.5)
    ax3.set_xlim(0, 8.2); ax3.set_ylim(-0.6, 8)
    ax3.set_title(f"(c) Poisson, log link:\n$\\mu = \\exp({c0:g} + {c1:g}x)$")
    ax3.set_xlabel("$x$"); ax3.set_ylabel("$y$ (count)")
    fig.tight_layout()
    return fig


def fig_bias_variance_at_a_point():
    """Section 8: 200 fits at one input split into bias and variance; the grid-averaged terms as stacked bars."""
    sigma2 = 0.3 ** 2
    res = {d: bias_variance(d) for d in (1, 3, 5, 9)}
    for d, (b2_g, v_g, v_tol) in {1: (0.204, 0.023, 5e-4), 3: (0.005, 0.016, 5e-4), 5: (0.001, 0.05, 5e-3)}.items():
        check(res[d][0], b2_g, 5e-4)
        check(res[d][1], v_g, v_tol)
    assert res[9][1] > 5
    totals = {d: res[d][0] + res[d][1] + sigma2 for d in res}
    check(totals[1], 0.32, 5e-3); check(totals[3], 0.11, 5e-3); check(totals[5], 0.14, 5e-3)
    assert totals[9] > 5
    x_grid = res[1][3]
    i0 = 92
    x0 = x_grid[i0]
    f0 = np.sin(2 * np.pi * x0)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 3.7), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    edges = np.arange(-2.5, 2.5001, 0.1)
    counts = {d: np.histogram(res[d][2][:, i0], bins=edges)[0] for d in (1, 9)}
    hscale = 0.2 / max(c.max() for c in counts.values())              # one scale for both strips: x-units per fit

    for ax, d, col, title in [(ax1, 1, "C1", "(a) Degree 1: biased but stable"),
                              (ax2, 9, "C0", "(b) Degree 9: unbiased but unstable")]:
        preds = res[d][2]
        p0 = preds[:, i0]
        mean0, var0 = p0.mean(), p0.var()
        bias0 = mean0 - f0
        ax.plot(x_grid, np.sin(2 * np.pi * x_grid), color="k", ls="--", lw=1.5, zorder=4, label="truth sin(2πx)")
        for r in range(20):
            ax.plot(x_grid, preds[r], color=col, lw=0.8, alpha=0.3, zorder=2,
                    label="20 of the 200 fits" if r == 0 else None)
        ax.plot(x_grid, preds.mean(axis=0), color=col, lw=2.4, zorder=3, label="mean of 200 fits")
        ax.axvline(x0, color=GREY, ls=":", lw=1.2, zorder=1)
        # the strip to the right of x = 1: the 200 predictions at x0 as a sideways histogram
        ax.axvline(1.02, color=GREY, lw=0.8, zorder=1)
        nz = counts[d] > 0                                            # empty bins would only add empty paths
        ax.barh(edges[:-1][nz] + 0.05, hscale * counts[d][nz], left=1.04, height=0.1, color=col, alpha=0.6, lw=0)
        ax.plot([1.03, 1.26], [f0, f0], color="k", ls="--", lw=1.3, zorder=5)
        ax.plot([1.03, 1.26], [mean0, mean0], color=col, lw=2, zorder=5)
        ax.plot([1.28, 1.28], [f0, mean0], color="k", lw=1, zorder=5)
        for yv in (f0, mean0):
            ax.plot([1.27, 1.29], [yv, yv], color="k", lw=1, zorder=5)
        label(ax, (1.3, (mean0 + f0) / 2), minus(f"bias\n{bias0:.2f}"), offset=(0, 0), va="center", fontsize=8.5)
        assert abs(bias0) < 1                                         # the bracket and its label stay in the strip
        boxed(ax, (1.04, 2.4), f"200 fits at\nx = {x0:.2f}:\nvar {var0:.3f}" if var0 < 0.1 else
              f"200 fits at\nx = {x0:.2f}:\nvar {var0:.2f}", ha="left", va="top", fontsize=8.5)
        ax.set_xlim(0, 1.56); ax.set_ylim(-2.5, 2.5)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(title)
        ax.set_xlabel("$x$"); ax.set_ylabel("prediction")
        if d == 1:
            check(bias0, -0.34, 5e-3); check(var0, 0.037, 5e-4)
            ax.legend(loc="lower left", fontsize=8)
        else:
            check(bias0, -0.05, 5e-3); check(var0, 1.94, 5e-3)
            off = int(np.sum(np.abs(p0) > 2.5))
            assert off == 3
            # the caption's account of the strip: the 197 in range, and the one far-off fit that dominates var0
            p_in = p0[np.abs(p0) <= 2.5]
            check(p_in.size, 197, 0); check(p_in.min(), -1.97, 5e-3); check(p_in.max(), 1.20, 5e-3)
            check(p_in.var(), 0.145, 5e-4); check(p_in.var() / res[1][2][:, i0].var(), 4, 0.1)
            check(p0.min(), -17.1, 5e-2); check((p0.min() - mean0) ** 2 / len(p0), 1.37, 5e-3)
            # anchored at the right spine, so the card stays clear of the lowest in-range bars at x = 1.04
            boxed(ax, (1.545, -2.42), minus(f"{off} of 200\noff scale,\nlowest {p0.min():.1f}"), color=GREY_TEXT,
                  ha="right", va="bottom", fontsize=8.5)

    # (c) the grid-averaged decomposition as stacked bars
    degs = [1, 3, 5, 9]
    pos = np.arange(len(degs))
    top = 0.45
    b2 = np.array([res[d][0] for d in degs]); vv = np.array([res[d][1] for d in degs])
    ax3.bar(pos, sigma2, width=0.62, color=tint(GREY, 0.5), hatch=".", ec="0.45", lw=0, label=f"noise σ² ({sigma2:g})")
    ax3.bar(pos, b2, bottom=sigma2, width=0.62, color=tint("C1", 0.7), hatch="//", ec="C1", lw=0, label="bias²")
    ax3.bar(pos, np.minimum(vv, top - sigma2 - b2), bottom=sigma2 + b2, width=0.62, color="C0", alpha=0.75, lw=0,
            label="variance")
    for k, d in enumerate(degs):
        tot = totals[d]
        if tot < top:
            label(ax3, (k, tot), f"{tot:.2f}", offset=(0, 2), ha="center", fontsize=9)
        else:
            for dy in (0.0, 0.012):
                ax3.plot([k - 0.36, k + 0.36], [top - 0.03 + dy, top - 0.018 + dy], color="k", lw=1, clip_on=False)
            label(ax3, (k, top - 0.04), f"{tot:.2f}", offset=(0, -2), ha="center", va="top", fontsize=9, color="white")
    ax3.axhline(sigma2, color="k", ls="--", lw=0.9)
    ax3.set_xticks(pos); ax3.set_xticklabels([str(d) for d in degs])
    ax3.set_xlim(-0.5, 3.5); ax3.set_ylim(0, top)
    ax3.grid(axis="x", visible=False)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.455, 0.99), fontsize=8, handlelength=1.3)
    ax3.set_title("(c) Averaged over x:\nnoise + bias² + variance")
    ax3.set_xlabel("polynomial degree"); ax3.set_ylabel("expected squared error")
    fig.tight_layout()
    return fig


def fig_loo_leverage():
    """Section 9: dropping a point and refitting; each residual inflated by 1 / (1 - h_ii)."""
    beta, h, e = ols_line(X5, Y5)
    for got, want in zip(h, (0.6, 0.3, 0.2, 0.3, 0.6)):
        check(got, want, 1e-12)
    for got, want in zip(e, (-0.2, -0.1, 1.0, -0.9, 0.2)):
        check(got, want, 1e-12)
    loo = e / (1 - h)
    for got, want in zip(loo, (-0.5, -0.143, 1.25, -1.286, 0.5)):
        check(got, want, 5e-4)
    cv = check(np.mean(loo ** 2), 0.747, 5e-4)
    mse = check(np.mean(e ** 2), 0.38, 1e-12)
    refits = {}
    for i in range(5):                                               # brute force: refit without point i
        keep = np.arange(5) != i
        b_i = ols_line(X5[keep], Y5[keep])[0]
        refits[i] = b_i
        assert np.isclose(Y5[i] - (b_i[0] + b_i[1] * X5[i]), loo[i])
    check(refits[0][0], 1.7, 1e-12); check(refits[0][1], 0.8, 1e-12)
    check(refits[2][0], 1.05, 1e-12); check(refits[2][1], 0.9, 1e-12)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))

    # (a) two of the five refits
    xs = np.array([0.5, 5.5])
    ax1.plot(xs, beta[0] + beta[1] * xs, color="k", lw=1.5, label=f"all five: {beta[0]:g} + {beta[1]:g}x")
    for i, col, ls_ in [(0, "C0", "--"), (2, "C1", "-.")]:
        b_i = refits[i]
        ax1.plot(xs, b_i[0] + b_i[1] * xs, color=col, lw=1.6, ls=ls_, label=f"without point {i + 1}: {b_i[0]:g} + {b_i[1]:g}x")
        pred = b_i[0] + b_i[1] * X5[i]
        ax1.plot([X5[i], X5[i]], [Y5[i], pred], color=col, lw=5, alpha=0.35, solid_capstyle="butt", zorder=2)
        ax1.plot(X5[i], pred, "o", mfc="white", mec=col, mew=1.6, ms=7, zorder=5)
        ax1.plot(X5[i], Y5[i], "o", mfc="none", mec=col, mew=1.6, ms=12, zorder=5)
    ax1.plot(X5, Y5, "o", color="k", ms=6, zorder=6)
    fmt = lambda i: minus(f"{loo[i]:.3g} = {e[i]:.1f}/(1 - {h[i]:.1f})")                  # noqa: E731
    label(ax1, (1.15, 1.75), fmt(0), color="C0", offset=(0, 0), va="center", fontsize=9)
    boxed(ax1, (3.0, (Y5[2] + refits[2] @ [1, X5[2]]) / 2), fmt(2), color=DARK_ORANGE, offset=(-10, 0), ha="right",
          fontsize=9)
    ax1.set_xlim(0.5, 5.5); ax1.set_ylim(1.5, 6.5)
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.set_title("(a) Leave a point out, refit, predict it")
    ax1.set_xlabel("$x$"); ax1.set_ylabel("$y$")

    # (b) training residuals against leave-one-out residuals
    i = np.arange(1, 6)
    ax2.bar(i - 0.19, e, width=0.36, color=tint(GREY, 0.45), hatch="//", ec="0.45", lw=0, label="training residual $e_i$")
    ax2.bar(i + 0.19, loo, width=0.36, color="C0", alpha=0.8, lw=0, label=r"leave-one-out $e_i/(1 - h_{ii})$")
    ax2.axhline(0, color="k", lw=0.9)
    ax2.set_xticks(i)
    ax2.set_xticklabels([f"{k}\nh = {hh:.1f}\n×{1 / (1 - hh):.2f}" for k, hh in zip(i, h)], fontsize=9)
    boxed(ax2, (5.45, 1.6), f"mean square {mse:.2f} → {cv:.3f}\n(training → CV$_{{\\mathrm{{LOO}}}}$)", ha="right",
          va="top", fontsize=9)
    ax2.set_xlim(0.45, 5.55); ax2.set_ylim(-1.5, 1.75)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.set_title(r"(b) Each residual inflated by $1/(1 - h_{ii})$")
    ax2.set_xlabel("observation $i$ ($x = i$), leverage and inflation factor"); ax2.set_ylabel("residual")
    fig.tight_layout()
    return fig


def fig_nested_cv():
    """Section 9: which rows each fit sees in 5-fold CV, and nested CV's inner loop on one outer training part."""
    k_out, k_in, n_lam = 5, 5, 50
    fits_single = k_in * n_lam + 1
    fits_nested = k_out * fits_single
    assert (fits_single, fits_nested) == (251, 1255)
    roles = {"train": dict(fc=tint("C0", 0.18), ec="C0", hatch=None),
             "val": dict(fc=tint("C1", 0.35), ec="C1", hatch="///"),
             "test": dict(fc=tint("C3", 0.30), ec="C3", hatch="xx")}

    def block(ax, x, y, w, h, role, lw=0.8):
        st = roles[role]
        ax.add_patch(Rectangle((x, y), w, h, fc=st["fc"], ec=st["ec"], hatch=st["hatch"], lw=lw, zorder=2))

    sub = lambda n: str(n).translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))  # noqa: E731

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={"width_ratios": [1, 1.55]})

    # (a) plain 5-fold CV
    w, h, gap = 1.0, 0.72, 0.08
    for r in range(k_out):
        y = (k_out - 1 - r) * 0.95
        for k in range(k_out):
            block(ax1, k * (w + gap), y, w, h, "val" if k == r else "train")
        ax1.text(-0.15, y + h / 2, f"fit {r + 1}", ha="right", va="center", fontsize=9.5)
        ax1.text(k_out * (w + gap) + 0.07, y + h / 2, f"MSE{sub(r + 1)}", ha="left", va="center", fontsize=9.5)
    diagram(ax1, (-1.15, 6.55), (-0.3, 4.75), f"(a) {k_out}-fold CV: every block\nis validated once",
            f"CV{sub(k_out)} = mean of MSE{sub(1)} … MSE{sub(k_out)};\nscaler and model fitted on the\n"
            "training blocks only")
    ax1.set_anchor("N")

    # (b) nested CV: the outer grid, and the inner split of one outer training part
    w, h, gap, dy = 1.0, 0.36, 0.08, 0.46
    top0 = 3.35                                          # bottom edge of the last outer row
    for r in range(k_out):
        y = top0 + (k_out - 1 - r) * dy
        for k in range(k_out):
            block(ax2, k * (w + gap), y, w, h, "test" if k == r else "train")
        ax2.text(-0.15, y + h / 2, f"outer {r + 1}", ha="right", va="center", fontsize=9)
        ax2.text(k_out * (w + gap) + 0.07, y + h / 2, f"S{sub(r + 1)}", ha="left", va="center", fontsize=9.5)
    zoom = k_out - 1                                     # zoom into the last outer fold: its test block is on the right
    span = (k_out - 1) * (w + gap) - gap                 # the four outer training blocks ...
    ax2.add_patch(Rectangle((-0.04, top0 - 0.04), span + 0.08, h + 0.08, fc="none", ec="k", lw=1.4, zorder=3))
    flare, in_top = 0.3, 2.6                             # ... re-cut into five new folds, drawn a little wider
    x_lo, x_hi = -flare, span + flare
    ax2.add_patch(Polygon([(-0.04, top0 - 0.04), (span + 0.04, top0 - 0.04), (x_hi, in_top + 0.04),
                           (x_lo, in_top + 0.04)], closed=True, fc=GREY, alpha=0.12, lw=0, zorder=1))
    for x_from, x_to in [(-0.04, x_lo), (span + 0.04, x_hi)]:
        ax2.plot([x_from, x_to], [top0 - 0.04, in_top + 0.04], color=GREY, lw=1, zorder=1)
    gi, hi, dyi = 0.05, 0.27, 0.34
    wi = (x_hi - x_lo - (k_in - 1) * gi) / k_in
    for r in range(k_in):
        y = in_top - hi - r * dyi
        for k in range(k_in):
            block(ax2, x_lo + k * (wi + gi), y, wi, hi, "val" if k == r else "train", lw=0.6)
    in_bottom = in_top - hi - (k_in - 1) * dyi
    ax2.text(span / 2, in_bottom - 0.12,
             f"inner {k_in}-fold CV for each of {n_lam} λ\n→ λ*{sub(zoom + 1)} ({k_in * n_lam} fits)",
             ha="center", va="top", fontsize=9)
    bx, by, bw, bh = x_hi + 0.4, 0.95, 2.0, 0.85
    ax2.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.05", fc="white", ec="k", lw=1.2, zorder=3))
    ax2.text(bx + bw / 2, by + bh / 2, f"refit on all {k_out - 1} blocks\nwith λ*{sub(zoom + 1)} (1 fit)", ha="center",
             va="center", fontsize=9, zorder=4)
    ax2.annotate("", xy=(bx - 0.05, by + bh / 2), xytext=(x_hi + 0.05, by + bh / 2),
                 arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2, shrinkA=0, shrinkB=0))
    test_x = zoom * (w + gap) + w / 2
    ax2.annotate("", xy=(test_x, top0 - 0.02), xytext=(bx + bw * 0.5, by + bh + 0.07),
                 arrowprops=dict(arrowstyle="-|>", color="C3", lw=1.4, shrinkA=0, shrinkB=0))
    ax2.text(bx + bw * 0.6, 2.5, f"score once\n→ S{sub(zoom + 1)}", ha="left", va="center", fontsize=9, color="C3")
    diagram(ax2, (-1.25, 7.55), (0.25, top0 + (k_out - 1) * dy + h + 0.1), "(b) Nested CV: tune inside, score outside",
            f"report the mean of S{sub(1)} … S{sub(k_out)}:  {k_out} × ({k_in} × {n_lam} + 1) = {fits_nested:,} fits")
    ax2.set_anchor("N")
    handles = [Patch(fc=roles[k]["fc"], ec=roles[k]["ec"], hatch=roles[k]["hatch"], lw=0.8, label=t)
               for k, t in [("train", "training rows"), ("val", "validation fold (choose λ)"),
                            ("test", "outer test fold (score only)")]]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


FIGURES = {
    "ridge-svd-filter": fig_ridge_svd_filter,
    "lasso-vs-ridge-geometry": fig_lasso_vs_ridge_geometry,
    "soft-threshold": fig_soft_threshold,
    "logistic-separable": fig_logistic_separable,
    "glm-families": fig_glm_families,
    "bias-variance-at-a-point": fig_bias_variance_at_a_point,
    "loo-leverage": fig_loo_leverage,
    "nested-cv": fig_nested_cv,
}


def main():
    ap = argparse.ArgumentParser(description="Draw the Module 13 concept-guide figures.")
    ap.add_argument("names", nargs="*", help=f"figures to draw (default: all of {', '.join(FIGURES)})")
    ap.add_argument("--preview", metavar="DIR", help="also write PNG previews to DIR")
    args = ap.parse_args()
    unknown = [n for n in args.names if n not in FIGURES]
    if unknown:
        ap.error(f"unknown figure(s): {', '.join(unknown)}")
    for name in args.names or FIGURES:
        path = save(FIGURES[name](), FIG_DIR / f"{name}.svg", preview_dir=args.preview)
        print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
