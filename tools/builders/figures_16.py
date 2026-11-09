"""Figures for the Module 16 concept guide — Neural Networks from Scratch.

Writes SVG files into part-6-deep-learning-and-modern-ai/16-neural-networks-from-scratch/figures/,
where README.md embeds them. Every number drawn is a worked-example number from
the guide, recomputed here and checked against the value the guide prints, so
picture and text agree exactly. Only one thing is random, with a fixed seed: the
simulated activations in variance-propagation, from the same ten-layer, width-256
ReLU network as the lesson notebook (np.random.default_rng(0)). The dropout
averages are exact enumerations of all 16 masks, not simulations.

    python tools/builders/figures_16.py                     # (re)write every figure
    python tools/builders/figures_16.py sigmoid-chain       # only the named figure(s)
    python tools/builders/figures_16.py --preview DIR       # also write PNG previews to DIR
"""
import argparse
import itertools
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repo root (tools/builders/ -> repo)
sys.path.insert(0, str(ROOT / "tools"))
from figbuild import plt, arrow, save, label, right_angle, GREY  # noqa: E402,F401

import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy import integrate, stats  # noqa: E402
from scipy.optimize import brentq, minimize_scalar  # noqa: E402
from scipy.special import expit  # noqa: E402

FIG_DIR = ROOT / "part-6-deep-learning-and-modern-ai/16-neural-networks-from-scratch/figures"

WHITE_BOX = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9)  # lifts text off lines and fills
# Text colours: darker than the C1 / C2 / GREY fills and lines they label, so small text keeps its contrast
GREY_TEXT, DARK_ORANGE, DARK_GREEN = "0.4", "#b35806", "#1e7b1e"
HIGHLIGHT = "#ffe8c2"   # Module 06's tint for highlighted matrix entries
FWD, BWD = "C2", "C3"   # Module 06: forward-pass arrows green and solid, backward-pass arrows red and dashed
# The "f > 0.5" / "expected value" region: a light fill plus hatching, so it survives the inverted dark PDF
REGION = dict(fc=to_rgba("C0", 0.10), ec=to_rgba("C0", 0.45), hatch="//", lw=0)


def check(value, guide, tol):
    """Return `value` after confirming that it matches the number the guide prints (to `tol`)."""
    if abs(float(value) - guide) > tol:
        raise AssertionError(f"recomputed {float(value)!r}, but the guide prints {guide}")
    return value


def boxed(ax, xy, text, color="k", offset=(0, 0), fontsize=9.5, ha="center", va="center", **kw):
    """Like figbuild.label, but on a translucent white card so it stays readable over fills and lines."""
    ax.annotate(text, xy, textcoords="offset points", xytext=offset, color=color, fontsize=fontsize,
                ha=ha, va=va, bbox=WHITE_BOX, zorder=6, **kw)


def num(v):
    """A worked-example number as compact text: no '-0', no trailing zeros."""
    v = float(v)
    return f"{0.0 if v == 0 else v:g}"


def sci(v, digits=1):
    """Mathtext for a number in scientific notation, e.g. 3.5 x 10^-7."""
    e = int(np.floor(np.log10(abs(v))))
    return rf"{v / 10 ** e:.{digits}f} \times 10^{{{e}}}"


def relu(z):
    return np.maximum(z, 0.0)


def diagram(ax, xlim, ylim, title, xlabel, ylabel=None):
    """A diagram panel: equal aspect, no ticks, no frame, no grid; title and axis labels carry the words."""
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)


def matrix(ax, x0, top, M, name=None, shape=None, cw=0.72, ch=0.5, fontsize=9, tint=(), outline=(),
           fills=None, hatches=None, name_size=9.5, text_color="k", lw=0.8):
    """Draw M as a grid of cells with its entries printed; its top-left corner is (x0, top).

    `name` is written above the grid and `shape` below it; cells listed in `tint` get the highlight tint,
    cells in `outline` a red frame; `fills` / `hatches` map cells to their own face colour / hatch.
    Returns the grid's (left, bottom, right, top).
    """
    M = np.atleast_2d(M)
    r, c = M.shape
    for i in range(r):
        for j in range(c):
            fc = (fills or {}).get((i, j), HIGHLIGHT if (i, j) in tint else "white")
            ax.add_patch(Rectangle((x0 + j * cw, top - (i + 1) * ch), cw, ch, fc=fc, ec=GREY, lw=lw, zorder=2,
                                   hatch=(hatches or {}).get((i, j))))
            ax.text(x0 + (j + 0.5) * cw, top - (i + 0.5) * ch, f"${num(M[i, j])}$", ha="center", va="center",
                    fontsize=fontsize, color=text_color, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.15", fc=fc, ec="none") if hatches and (i, j) in hatches else None)
    for (i, j) in outline:
        ax.add_patch(Rectangle((x0 + j * cw, top - (i + 1) * ch), cw, ch, fc="none", ec=BWD, lw=2.2, zorder=5))
    if name:
        ax.text(x0 + c * cw / 2, top + 0.1, name, ha="center", va="bottom", fontsize=name_size)
    if shape:
        ax.text(x0 + c * cw / 2, top - r * ch - 0.1, shape, ha="center", va="top", fontsize=8.5, color=GREY_TEXT)
    return x0, top - r * ch, x0 + c * cw, top


def flow(ax, x0, x1, y, color, backward=False, text=None, text_below=None, fontsize=9):
    """A horizontal arrow from x0 to x1 at height y: solid for the forward pass, dashed for the backward pass."""
    ax.annotate("", xy=(x1, y), xytext=(x0, y), zorder=3,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, ls="--" if backward else "-",
                                shrinkA=0, shrinkB=0, mutation_scale=13))
    if text:
        ax.text((x0 + x1) / 2, y + 0.1, text, ha="center", va="bottom", fontsize=fontsize, color="k")
    if text_below:
        ax.text((x0 + x1) / 2, y - 0.1, text_below, ha="center", va="top", fontsize=fontsize, color="k")


# ============================================================================
# FIGURES (one function per file; each returns the matplotlib Figure)
# ============================================================================
def fig_xor_hidden_space():
    """Section 1: the XOR points in input space, folded onto one bent line in hidden space, and the output tent."""
    X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]]); target = np.array([0, 1, 1, 0])
    W1 = np.array([[1., 1.], [1., 1.]]); b1 = np.array([0., -1.]); W2 = np.array([1., -2.]); b2 = 0.0
    Z1 = X @ W1 + b1; A1 = relu(Z1); out = A1 @ W2 + b2
    assert np.array_equal(Z1, [[0, -1], [1, 0], [1, 0], [2, 1]]) and np.array_equal(A1, [[0, 0], [1, 0], [1, 0], [2, 1]])
    assert np.array_equal(out, target)                                  # the table's last column: 0, 1, 1, 0
    margin = A1 @ np.array([1., -2.]) - 0.5                             # the guide's line a1 - 2 a2 = 0.5
    assert np.array_equal(margin, [-0.5, 0.5, 0.5, -0.5])               # it separates the hidden points
    assert W1.size + b1.size + W2.size + 1 == 9                         # "The network has 9 parameters"

    def tent(s):                                                        # f(x) depends on x only through s = x1 + x2
        return relu(s) - 2 * relu(s - 1)
    ss = np.linspace(-1, 3, 4001)
    on = ss[tent(ss) > 0.5]
    assert abs(on.min() - 0.5) < 2e-3 and abs(on.max() - 1.5) < 2e-3   # f > 0.5 exactly on the band 0.5 < s < 1.5
    assert np.allclose(tent(np.array([-0.5, 0, 0.5, 1, 1.5, 2, 2.5])), [0, 0, 0.5, 1, 0.5, 0, -0.5])

    one = dict(marker="s", ms=8, mfc="C0", mec="C0", ls="none")                  # XOR = 1
    zero = dict(marker="o", ms=9, mfc="white", mec="C1", mew=2, ls="none")        # XOR = 0
    unit1 = dict(color="0.3", ls="--", lw=1.3)                          # unit 1 switches on at s = 0
    unit2 = dict(color="0.3", ls="-.", lw=1.3)                          # unit 2 switches on at s = 1
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 4.0), gridspec_kw={"width_ratios": [1, 1.1, 1.05]})

    # (a) input space: two parallel switching lines and the band where f > 0.5
    xs = np.array([-0.6, 2.1])
    ax1.fill_between(xs, 0.5 - xs, 1.5 - xs, **REGION)
    ax1.plot(xs, -xs, **unit1)
    ax1.plot(xs, 1 - xs, **unit2)
    ax1.plot(*X[target == 1].T, zorder=5, **one); ax1.plot(*X[target == 0].T, zorder=5, **zero)
    ax1.set_xlim(-0.6, 2.1); ax1.set_ylim(-0.6, 2.1); ax1.set_aspect("equal")
    ax1.set_title("(a) Input space: two parallel\nswitching lines", fontsize=10)
    ax1.set_xlabel("$x_1$"); ax1.set_ylabel("$x_2$")

    # (b) hidden space: the whole plane folds onto a bent line, and one straight line separates the points
    bent = np.array([[0., 0.], [1., 0.], [3., 2.]])                      # s <= 0 -> origin; (s, 0); then (s, s - 1)
    ax2.plot(*bent.T, color=GREY, lw=7, alpha=0.35, solid_capstyle="round", solid_joinstyle="round", zorder=1)
    ax2.fill([-0.3, 2.6, 2.6], [-0.4, 1.05, -0.4], **REGION)              # a1 - 2 a2 > 0.5
    ax2.plot([-0.3, 2.6], [-0.4, 1.05], color="k", lw=1.4)
    nrm = np.array([1., -2.]) / np.sqrt(5)                               # unit normal, towards a1 - 2 a2 > 0.5
    ax2.text(*(np.array([1.95, 0.725]) + 0.15 * nrm), "$a_1 - 2a_2 = 0.5$", rotation=np.degrees(np.arctan(0.5)),
             rotation_mode="anchor", ha="center", va="center", fontsize=8.5,
             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax2.plot(*A1[target == 1].T, zorder=5, **one); ax2.plot(*A1[target == 0].T, zorder=5, **zero)
    boxed(ax2, (0, 0), "$x = (0, 0)$", offset=(0, 9), ha="center", va="bottom", fontsize=8.5)
    boxed(ax2, (1, 0), "$x = (0, 1)$ and $(1, 0)$", offset=(4, -9), ha="center", va="top", fontsize=8.5)
    boxed(ax2, (2, 1), "$x = (1, 1)$", offset=(-8, 6), ha="right", va="bottom", fontsize=8.5)
    ax2.annotate("every input lands\non this bent line", (0.3, 0.03), xytext=(0.42, 0.95), ha="center", va="center",
                 fontsize=8.5, color=GREY_TEXT,
                 arrowprops=dict(arrowstyle="-|>", color=GREY_TEXT, lw=0.9, shrinkA=2, shrinkB=3))
    boxed(ax2, (2.3, 0.08), "$f > 0.5$", color="C0", fontsize=9)
    ax2.set_xlim(-0.4, 2.6); ax2.set_ylim(-0.4, 1.6); ax2.set_aspect("equal")
    ax2.set_title("(b) Hidden space: one straight\nline now separates", fontsize=10)
    ax2.set_xlabel(r"$a_1 = \mathrm{ReLU}(x_1 + x_2)$"); ax2.set_ylabel(r"$a_2 = \mathrm{ReLU}(x_1 + x_2 - 1)$")

    # (c) the output as a function of s = x1 + x2: a tent built from two ReLUs
    s = np.linspace(-0.5, 2.6, 621)
    ax3.axvspan(0.5, 1.5, **REGION)
    ax3.axhline(0.5, color=GREY, ls="--", lw=1.1)
    ax3.plot(s, relu(s), color="C2", ls=":", lw=1.6)
    ax3.plot(s, -2 * relu(s - 1), color="C3", ls=":", lw=1.6)
    ax3.plot(s, tent(s), color="k", lw=2.4)
    boxed(ax3, (1.3, 1.45), r"$\mathrm{ReLU}(s)$", color=DARK_GREEN, fontsize=8.5, ha="right")
    ax3.text(1.45, -0.66, r"$-2\,\mathrm{ReLU}(s - 1)$", color="C3", fontsize=8.5, ha="left", va="center")
    ax3.text(2.55, 0.53, "$f = 0.5$", color=GREY_TEXT, fontsize=8.5, ha="right", va="bottom")
    ax3.plot([1], [1], zorder=5, **one); ax3.plot([0, 2], [0, 0], zorder=5, **zero)
    boxed(ax3, (0, 0), "$(0, 0)$", offset=(0, 9), va="bottom", fontsize=8.5)
    boxed(ax3, (1, 1), "$(0, 1), (1, 0)$", offset=(-8, 4), ha="right", va="bottom", fontsize=8.5)
    boxed(ax3, (2, 0), "$(1, 1)$", offset=(0, 9), va="bottom", fontsize=8.5)
    boxed(ax3, (1.0, 0.2), "$f > 0.5$", color="C0", fontsize=9)
    ax3.set_xlim(-0.5, 2.6); ax3.set_ylim(-0.8, 1.6)
    ax3.set_title("(c) Output: a tent in\n$s = x_1 + x_2$", fontsize=10)
    ax3.set_xlabel("$s = x_1 + x_2$"); ax3.set_ylabel("$f(x)$")
    fig.legend(handles=[Line2D([], [], **one, label="XOR = 1"), Line2D([], [], **zero, label="XOR = 0"),
                        Patch(**REGION, label="$f > 0.5$"),
                        Line2D([], [], **unit1, label="unit 1 switches on: $x_1 + x_2 = 0$"),
                        Line2D([], [], **unit2, label="unit 2 switches on: $x_1 + x_2 = 1$")],
               loc="lower center", ncol=5, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.01),
               handlelength=2.2, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.align_titles()
    return fig


def fig_relu_bumps():
    """Section 1 (universal approximation): two ReLUs make a ramp, two ramps a bump; x^2 from m units; error 1/(4m^2)."""
    delta = 0.2

    def ramp(x, a):
        """The guide's ramp ReLU(x - a) - ReLU(x - a - delta): 0 before a, rising to delta at a + delta, flat after."""
        return relu(x - a) - relu(x - a - delta)
    x = np.linspace(0, 1, 1001)
    r1, r2 = ramp(x, 0.2), ramp(x, 0.6)
    bump = r1 - r2
    assert np.allclose(ramp(np.array([0.1, 0.2, 0.3, 0.4, 0.9]), 0.2), [0, 0, 0.1, delta, delta])
    assert np.allclose(bump[(x >= 0.4) & (x <= 0.6)], delta) and np.allclose(bump[(x <= 0.2) | (x >= 0.8)], 0)

    def network(m):
        """The ReLU network with m hidden units interpolating x^2 at the knots k/m: its coefficients and knots."""
        knots = np.arange(m) / m
        slopes = m * ((np.arange(1, m + 1) / m) ** 2 - knots ** 2)       # slope of each chord of x^2
        return np.diff(np.r_[0.0, slopes]), knots                       # each unit adds the change of slope at its knot

    def f(m, x):
        coef, knots = network(m)
        return sum(c * relu(x - k) for c, k in zip(coef, knots))
    assert np.allclose(network(2)[0], [0.5, 1.0])                      # 0.5 ReLU(x) + ReLU(x - 0.5)
    assert np.allclose(network(8)[0], [0.125] + [0.25] * 7)
    fine = np.linspace(0, 1, 200_001)                                   # contains every midpoint (k + 1/2)/m below
    err = {m: np.max(np.abs(f(m, fine) - fine ** 2)) for m in (2, 8, 50)}
    for m, guide in [(2, 0.0625), (8, 0.0039), (50, 1e-4)]:
        check(err[m], guide, 5e-5 if m < 50 else 5e-7)
        check(err[m], 1 / (4 * m ** 2), 1e-12)                          # the error is exactly 1/(4 m^2)
    assert np.isclose(f(2, 0.25), 0.125) and np.isclose(f(2, 0.75), 0.625)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 3.5))

    # (a) ramp and bump
    ax1.fill_between(x, 0, bump, fc=to_rgba("C2", 0.25), ec=to_rgba("C2", 0.7), hatch="\\\\", lw=0)
    ax1.plot(x, relu(x - 0.2), color=GREY, lw=1)
    ax1.plot(x, relu(x - 0.4), color=GREY, lw=1, ls="--")
    ax1.plot(x, r1, color="C0", lw=2.2)
    ax1.plot(x, r2, color="C1", lw=1.8, ls="--")
    ax1.text(0.57, 0.40, r"$\mathrm{ReLU}(x - 0.2)$", color=GREY_TEXT, fontsize=8, ha="right", va="center")
    ax1.text(0.69, 0.26, r"$\mathrm{ReLU}(x - 0.4)$", color=GREY_TEXT, fontsize=8, ha="left", va="center")
    ax1.text(0.02, 0.37, "ramp $r_1$ = their\ndifference: rises by\n" r"$\delta = 0.2$, then flat", color="C0",
             fontsize=8, ha="left", va="top")
    ax1.text(0.985, 0.1, "shifted\nramp $r_2$", color=DARK_ORANGE, fontsize=8, ha="right", va="center")
    boxed(ax1, (0.5, 0.08), "bump $r_1 - r_2$", color=DARK_GREEN, fontsize=8.5)
    ax1.set_xlim(0, 1); ax1.set_ylim(-0.03, 0.45)
    ax1.set_title("(a) Two ReLUs make a ramp,\ntwo ramps a bump", fontsize=10)
    ax1.set_xlabel("$x$"); ax1.set_ylabel("output")

    # (b) x^2 from 2 and from 8 hidden units
    ax2.plot(x, x ** 2, color="k", lw=2.5, label="$g(x) = x^2$")
    ax2.plot(x, f(2, x), color="C0", lw=1.8, label=r"$m = 2$: $0.5\,\mathrm{ReLU}(x) + \mathrm{ReLU}(x - 0.5)$")
    ax2.plot([0, 0.5, 1], [0, 0.25, 1], "o", color="C0", ms=5, zorder=4)
    ax2.plot(x, f(8, x), color="C1", lw=1.5, ls="--", label="$m = 8$: maximum error 0.0039")
    k8 = np.arange(9) / 8
    ax2.plot(k8, k8 ** 2, "o", color="C1", ms=3, zorder=4)
    for xm in (0.25, 0.75):
        ax2.plot([xm, xm], [xm ** 2, f(2, xm)], color="C3", lw=2.2, solid_capstyle="butt", zorder=5)
    ax2.annotate(f"maximum error\n{err[2]:g} at the midpoints", (0.25, 0.11), xytext=(0.03, 0.55), fontsize=8.5,
                 color="C3", ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color="C3", lw=0.8, shrinkA=2, shrinkB=2))
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1.05)
    ax2.legend(loc="upper left", fontsize=7.5, framealpha=0.95, handlelength=1.6)
    ax2.set_title("(b) $x^2$ from 2 and from 8\nhidden units", fontsize=10)
    ax2.set_xlabel("$x$"); ax2.set_ylabel("$y$")

    # (c) the error falls like 1/(4 m^2)
    ms = np.logspace(0, 2, 200)
    ax3.loglog(ms, 1 / (4 * ms ** 2), color="C0", lw=2, label=r"$1/(4m^2)$: slope $-2$")
    for m, off, ha in [(2, (6, 2), "left"), (8, (6, 2), "left"), (50, (-6, -4), "right")]:
        ax3.plot(m, err[m], "o", color="C3", ms=6, zorder=4)
        txt = f"$m = {m}$: {err[m]:.4f}" if m < 50 else f"$m = {m}$: $10^{{-4}}$"
        label(ax3, (m, err[m]), txt, offset=off, ha=ha, va="bottom" if m < 50 else "top", fontsize=8.5)
    ax3.set_xlim(1, 100); ax3.set_ylim(1e-5, 0.5)
    ax3.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
    ax3.set_title("(c) The maximum error\nfalls like $1/(4m^2)$", fontsize=10)
    ax3.set_xlabel("hidden units $m$"); ax3.set_ylabel(r"max $|f(x) - x^2|$ on $[0, 1]$")
    fig.tight_layout()
    fig.align_titles()
    return fig


def fig_batch_backprop():
    """Sections 3 and 5: the two-example worked example, one row per example, forwards and then backwards."""
    X = np.array([[1., 2., 0.], [0., 1., -1.]]); W1 = np.array([[0.5, -1.], [1., 0.5], [0., 2.]])
    b1 = np.array([0.1, 0.2]); W2 = np.array([[1.], [-1.]]); b2 = 0.5; y = np.array([[3.], [1.]]); n = 2
    Z1 = X @ W1 + b1; A1 = relu(Z1); Z2 = A1 @ W2 + b2
    L = np.sum((Z2 - y) ** 2) / (2 * n)
    G2 = (Z2 - y) / n; dW2 = A1.T @ G2; db2 = G2.sum(axis=0)
    dA1 = G2 @ W2.T; mask = (Z1 > 0).astype(float); G1 = dA1 * mask
    dW1 = X.T @ G1; db1 = G1.sum(axis=0)
    assert np.allclose(X @ W1, [[2.5, 0], [1, -1.5]]) and np.allclose(Z1, [[2.6, 0.2], [1.1, -1.3]])
    assert np.allclose(A1, [[2.6, 0.2], [1.1, 0]]) and np.allclose(Z2, [[2.9], [1.6]])
    check(L, 0.0925, 1e-12)
    assert np.allclose(G2, [[-0.05], [0.3]]) and np.allclose(dW2, [[0.2], [-0.01]]) and np.isclose(db2[0], 0.25)
    assert np.allclose(dA1, [[-0.05, 0.05], [0.3, -0.3]]) and np.array_equal(mask, [[1, 1], [1, 0]])
    assert np.allclose(G1, [[-0.05, 0.05], [0.3, 0]]) and np.allclose(db1, [0.25, 0.05])
    assert np.allclose(dW1, [[-0.05, 0.05], [0.2, 0.1], [-0.3, 0]])
    assert np.isclose(X[1, 2] * G1[1, 0], dW1[2, 0])                   # the hand check: (-1)(0.3) = -0.3
    assert X[0, 2] == 0 and G1[1, 1] == 0 and dW1[2, 1] == 0           # dW1[3,2] = 0: x_13 = 0 and the masked cell
    assert 2 * 2 * 3 * 2 + 2 * 2 * 2 * 1 == 32                         # the FLOP count of Section 3

    cw, ch = 0.74, 0.5                                                  # an activation cell: wide enough for "-0.05"
    small = dict(cw=0.5, ch=0.36, fontsize=8, name_size=9)              # parameters and the mask: smaller cells
    yc = 0.0                                                            # the arrows run through the middle of the rows
    top = yc + ch                                                       # two rows of examples: top edge
    xlim, ylim_a, ylim_b = (-0.95, 16.0), (-1.55, 2.4), (-1.7, 1.85)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.4),
                                   gridspec_kw={"height_ratios": [ylim_a[1] - ylim_a[0], ylim_b[1] - ylim_b[0]]})

    def rows(ax, x0):
        for i, txt in enumerate(["ex. 1", "ex. 2"]):
            ax.text(x0 - 0.12, top - (i + 0.5) * ch, txt, ha="right", va="center", fontsize=8.5, color=GREY_TEXT)

    def swatch(ax, x, y, text):
        """A highlight-tinted square followed by `text`: says what the tinted cells are, without leader lines."""
        ax.add_patch(Rectangle((x, y - 0.13), 0.36, 0.26, fc=HIGHLIGHT, ec=GREY, lw=0.8))
        ax.text(x + 0.48, y, text, ha="left", va="center", fontsize=8.5, color="0.2")

    # (a) forward
    rows(ax1, 0.0)
    matrix(ax1, 0.0, top, X, name="$X$", shape=r"$2 \times 3$", cw=cw, ch=ch, outline=[(1, 2)])
    flow(ax1, 2.36, 4.72, yc, FWD, text_below=r"$X W_1 + b_1$")
    matrix(ax1, 3.04, 1.95, W1, name="$W_1$", **small)
    ax1.text(3.54, 0.18, r"$b_1 = (0.1, 0.2)$", ha="center", va="bottom", fontsize=8.5)
    matrix(ax1, 4.86, top, Z1, name="$Z_1$", shape=r"$2 \times 2$", cw=cw, ch=ch, tint=[(1, 1)])
    flow(ax1, 6.48, 7.68, yc, FWD, text="ReLU")
    matrix(ax1, 7.82, top, A1, name="$A_1$", shape=r"$2 \times 2$", cw=cw, ch=ch, tint=[(1, 1)])
    flow(ax1, 9.44, 11.5, yc, FWD, text_below=r"$A_1 W_2 + b_2$")
    matrix(ax1, 10.22, 1.23, W2, name="$W_2$", **small)
    ax1.text(10.47, 0.18, r"$b_2 = 0.5$", ha="center", va="bottom", fontsize=8.5)
    matrix(ax1, 11.64, top, Z2, name="$Z_2$", shape=r"$2 \times 1$", cw=cw, ch=ch)
    flow(ax1, 12.52, 13.3, yc, FWD)
    ax1.text(13.42, yc, r"$y = (3, 1)$" "\n" rf"$\mathcal{{L}} = \frac{{1}}{{4}}(0.1^2 + 0.6^2)$" "\n"
             rf"$= {num(L)}$", ha="left", va="center", fontsize=9)
    swatch(ax1, 4.86, -1.2, "unit 2 is off for example 2 (and on for example 1)")
    diagram(ax1, xlim, ylim_a,
            "(a) Forward pass (Section 3): the batch is pushed through as a matrix, one row per example",
            r"shapes $(2 \times 3)(3 \times 2) \to (2 \times 2) \to (2 \times 2)(2 \times 1) \to (2 \times 1)$; "
            "the bias is added to every row")

    # (b) backward
    rows(ax2, 0.0)
    matrix(ax2, 0.0, top, G2, name=r"$G_2 = (Z_2 - y)/n$", shape=r"$2 \times 1$", cw=cw, ch=ch)
    flow(ax2, 0.88, 3.0, yc, BWD, backward=True, text=r"$G_2 W_2^\top$")
    matrix(ax2, 3.14, top, dA1, name=r"$\partial\mathcal{L}/\partial A_1$", shape=r"$2 \times 2$", cw=cw, ch=ch,
           tint=[(1, 1)])
    flow(ax2, 4.76, 7.12, yc, BWD, backward=True, text_below=r"$\odot$ ReLU mask")
    matrix(ax2, 5.44, 1.23, mask, name=r"mask $\mathbb{1}[Z_1 > 0]$", **small, tint=[(1, 1)])
    matrix(ax2, 7.26, top, G1, name="$G_1$", shape=r"$2 \times 2$", cw=cw, ch=ch, tint=[(1, 1)], outline=[(1, 0)])
    flow(ax2, 8.88, 10.6, yc, BWD, backward=True, text=r"$X^\top G_1$")
    matrix(ax2, 10.74, top + 0.25, dW1, name=r"$\partial\mathcal{L}/\partial W_1$",
           shape=r"$3 \times 2$, the shape of $W_1$", cw=cw, ch=ch, tint=[(2, 1)], outline=[(2, 0)])
    ax2.text(12.5, 1.1, r"$\partial\mathcal{L}/\partial W_2 = A_1^\top G_2 = (0.2,\ {-0.01})^\top$" "\n"
             r"$\partial\mathcal{L}/\partial b_2$ = sum of the rows of $G_2$ = 0.25" "\n"
             r"$\partial\mathcal{L}/\partial b_1$ = sum of the rows of $G_1$ = (0.25, 0.05)",
             ha="left", va="top", fontsize=8.5, linespacing=1.6)
    ax2.text(12.5, -0.45, "red frames, the hand check:\n" r"$x_{2,3}\, G_{1,[2,1]} = (-1)(0.3) = -0.3$",
             ha="left", va="center", fontsize=9.5, color=BWD, linespacing=1.4)
    swatch(ax2, 0.0, -1.42, r"example 2, unit 2 is inactive: the mask zeroes its gradient, and with $x_{1,3} = 0$ "
           r"that makes $\partial\mathcal{L}/\partial W_{1,[3,2]} = 0$")
    diagram(ax2, xlim, ylim_b,
            "(b) Backward pass (Section 5): the same rows, from the loss back to the weights",
            "every gradient has the shape of what it is the gradient of; a bias gradient sums its rows")
    fig.tight_layout()
    return fig


def fig_variance_propagation():
    """Section 6: a ReLU halves the second moment (He's factor 2); the per-layer factor n_in sigma_w^2 / 2 compounds."""
    phi = stats.norm.pdf
    m2_z = integrate.quad(lambda z: z * z * phi(z), -np.inf, np.inf)[0]
    m2_relu = integrate.quad(lambda z: z * z * phi(z), 0, np.inf)[0]       # E[ReLU(z)^2]: the negative half is zero
    m1_relu = integrate.quad(lambda z: z * phi(z), 0, np.inf)[0]
    check(m2_z, 1.0, 1e-9); check(m2_relu, 0.5, 1e-9)
    check(m1_relu, 1 / np.sqrt(2 * np.pi), 1e-9); check(m1_relu, 0.399, 5e-4)
    n_in, sw = 4, 0.5                                                      # the worked example
    check(n_in * sw ** 2 * 1.0, 1.0, 1e-12)                                # Var(z) = 4 * 0.25 * 1
    check(n_in * sw ** 2 * m2_relu, 0.5, 1e-9)                             # the next layer: 4 * 0.25 * 0.5
    check(0.5 ** 10, 1e-3, 3e-5); check(np.sqrt(0.5 ** 10), 0.03, 2e-3)    # "0.5^10 ~ 10^-3", "about 0.03"
    check(np.sqrt(2 / n_in), 0.707, 5e-4); check(n_in * (2 / n_in) * m2_relu, 1.0, 1e-9)   # He: 4 * 0.5 * 0.5

    width, depth = 256, 10                                                 # the lesson's network

    def simulate(scale, n=512, seed=0):
        """The lesson's activation_stats with ReLU units, recording the mean square E[A^2] instead of the std."""
        r = np.random.default_rng(seed)
        A = r.normal(size=(n, width)); ms = [np.mean(A ** 2)]
        for _ in range(depth):
            A = relu(A @ r.normal(0.0, scale, size=(width, width))); ms.append(np.mean(A ** 2))
        return np.array(ms)
    schemes = [(r"$\sigma_w = 0.01$", 0.01, "C3", "--", "v", 1.6),
               (r"$\sigma_w^2 = 1/n_{\mathrm{in}}$ (LeCun)", np.sqrt(1 / width), "C1", "-", "s", 1.6),
               (r"$\sigma_w^2 = 2/n_{\mathrm{in}}$ (He)", np.sqrt(2 / width), "C0", "-", "o", 2.6),
               (r"$\sigma_w = 1$", 1.0, "C2", "-.", "^", 1.6)]
    factors = [width * s ** 2 * m2_relu for _, s, *_ in schemes]
    for fac, guide in zip(factors, [0.0128, 0.5, 1.0, 128.0]):
        check(fac, guide, 1e-9)
    for fac, guide, tol in zip(factors, [1.18e-19, 9.77e-4, 1.0, 1.18e21], [5e-22, 5e-7, 1e-9, 5e18]):
        check(fac ** depth, guide, tol)
    check(0.0256 ** 10, 1.2e-16, 5e-18); check(256.0 ** 10, 1.2e24, 5e22)  # the linear-layer factors, for comparison
    sims = [simulate(s) for _, s, *_ in schemes]
    for sim, fac in zip(sims, factors):                                    # one seeded run stays near its theory line
        assert np.all(np.abs(np.log10(sim / fac ** np.arange(depth + 1))) < 0.35)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.15]})

    # (a) the ReLU of a standard normal: half the mass collapses to 0, and so does half of E[z^2]
    z = np.linspace(-3.5, 3.5, 701)
    neg = z <= 0
    ax1.fill_between(z[neg], 0, phi(z[neg]), fc="none", ec=GREY, hatch="xx", lw=0)
    ax1.plot(z, phi(z), color="C0", lw=2, label=r"density of $z \sim \mathcal{N}(0, 1)$")
    ax1.plot(z[~neg], phi(z[~neg]), color="C1", lw=2, ls=(0, (4, 2.5)), label=r"density of $\mathrm{ReLU}(z)$ for $z > 0$")
    ax1.annotate("", xy=(0, 0.5), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="C1", lw=2.2, mutation_scale=14,
                                                                 shrinkA=0, shrinkB=0))   # a point mass: height = its mass
    label(ax1, (0, 0.555), r"point mass $\frac{1}{2}$ at 0:" "\n" "every negative $z$ lands here", color=DARK_ORANGE,
          offset=(6, 0), va="top", fontsize=8.5)
    boxed(ax1, (-0.75, 0.1), "set to 0\nby ReLU", color=GREY_TEXT, fontsize=8.5)
    ax1.annotate(r"$z \sim \mathcal{N}(0, 1)$", (-1.25, phi(-1.25)), xytext=(-2.35, 0.33), fontsize=8.5, color="C0",
                 ha="center", va="bottom", arrowprops=dict(arrowstyle="-", color="C0", lw=0.8, shrinkA=1, shrinkB=2))
    ax1.annotate(r"$\mathrm{ReLU}(z)$ for $z > 0$:" "\n" "the same density", (1.05, phi(1.05)), xytext=(2.25, 0.33),
                 fontsize=8.5, color=DARK_ORANGE, ha="center", va="bottom",
                 arrowprops=dict(arrowstyle="-", color="C1", lw=0.8, shrinkA=1, shrinkB=2))
    ax1.text(-3.3, 0.66, "$E[z^2] = 1$\n" r"$E[\mathrm{ReLU}(z)^2] = 1/2$" "\n"
             rf"$E[\mathrm{{ReLU}}(z)] = 1/\sqrt{{2\pi}} = {m1_relu:.3f}$",
             ha="left", va="top", fontsize=8.5, linespacing=1.45,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GREY, lw=0.8))
    ax1.set_xlim(-3.5, 3.5); ax1.set_ylim(0, 0.7)
    ax1.set_title("(a) Why He has the factor 2", fontsize=10)
    ax1.set_xlabel("pre-activation $z$ (variance 1)"); ax1.set_ylabel("density")

    # (b) theory lines (factor ** l) and one simulated run, ten ReLU layers of width 256
    ls_ = np.arange(depth + 1)
    for (name, s, col, ls, mk, lw), fac, sim in zip(schemes, factors, sims):
        ax2.semilogy(ls_, fac ** ls_, color=col, ls=ls, lw=lw, label=name)
        ax2.semilogy(ls_, sim, mk, color=col, mfc="white", mew=1.3, ms=5, zorder=4)
        ax2.text(10.25, fac ** depth, rf"$\times {num(fac)}$", color=col if col != "C1" else DARK_ORANGE,
                 fontsize=9, ha="left", va="center")
    ax2.text(7.6, 10 ** -4.3, r"$\times 0.5$ is also the worked example" "\n" r"($n_{\mathrm{in}} = 4$, $\sigma_w = 0.5$)",
             color=DARK_ORANGE, ha="center", va="top", fontsize=8.5)
    ax2.plot([], [], "o", color="k", mfc="white", mew=1.3, ms=5, label="simulated, one run")
    ax2.set_xlim(0, 12.2); ax2.set_ylim(1e-21, 1e25)
    ax2.set_xticks(range(0, 11, 2))
    ax2.set_yticks([1e-20, 1e-10, 1, 1e10, 1e20])
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.95, labelspacing=0.3, borderpad=0.35)
    ax2.set_title(r"(b) The per-layer factor $n_{\mathrm{in}} \sigma_w^2 / 2$ compounds", fontsize=10)
    ax2.set_xlabel("layer $l$ (ReLU layers of width 256)"); ax2.set_ylabel("mean square activation $E[A^2]$")
    fig.tight_layout()
    return fig


def fig_sigmoid_chain():
    """Section 7: the ten-unit chain's local factors, the gradient reaching each layer, and the best positive weight."""
    def chain(w, kind="sigmoid", a0=0.5, depth=10):
        """Activations and local factors |da_l / da_(l-1)| of the guide's scalar chain."""
        a, acts, facs = a0, [a0], []
        for _ in range(depth):
            if kind == "sigmoid":
                a = expit(w * a); fac = w * a * (1 - a)
            elif kind == "relu":
                fac = w if w * a > 0 else 0.0; a = relu(w * a)          # active: |d ReLU(w a) / da| = |w|
            else:                                                       # residual: a -> a + 0.1 tanh(a)
                fac = 1 + 0.1 * (1 - np.tanh(a) ** 2); a = a + 0.1 * np.tanh(a)
            acts.append(a); facs.append(abs(fac))
        return np.array(acts), np.array(facs)
    a1, f1 = chain(1.0); a4, f4 = chain(4.0)
    _, frelu = chain(1.0, "relu"); _, fres = chain(1.0, "residual")
    a_star = brentq(lambda a: expit(a) - a, 0, 1)
    check(a_star, 0.659, 5e-4); check(a_star * (1 - a_star), 0.2247, 5e-5)
    for got, guide in zip(f1[:4], [0.235, 0.227, 0.225, 0.2248]):
        check(got, guide, 5e-4)
    check(np.prod(f1), 3.5e-7, 5e-9); check(0.235 * 0.227 * 0.225 * 0.2248 ** 7, 3.5e-7, 5e-9)
    a4_star = brentq(lambda a: expit(4 * a) - a, 0.5, 1)
    check(a4_star, 0.981, 5e-4); check(4 * a4_star * (1 - a4_star), 0.0761, 5e-5)
    assert np.prod(f4) < np.prod(f1)                                    # "the product is smaller still"
    assert np.all(frelu == 1.0)
    check(np.prod(fres), 1.79, 5e-3)
    check(4.0 ** -10, 1e-6, 5e-8); check(4.0 ** -30, 1e-18, 5e-19)       # the 1/4 bounds of Section 7

    def product(w):
        return np.prod(chain(w)[1])
    best = minimize_scalar(lambda w: -np.log(product(w)), bounds=(0.5, 4), method="bounded", options={"xatol": 1e-8})
    w_best, p_best = best.x, product(best.x)
    assert abs(w_best - 1.714) < 2e-3 and abs(p_best - 4.0e-6) < 5e-8   # the best positive weight still loses 250,000x
    w_neg = minimize_scalar(lambda w: -np.log(product(w)), bounds=(-8, -3), method="bounded").x
    assert abs(product(w_neg) - 0.098) < 1e-3                           # negative weights: the guide's text is qualified

    styles = {"w1": dict(color="C0", marker="o", ls="-", label="sigmoid, $w = 1$"),
              "w4": dict(color="C1", marker="s", ls="--", label="sigmoid, $w = 4$"),
              "relu": dict(color="C2", marker="^", ls="-", label="ReLU, $w = 1$"),
              "res": dict(color="C3", marker="D", ls="-.", label=r"residual $a + 0.1\tanh a$")}
    factors = {"w1": f1, "w4": f4, "relu": frelu, "res": fres}
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 3.75), gridspec_kw={"width_ratios": [1, 1.1, 1.1]})

    # (a) the local factors, layer by layer
    layers = np.arange(1, 11)
    ax1.axhline(0.25, color=GREY, ls=":", lw=1.4)
    for k, st in styles.items():
        ax1.plot(layers, factors[k], ms=4.5, lw=1.4, **st)
    ax1.text(10.3, 0.27, r"$\max\,\sigma' = 1/4$: the ceiling for $w = 1$", color=GREY_TEXT, fontsize=8.5,
             ha="right", va="bottom")
    ax1.set_xlim(0.5, 10.5); ax1.set_ylim(0, 1.2)
    ax1.set_xticks([1, 4, 7, 10])
    ax1.set_title("(a) Local factor per layer", fontsize=10)
    ax1.set_xlabel("layer $l$"); ax1.set_ylabel(r"$|\partial a_l / \partial a_{l-1}|$")

    # (b) the gradient reaching layer l: the running product of the factors above it
    for k, st in styles.items():
        run = np.r_[np.cumprod(factors[k][::-1])[::-1], 1.0]               # |da_10 / da_l| for l = 0 .. 10
        ax2.semilogy(np.arange(11), run, ms=4.5, lw=1.4, **st)
    ax2.semilogy(np.arange(11), 4.0 ** -(10 - np.arange(11)), color=GREY, ls=":", lw=1.4)
    for txt, val, off, va in [(rf"${sci(np.prod(f1))}$", np.prod(f1), (6, -3), "top"),
                              (rf"${sci(np.prod(f4))}$", np.prod(f4), (5, -2), "top"),
                              ("1", 1.0, (5, -3), "top"), (rf"{np.prod(fres):.2f}", np.prod(fres), (5, 3), "bottom")]:
        label(ax2, (0, val), txt, offset=off, va=va, fontsize=8.5)
    ax2.annotate(r"bound $4^{-(10 - l)}$", (2.0, 4.0 ** -8), xytext=(0.2, 1e-3), fontsize=8, color=GREY_TEXT,
                 ha="left", va="bottom", arrowprops=dict(arrowstyle="-", color=GREY_TEXT, lw=0.8, shrinkA=1, shrinkB=2))
    ax2.set_xlim(-0.3, 10.3); ax2.set_ylim(1e-12, 30)
    ax2.set_xticks(range(0, 11, 2))
    ax2.set_title("(b) Gradient reaching layer $l$", fontsize=10)
    ax2.set_xlabel("layer $l$ (10 = output)"); ax2.set_ylabel(r"$|\partial a_{10} / \partial a_l|$")

    # (c) the ten-layer product against the weight: no positive weight rescues the sigmoid chain
    ws = np.linspace(0.02, 8, 800)
    ax3.semilogy(ws, [product(w) for w in ws], color="C0", lw=1.8)
    ax3.axhline(1.0, color="C2", lw=1.4)
    ax3.text(7.9, 0.4, "ReLU chain, $w = 1$", color=DARK_GREEN, fontsize=8.5, ha="right", va="top")
    ax3.plot(w_best, p_best, "*", color="k", ms=11, zorder=5)
    label(ax3, (w_best, p_best), rf"best: ${sci(p_best)}$" "\n" rf"at $w = {w_best:.2f}$", offset=(8, 0), va="bottom",
          fontsize=8.5)
    for k, w in [("w1", 1.0), ("w4", 4.0)]:
        st = styles[k]
        ax3.plot(w, product(w), st["marker"], color=st["color"], ms=6, zorder=5)
    label(ax3, (4.0, product(4.0)), rf"$w = 4$: ${sci(product(4.0))}$", offset=(6, 2), va="bottom", fontsize=8.5)
    ax3.annotate(rf"$w = 1$: ${sci(product(1.0))}$", (1.0, product(1.0)), xytext=(0.75, 1e-11), fontsize=8.5,
                 ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=GREY_TEXT, lw=0.8, shrinkA=1, shrinkB=4))
    ax3.set_xlim(0, 8); ax3.set_ylim(1e-26, 10)
    ax3.set_yticks([1e-25, 1e-20, 1e-15, 1e-10, 1e-5, 1])
    ax3.set_title("(c) No positive weight rescues it", fontsize=10)
    ax3.set_xlabel("weight $w$ ($> 0$)"); ax3.set_ylabel(r"$|\partial a_{10} / \partial a_0|$")
    fig.legend(handles=[Line2D([], [], ms=5, lw=1.4, **st) for st in styles.values()]
               + [Line2D([], [], color=GREY, ls=":", lw=1.4, label=r"$\frac{1}{4}$ per layer ($w = 1$ ceiling)")],
               loc="lower center", ncol=5, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def fig_batchnorm_modes():
    """Section 8: one unit's batch standardised and rescaled (and 100z alike); one example in three modes."""
    z = np.array([1., 2., 3., 6.]); eps = 1e-5; gamma, beta = 2.0, 1.0
    mu, var = z.mean(), z.var()
    zhat = (z - mu) / np.sqrt(var + eps); yout = gamma * zhat + beta
    check(mu, 3, 1e-12); check(var, 3.5, 1e-12); check(np.sqrt(var), 1.871, 5e-4)
    for got, guide in zip(zhat, [-1.069, -0.535, 0, 1.604]):
        check(got, guide, 5e-4)
    for got, guide in zip(yout, [-1.138, -0.069, 1, 4.207]):
        check(got, guide, 5e-4)
    assert abs(zhat.mean()) < 1e-12 and abs(zhat.var() - 1) < 1e-5
    var_unb = check(var * 4 / 3, 4.667, 5e-4)                          # what PyTorch records for the running variance
    z100 = 100 * z
    zhat100 = (z100 - z100.mean()) / np.sqrt(z100.var() + eps)
    assert np.allclose(zhat100, zhat, atol=1e-4) and np.allclose(gamma * zhat100 + beta, yout, atol=1e-4)
    alone = (z - z) / np.sqrt(0.0 + eps)                                # a batch of one: mu = z, sigma^2 = 0
    assert np.all(alone == 0)
    run = (z - mu) / np.sqrt(var_unb + eps)                             # eval mode, running stats = (3, 4.667)
    check(run[0], -0.926, 5e-4); check(run[3], 1.389, 5e-4)
    check(run[3] / zhat[3], np.sqrt(3 / 4), 1e-5)                       # the n/(n-1) mismatch at n = 4

    marks = [dict(marker="o", color="C0"), dict(marker="s", color="C1"), dict(marker="^", color="C2"),
             dict(marker="D", color="C3")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [3, 2]})

    # (a) parallel number lines, each on its own scale
    rows = [(r"$z$", z, (0, 7), range(0, 8), "{:g}"),
            (r"$100z$", z100, (0, 700), range(0, 701, 100), "{:g}"),
            (r"$\hat z = (z - \mu)/\sigma$", zhat, (-1.5, 2.0), [-1, 0, 1, 2], "{:g}"),
            (r"$y = 2\hat z + 1$", yout, (-1.5, 4.5), range(-1, 5), "{:g}")]
    ypos = [3, 2, 1, 0]
    u = []                                                              # positions on the common [0, 1] track
    for (name, vals, (lo, hi), ticks, fmt), yy in zip(rows, ypos):
        ax1.plot([0, 1], [yy, yy], color="0.3", lw=1, zorder=1)
        for t in ticks:
            ut = (t - lo) / (hi - lo)
            ax1.plot([ut, ut], [yy - 0.05, yy + 0.05], color="0.3", lw=0.8)
            ax1.text(ut, yy - 0.09, fmt.format(t).replace("-", "−"), ha="center", va="top", fontsize=7.5, color=GREY_TEXT,
                     zorder=2.5, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
        u.append((vals - lo) / (hi - lo))
    u = np.array(u)
    for k in range(4):                                                  # one example: same marker on every row
        ax1.plot(u[:, k], ypos, color=marks[k]["color"], lw=0.8, alpha=0.6, zorder=2)
        ax1.plot(u[:, k], ypos, ls="none", ms=7, mfc=marks[k]["color"], mec="white", mew=0.6, zorder=3, **marks[k])
    for k in range(4):
        for row, yy, fmt in [(2, 1, "{:.3f}"), (3, 0, "{:.3f}")]:
            val = rows[row][1][k]
            txt = "0" if abs(val) < 1e-9 else fmt.format(val)
            if row == 3 and abs(val - 1) < 1e-9:
                txt = "1"
            ax1.text(u[row, k], yy + 0.12, txt.replace("-", "−"), ha="center", va="bottom", fontsize=8.5,
                     zorder=2.5, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
    for row, yy, txt in [(0, 3, r"$\mu = 3$"), (1, 2, r"$\mu = 300$")]:
        um = (3 if row == 0 else 300) / (7 if row == 0 else 700)
        ax1.plot([um], [yy + 0.13], "v", color="k", ms=5)
        ax1.text(um, yy + 0.2, txt, ha="center", va="bottom", fontsize=8, zorder=2.5,    # card over the z = 3 connector
                 bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
    ax1.set_yticks(ypos); ax1.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax1.set_xticks([]); ax1.grid(False)
    for s in ax1.spines.values():
        s.set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.set_xlim(-0.03, 1.03); ax1.set_ylim(-0.45, 3.55)
    ax1.set_title(r"(a) One unit, a batch of four: standardise, then $\gamma = 2$, $\beta = 1$", fontsize=10)
    ax1.set_xlabel("value (each row on its own scale; the $z$ and $100z$ rows give the same $\\hat z$)")
    ax1.set_ylabel("quantity")

    # (b) one example normalised three ways
    cats = ["in its batch\n(training mode)\n" r"$\mu = 3$, $\sigma^2 = 3.5$",
            "alone\n(training mode)\n" r"$\mu = z$, $\sigma^2 = 0$",
            "running statistics\n(eval mode)\n" r"$\mu = 3$, $\sigma^2 = 4.667$"]
    ax2.axhline(0, color=GREY, lw=1)
    for k, dx in [(0, -0.06), (3, 0.06)]:
        vals = [zhat[k], alone[k], run[k]]
        xs = np.arange(3) + dx
        ax2.plot(xs, vals, ls="none", ms=8, mfc=marks[k]["color"], mec="white", mew=0.6, zorder=3, **marks[k],
                 label=f"example $z = {num(z[k])}$")
        for xx, v in zip(xs, vals):
            if abs(v) > 1e-9:
                ax2.text(xx + 0.1, v, f"{v:.3f}".replace("-", "−"), ha="left", va="center", fontsize=8.5)
    ax2.text(1, -0.3, r"$\hat z = 0$ for" "\n" "every example", ha="center", va="top", fontsize=8.5)
    ax2.set_xticks(range(3)); ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_xlim(-0.45, 2.6); ax2.set_ylim(-1.6, 2.1)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.55, 1.0), fontsize=8.5, framealpha=0.95)
    ax2.grid(axis="x", visible=False)
    ax2.set_title("(b) The same example, three ways", fontsize=10)
    ax2.set_xlabel("how the statistics are computed"); ax2.set_ylabel(r"normalised value $\hat z$")
    fig.tight_layout()
    return fig


def fig_dropout_expectation():
    """Section 10: each unit's two outcomes under inverted dropout; the next layer's input over all 16 masks."""
    a = np.array([2., -1., 3., 0.5]); p = 0.5; q = 1 - p
    draw = np.array([1., 0., 1., 1.])
    assert np.allclose(draw * a / q, [4, 0, 6, 1])
    masks = np.array(list(itertools.product([0., 1.], repeat=4)))      # all 16 equally likely masks
    inv, plain = masks * a / q, masks * a
    assert np.allclose(inv.mean(axis=0), a)                             # E[M a / q] = a exactly
    assert np.allclose(inv.var(axis=0), a ** 2 * (1 - q) / q) and np.allclose(inv.var(axis=0), a ** 2)   # CV = 1
    s_inv, s_plain = np.sort(inv.sum(axis=1)), np.sort(plain.sum(axis=1))
    s_test = a.sum()
    check(s_test, 4.5, 1e-12); check(s_inv.mean(), 4.5, 1e-12); check(s_plain.mean(), 2.25, 1e-12)
    check(s_inv.std(), 3.77, 5e-3)
    assert np.allclose(s_inv, [-2, -1, 0, 1, 2, 3, 4, 4, 5, 5, 6, 7, 8, 9, 10, 11])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"width_ratios": [1, 1.25]})

    # (a) per unit: the expectation (bar) and the two equally likely outcomes
    j = np.arange(1, 5)
    ax1.bar(j, a, width=0.55, fc=to_rgba("C0", 0.18), ec="C0", lw=1, hatch="..", zorder=2,
            label="expectation $= a_j$")
    ax1.axhline(0, color="k", lw=0.8)
    for jj, aj in zip(j, a):
        ax1.plot([jj, jj], [0, 2 * aj], color=GREY, lw=1, zorder=3)
    ax1.plot(np.r_[j, j], np.r_[np.zeros(4), 2 * a], "o", ms=9, mfc="white", mec=GREY, mew=1.5, zorder=4,
             label="the two outcomes, $\\frac{1}{2}$ each")
    ax1.plot(j, draw * a / q, "D", color="C3", ms=6, zorder=5, label="the worked draw $M = (1, 0, 1, 1)$")
    for jj, aj in zip(j, a):                                            # above each outcome 2a_j; below-left for a_2 < 0
        if aj > 0:
            label(ax1, (jj, 2 * aj), f"$2a_{jj} = {num(2 * aj)}$", offset=(0, 7), ha="center", fontsize=8)
        else:
            label(ax1, (jj, 2 * aj), f"$2a_{jj} = {num(2 * aj)}$", offset=(-8, 0), ha="right", va="center", fontsize=8)
    ax1.text(5.02, 7.3, "over all 16 masks:\nmean $= a_j$ exactly,\nstandard deviation\n$= |a_j|$ (at $p = 0.5$)",
             ha="right", multialignment="left", va="top", fontsize=8.5, linespacing=1.35)   # the empty top-right corner
    ax1.set_xticks(j); ax1.set_xticklabels([f"$a_{jj} = {num(aj)}$" for jj, aj in zip(j, a)], fontsize=8.5)
    ax1.set_xlim(0.5, 5.1); ax1.set_ylim(-2.7, 7.6)
    ax1.legend(loc="lower right", fontsize=8, framealpha=0.95, borderpad=0.35, labelspacing=0.3, handletextpad=0.4)
    ax1.grid(axis="x", visible=False)
    ax1.set_title("(a) Each activation: 0 or $2a_j$, half the time each", fontsize=10)
    ax1.set_xlabel("hidden unit $j$"); ax1.set_ylabel("value after inverted dropout")

    # (b) the next layer's input (the plain sum) over all 16 masks
    def strip(vals, y0):
        """Dots at vals on the row y0, with ties stacked upwards."""
        seen = {}
        xs, ys = [], []
        for v in vals:
            k = seen.get(v, 0); seen[v] = k + 1
            xs.append(v); ys.append(y0 + 0.17 * k)
        return np.array(xs), np.array(ys)
    xi, yi = strip(s_inv, 1.0)
    xp, yp = strip(s_plain, 0.0)
    ax2.axvline(s_test, color="k", ls="--", lw=1.3)
    ax2.text(s_test + 0.15, -0.62, "test time, dropout off: $s = 4.5$", ha="left", va="center", fontsize=8.5)
    ax2.plot(xi, yi, "o", color="C0", ms=7, zorder=4)
    ax2.plot(xp, yp, "s", ms=6.5, mfc="white", mec="C1", mew=1.5, zorder=4)
    for mean, y0, col, txt, side in [(s_inv.mean(), 1.0, "C0", "mean 4.5: the test-time value", 1),
                                     (s_plain.mean(), 0.0, "C1", "half of it: mean 2.25", -1)]:
        ax2.plot(mean, y0 - 0.27, "^", color=col, ms=9, zorder=4)
        ax2.text(mean + 0.35 * side, y0 - 0.29, txt, ha="left" if side > 0 else "right", va="center", fontsize=8.5,
                 color=col if col == "C0" else DARK_ORANGE)
    sd = s_inv.std()                                                    # the noise left in if dropout stays on
    ax2.errorbar(s_test, 1.55, xerr=sd, color="C0", lw=1.2, capsize=4, zorder=3)
    ax2.text(s_test - sd, 1.66, f"$\\pm 1$ standard deviation $= {sd:.2f}$", ha="left", va="bottom", fontsize=8.5,
             color="C0", bbox=WHITE_BOX, zorder=6)                      # the card interrupts the dashed test-time line
    ax2.set_yticks([1, 0]); ax2.set_yticklabels(["inverted\n(divide by $q$)", "not rescaled"], fontsize=9)
    ax2.set_xlim(-2.8, 11.6); ax2.set_ylim(-0.8, 2.0)
    ax2.grid(axis="y", visible=False)
    ax2.set_title("(b) What the next layer sees in training: all 16 masks", fontsize=10)
    ax2.set_xlabel(r"$s$ = sum of the four activations (a stand-in for the next layer)")
    ax2.set_ylabel("dropout scaling")
    fig.tight_layout()
    return fig


def fig_conv_toeplitz():
    """Section 11: the Toeplitz matrix of x * w, its transpose for the backward pass, and a receptive-field cone."""
    x = np.array([1., 2., 3., 4.]); w = np.array([1., -1.]); n, m = len(x), len(w)
    T = np.zeros((n - m + 1, n))
    for i in range(n - m + 1):
        T[i, i:i + m] = w
    yv = T @ x; G = np.ones(n - m + 1)
    dx = T.T @ G
    dw = np.array([G @ x[k:k + n - m + 1] for k in range(m)])
    assert np.allclose(T, [[1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 1, -1]])
    assert np.allclose(yv, [-1, -1, -1]) and np.allclose(yv, np.convolve(x, w[::-1], mode="valid"))
    assert np.allclose(dx, [1, 0, 0, -1]) and np.allclose(dx, np.convolve(G, w, mode="full"))
    assert np.allclose(dw, [6, 9]) and T.size == 12 and w.size == 2
    assert 3 * 3 * 64 * 128 + 128 == 73_856 and abs((32 * 32 * 64) * (32 * 32 * 128) - 8.6e9) < 5e7

    def cone(k, depth):
        """Receptive field of node k in the last of `depth` valid width-3 stride-1 layers (positions in each layer)."""
        fields = [[k]]
        for _ in range(depth):
            lo, hi = fields[-1][0], fields[-1][-1]
            fields.append(list(range(lo, hi + 3)))                  # node i of a layer reads i, i+1, i+2 below
        return fields[::-1]                                            # input first
    fields = cone(1, 3)
    assert [len(f) for f in fields] == [7, 5, 3, 1]                    # 7 inputs -> 5 -> 3 -> 1
    T1 = np.zeros((7, 9)); T2 = np.zeros((5, 7)); T3 = np.zeros((3, 5))
    for Tk in (T1, T2, T3):
        for i in range(Tk.shape[0]):
            Tk[i, i:i + 3] = 1
    assert np.flatnonzero((T3 @ T2 @ T1)[1]).tolist() == fields[0]     # the lesson's receptive-field check

    w_cells = lambda M, val: [(i, jj) for i in range(M.shape[0]) for jj in range(M.shape[1]) if M[i, jj] == val]  # noqa: E731
    # opaque tints (C0 / C1 at 35 percent on white): the card behind a hatched "-1" then matches its cell exactly
    C0F, C1F = [tuple(1 - 0.35 + 0.35 * np.array(to_rgba(c)[:3])) + (1.0,) for c in ("C0", "C1")]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 3.5), gridspec_kw={"width_ratios": [1.05, 1.0, 1.15]})
    cw = ch = 0.5

    def toeplitz_cells(M):
        fills = {c: C0F for c in w_cells(M, w[0])} | {c: C1F for c in w_cells(M, w[1])}
        hatches = {c: "///" for c in w_cells(M, w[1])}
        return fills, hatches

    # (a) y = T x
    fills, hatches = toeplitz_cells(T)
    top = 2.0
    matrix(ax1, 0.0, top, T, name="$T$", cw=cw, ch=ch, fills=fills, hatches=hatches, fontsize=9)
    for jj in range(n):
        ax1.text((jj + 0.5) * cw, top - 3 * ch - 0.08, f"$x_{jj + 1}$", ha="center", va="top", fontsize=9,
                 color="0.3")
    for i in range(n - m + 1):
        ax1.text(-0.08, top - (i + 0.5) * ch, f"$y_{i + 1}$", ha="right", va="center", fontsize=9, color="0.3")
    ax1.text(2.25, top - 0.75, r"$\times$", ha="center", va="center", fontsize=11)
    matrix(ax1, 2.55, top + 0.25, x[:, None], name="$x$", cw=cw, ch=ch)
    ax1.text(3.33, top - 0.75, "$=$", ha="center", va="center", fontsize=11)
    matrix(ax1, 3.6, top, yv[:, None], name="$y$", cw=cw, ch=ch)
    ax1.text(-0.35, top - 2.15, "12 entries, but only 2 parameters:\n" r"$w_0 = 1$ on one diagonal (shaded)," "\n"
             r"$w_1 = -1$ on the next (hatched)", ha="left", va="top", fontsize=8.5, linespacing=1.4)
    diagram(ax1, (-0.5, 4.3), (-1.25, 2.8), "(a) $y = Tx$: a sparse, shared\nDense layer",
            "columns: inputs $x_j$; rows: outputs $y_i$")

    # (b) the backward pass through T^T
    fills, hatches = toeplitz_cells(T.T)
    matrix(ax2, 0.0, top + 0.25, T.T, name=r"$T^\top$", cw=cw, ch=ch, fills=fills, hatches=hatches, fontsize=9)
    ax2.text(1.75, top - 0.75, r"$\times$", ha="center", va="center", fontsize=11)
    matrix(ax2, 2.05, top, G[:, None], name="$G$", cw=cw, ch=ch)
    ax2.text(2.83, top - 0.75, "$=$", ha="center", va="center", fontsize=11)
    matrix(ax2, 3.1, top + 0.25, dx[:, None], name=r"$\partial\mathcal{L}/\partial x$", cw=cw, ch=ch)
    ax2.text(-0.35, top - 2.15, r"$\partial\mathcal{L}/\partial w_0 = 1 + 2 + 3 = 6$ (shaded cells)" "\n"
             r"$\partial\mathcal{L}/\partial w_1 = 2 + 3 + 4 = 9$ (hatched cells)" "\n"
             r"each copy at row $j$, column $i$ adds $G_i\, x_j$",
             ha="left", va="top", fontsize=8.5, linespacing=1.4)
    diagram(ax2, (-0.5, 4.3), (-1.25, 2.8), "(b) Backward: transpose, and\nsum over the copies",
            "a shared weight's gradient adds up its copies")

    # (c) receptive field of three stacked width-3 convolutions
    sizes = [9, 7, 5, 3]
    names = ["input", "layer 1", "layer 2", "layer 3"]
    for lev, (size, field) in enumerate(zip(sizes, fields)):
        xs_ = np.arange(size) + lev                                    # node i of layer lev sits over inputs i .. i + 2 lev
        if lev > 0:
            for i in field:
                for d in range(3):
                    ax3.plot([i + lev, i + d + lev - 1], [lev, lev - 1], color=GREY, lw=0.8, zorder=1)
        for i, xx in enumerate(xs_):
            inside = i in field
            ax3.plot(xx, lev, "o", ms=9, mfc="C0" if inside else "white", mec="C0" if inside else GREY,
                     mew=1.2, zorder=3)
        ax3.text(-0.6, lev, names[lev] + ("" if lev in (0, 3) else f"\n{len(field)} nodes"), ha="right", va="center",
                 fontsize=8.5, linespacing=1.2)                         # filled nodes in this row: 3 in layer 2, 5 in layer 1
    ax3.text(4.0, 3.32, "one output", ha="center", va="bottom", fontsize=8.5, color="C0")
    ax3.text(4.0, -0.32, "its 7 inputs", ha="center", va="top", fontsize=8.5, color="C0")
    ax3.set_xlim(-2.4, 9.4); ax3.set_ylim(-0.75, 3.75)
    ax3.set_xticks([]); ax3.set_yticks([]); ax3.grid(False)
    for s in ax3.spines.values():
        s.set_visible(False)
    ax3.set_title("(c) Three width-3 layers\nsee 7 inputs", fontsize=10)
    ax3.set_xlabel("position (stride 1): each layer adds 2", fontsize=9)
    ax3.set_ylabel("layer", fontsize=9)
    fig.tight_layout()
    fig.align_titles()
    return fig


FIGURES = {
    "xor-hidden-space": fig_xor_hidden_space,
    "relu-bumps": fig_relu_bumps,
    "batch-backprop": fig_batch_backprop,
    "variance-propagation": fig_variance_propagation,
    "sigmoid-chain": fig_sigmoid_chain,
    "batchnorm-modes": fig_batchnorm_modes,
    "dropout-expectation": fig_dropout_expectation,
    "conv-toeplitz": fig_conv_toeplitz,
}


def main():
    ap = argparse.ArgumentParser(description="Draw the Module 16 concept-guide figures.")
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
