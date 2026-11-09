"""Figures for the Module 15 concept guide — Generalisation and Statistical Learning Theory.

Writes SVG files into part-5-learning-theory/15-generalization-and-learning-theory/figures/,
where README.md embeds them. Every number drawn that the guide also prints is
recomputed here and checked against the guide's value, so picture and text agree
exactly; the point sets of the shattering and margin figures are illustrative.
One panel is a simulation (the winner of ten equally good models re-scored on
fresh data), seeded with np.random.default_rng(15); every other number is exact.

    python tools/builders/figures_15.py                      # (re)write every figure
    python tools/builders/figures_15.py shattering           # only the named figure(s)
    python tools/builders/figures_15.py --preview DIR        # also write PNG previews to DIR
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repo root (tools/builders/ -> repo)
sys.path.insert(0, str(ROOT / "tools"))
from figbuild import plt, arrow, save, label, right_angle, GREY  # noqa: E402,F401

import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

FIG_DIR = ROOT / "part-5-learning-theory/15-generalization-and-learning-theory/figures"

WHITE_BOX = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9)   # lifts text off lines and fills
CARD = dict(boxstyle="round,pad=0.35", fc="white", ec="0.6", lw=0.8)            # a framed note inside a panel
# Text colours: darker than the C1 / C2 / C3 / GREY lines they label, so small text keeps its contrast
GREY_TEXT, DARK_ORANGE, DARK_GREEN, DARK_RED = "0.4", "#b35806", "#1e7b1e", "#a51d1d"


def check(value, guide, tol):
    """Return `value` after confirming that it matches the number the guide prints (to `tol`)."""
    if abs(float(value) - guide) > tol:
        raise AssertionError(f"recomputed {float(value)!r}, but the guide prints {guide}")
    return value


def boxed(ax, xy, text, color="k", offset=(0, 0), fontsize=9, ha="center", va="center", box=WHITE_BOX):
    """Like figbuild.label, but on a white card so it stays readable over fills and lines."""
    ax.annotate(text, xy, textcoords="offset points", xytext=offset, color=color, fontsize=fontsize,
                ha=ha, va=va, bbox=box, zorder=6)


def leader(ax, xy, xytext, text, color="k", fontsize=9, ha="left", va="center", relpos=(0.5, 0.5), lw=0.8):
    """Text at `xytext` (data coordinates) with a thin leader line to the point `xy`."""
    ax.annotate(text, xy, xytext=xytext, color=color, fontsize=fontsize, ha=ha, va=va, bbox=WHITE_BOX, zorder=6,
                arrowprops=dict(arrowstyle="-", color=color, lw=lw, shrinkA=0, shrinkB=3, relpos=relpos))


def along_loglog(ax, f, x, text, color="k", offset=(0, 3), fontsize=8.5):
    """Label the curve y = f(x) at x on log-log axes, turned to its on-screen direction.

    Call it after fig.tight_layout(): the angle is read from the final data-to-screen transform.
    """
    p0, p1 = ax.transData.transform([(x / 1.2, f(x / 1.2)), (x * 1.2, f(x * 1.2))])
    ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax.annotate(text, (x, f(x)), textcoords="offset points", xytext=offset, rotation=ang, rotation_mode="anchor",
                ha="center", va="bottom", fontsize=fontsize, color=color)


def positives(ax, pts, ms=9):
    """Label-1 points: filled red discs (the same in every figure of this module)."""
    pts = np.atleast_2d(pts)
    ax.plot(pts[:, 0], pts[:, 1], "o", color="C3", mec="C3", ms=ms, zorder=5, ls="none")


def negatives(ax, pts, ms=9):
    """Label-0 (or label -1) points: hollow black circles."""
    pts = np.atleast_2d(pts)
    ax.plot(pts[:, 0], pts[:, 1], "o", mfc="white", mec="k", mew=1.4, ms=ms, zorder=5, ls="none")


def expected_max_std_normal(m):
    """E[max of m independent standard normals], by quadrature of z * m * phi(z) * Phi(z)^(m-1)."""
    return quad(lambda z: z * m * stats.norm.pdf(z) * stats.norm.cdf(z) ** (m - 1), -12, 12)[0]


# ============================================================================
# FIGURES (one function per file; each returns the matplotlib Figure)
# ============================================================================
def fig_selection_effect():
    """Section 1: 10,000 rules with true error 0.3; how many look perfect, and when the union bound rules it out."""
    m, err, delta = 10_000, 0.3, 0.05
    q = 1 - err                                                   # chance that one rule gets one point right
    check(q ** 20, 8e-4, 5e-5)                                    # guide: 0.7^20 ≈ 8 × 10^-4
    check(m * q ** 20, 8, 0.05)                                   # guide: about 8 rules look perfect (7.98)
    check(q ** 50, 1.8e-8, 5e-10)                                 # guide: 0.7^50 ≈ 1.8 × 10^-8
    check(m * q ** 50, 0.0002, 5e-5)                              # guide: 0.0002 expected false perfects
    n_cross = lambda mm: np.log(mm / delta) / np.log(1 / q)       # noqa: E731  where the bound m q^n hits delta
    check(np.log(m / delta), 12.2, 0.05)
    check(np.log(1 / q), 0.357, 5e-4)
    check(n_cross(m), 34.2, 0.05)                                 # guide: ≈ 34.2, i.e. n = 35
    assert int(np.ceil(n_cross(m))) == 35
    step = np.log(100) / np.log(1 / q)                            # 100 times more rules: +12.9 points
    check(n_cross(100), 21.3, 0.05); check(n_cross(1_000_000), 47.1, 0.05); check(step, 12.9, 0.05)
    exact = lambda n: -np.expm1(m * np.log1p(-q ** n))            # noqa: E731  1 - (1 - q^n)^m, computed stably
    assert exact(20) > 0.999 and abs(exact(35) - m * q ** 35) < 1e-3   # vacuous bound at 20; tight at 35

    # the best of the 10,000 at n = 50: P(min >= k) = P(one rule's count >= k)^m
    k50 = np.arange(51)
    p_min_ge = stats.binom.sf(k50 - 1, 50, err) ** m
    p_min = p_min_ge - np.append(p_min_ge[1:], 0.0)
    best_k = int(np.argmax(p_min))
    assert best_k == 4 and 0.07 < (k50 / 50) @ p_min < 0.08       # mode 4/50 = 0.08, mean 0.077

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))

    # (a) expected number of rules at each training error, for n = 20 and n = 50
    for n, col, mk, ms in [(20, "C0", "o", 4.5), (50, "C1", "s", 3.6)]:
        k = np.arange(n + 1)
        cnt = m * stats.binom.pmf(k, n, err)
        keep = cnt >= 1e-4
        ax1.plot(k[keep] / n, cnt[keep], marker=mk, color=col, ms=ms, lw=1, label=f"$n = {n}$ training points")
    ax1.set_yscale("log")
    ax1.axvline(err, color="k", ls="--", lw=1)
    ax1.text(err + 0.01, 2.2e-4, "true error of\nevery rule: 0.3", fontsize=9, va="bottom")
    ax1.axhline(1, color=GREY, ls=":", lw=1.2)
    ax1.text(0.40, 1.25, "1 rule", color=GREY_TEXT, fontsize=9, va="bottom")
    cnt20_0 = m * stats.binom.pmf(0, 20, err)
    leader(ax1, (0, cnt20_0), (0.0, 2.6e3), f"$n = 20$: {cnt20_0:.0f} rules\nlook perfect", color="C0",
           va="bottom", relpos=(0.06, 0.0))
    cnt50_best = m * stats.binom.pmf(best_k, 50, err)
    leader(ax1, (best_k / 50, cnt50_best), (0.084, 2.4e-4),
           f"$n = 50$: the best\nof the 10,000 still\nshows about {best_k / 50:.2f}", color=DARK_ORANGE,
           fontsize=8.5, va="bottom", relpos=(0.0, 1.0))
    ax1.set_xlim(-0.02, 0.765); ax1.set_ylim(1e-4, 1e5)                          # the k = 15 marker (0.75) whole
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.set_title("(a) 10,000 rules, each with true error 0.3")
    ax1.set_xlabel("training error (fraction of the $n$ points misclassified)")
    ax1.set_ylabel("expected number of rules (log scale)")

    # (b) union bound m q^n for three class sizes, and the exact chance for 10,000 rules
    ns = np.linspace(5, 60, 551)
    for mm, ls in [(100, ":"), (m, "--"), (1_000_000, "-.")]:
        ax2.plot(ns, mm * q ** ns, ls=ls, color="C0", lw=1.6, label=f"union bound, {mm:,} rules")
    ax2.plot(ns, exact(ns), color="k", lw=2.2, label="exact chance, 10,000 rules")
    ax2.set_yscale("log")
    ax2.axhline(1, color=GREY, lw=1)
    ax2.axhline(delta, color=GREY, lw=1)
    crossings = [n_cross(mm) for mm in (100, m, 1_000_000)]
    for c in crossings:
        ax2.plot(c, delta, "o", color="C3", ms=6.5, zorder=5)
        ax2.annotate(f"{c:.1f}", (c, delta), textcoords="offset points", xytext=(-3, -5), ha="right", va="top",
                     fontsize=9, color=DARK_RED, bbox=WHITE_BOX, zorder=6)
    for c0, c1 in zip(crossings[:-1], crossings[1:]):
        ax2.annotate("", xy=(c1, delta), xytext=(c0, delta), zorder=4,
                     arrowprops=dict(arrowstyle="<|-|>", color=DARK_RED, lw=1, shrinkA=4, shrinkB=4, mutation_scale=9))
        assert abs((c1 - c0) - step) < 1e-9
        ax2.annotate(f"+{step:.1f}", ((c0 + c1) / 2, delta), textcoords="offset points", xytext=(0, 3),
                     ha="center", va="bottom", fontsize=9, color=DARK_RED)
    ax2.text(59, delta * 1.25, "5 %", ha="right", va="bottom", fontsize=9, color=GREY_TEXT)
    ax2.text(59, 1.4, "a bound above 1\nsays nothing", ha="right", va="bottom", fontsize=9, color=GREY_TEXT)
    ax2.set_xlim(5, 60); ax2.set_ylim(1e-6, 1e3)
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.set_title("(b) Chance that some rule looks perfect")
    ax2.set_xlabel("number of training points $n$")
    ax2.set_ylabel("probability (log scale)")
    fig.tight_layout()
    return fig


def fig_error_decomposition():
    """Section 2: thresholds at integers on five noisy points; true risk, training error and the excess-risk split."""
    xs = np.array([0.8, 1.9, 2.7, 3.4, 5.1])
    ys = np.array([0, 0, 1, 0, 1])
    flipped = (xs >= 2.5).astype(int) != ys
    assert list(np.flatnonzero(flipped)) == [3]                   # only the point at 3.4 carries a flipped label
    a = np.arange(7)
    R = 0.1 + 0.8 * np.abs(a - 2.5) / 6
    grid = np.linspace(0, 6, 600_001)[:-1] + 0.5e-5               # midpoints: the same risk by direct averaging
    for t in a:
        disagree = (grid >= t) != (grid >= 2.5)
        assert abs(np.mean(np.where(disagree, 0.9, 0.1)) - R[t]) < 1e-4
    for t, g in [(2, 0.167), (3, 0.167), (1, 0.3), (4, 0.3), (0, 0.433), (5, 0.433)]:
        check(R[t], g, 5e-4)
    Rhat = np.array([np.mean((xs >= t).astype(int) != ys) for t in a])
    assert np.allclose(Rhat * 5, [3, 2, 1, 2, 1, 1, 2])
    ties = np.flatnonzero(Rhat == Rhat.min())
    assert list(ties) == [2, 4, 5]
    pick, R_star, R_best = 4, 0.1, R.min()
    approx = check(R_best - R_star, 0.067, 5e-4)
    est = check(R[pick] - R_best, 0.133, 5e-4)
    check(approx + est, 0.2, 1e-12)
    gaps = np.abs(R - Rhat)
    check(gaps.max(), 0.233, 5e-4)                                 # the largest gap, at h_3 and h_5
    assert list(np.flatnonzero(np.isclose(gaps, gaps.max()))) == [3, 5]
    assert est <= 2 * gaps.max()                                   # Section 2's inequality: 0.133 <= 2 x 0.233

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.4), gridspec_kw={"height_ratios": [1, 1.65]})

    # (a) the sample, the noise level, the Bayes boundary and the threshold ERM picked
    ax1.plot([0, 2.5], [0.1, 0.1], color=GREY, lw=6, alpha=0.4, solid_capstyle="butt")
    ax1.plot([2.5, 6], [0.9, 0.9], color=GREY, lw=6, alpha=0.4, solid_capstyle="butt")
    ax1.text(0.05, 0.19, "$P(y = 1 \\mid x) = 0.1$", fontsize=9, color=GREY_TEXT, va="bottom")
    ax1.text(2.6, 0.81, "$P(y = 1 \\mid x) = 0.9$", fontsize=9, color=GREY_TEXT, va="top")
    ax1.axvline(2.5, color="k", ls="--", lw=1)
    ax1.text(2.42, 1.2, "Bayes boundary 2.5", fontsize=9, ha="right", va="center")
    ax1.plot([0, pick, pick, 6], [0, 0, 1, 1], color="C1", lw=2, zorder=3)
    ax1.text(pick + 0.1, 0.5, "ERM pick $h_4$:\npredict 1 for $x \\geq 4$\n(tied with $h_2$ and $h_5$)",
             fontsize=9, color=DARK_ORANGE, va="center")
    for x_, y_, f in zip(xs, ys, flipped):
        ax1.plot(x_, y_, "o", ms=9, mfc="white" if f else "C0", mec="C0", mew=2, zorder=5)
    leader(ax1, (3.4, 0), (3.15, 0.45), "flipped label", color="C0", ha="center")   # box clear of the 2.5 line
    ax1.set_xlim(-0.2, 6.2); ax1.set_ylim(-0.3, 1.38)
    ax1.set_xticks(a); ax1.set_yticks([0, 1])
    ax1.set_title("(a) Five training points and the threshold ERM picks")
    ax1.set_xlabel("input $x$"); ax1.set_ylabel("label $y$")

    # (b) true risk (V-shaped) and training error of the seven thresholds
    ag = np.linspace(0, 6, 601)
    ax2.plot(ag, 0.1 + 0.8 * np.abs(ag - 2.5) / 6, color="C0", lw=1, alpha=0.8, zorder=2)
    for t in a:
        ax2.plot([t, t], [min(R[t], Rhat[t]), max(R[t], Rhat[t])], color=GREY, lw=1.2, alpha=0.6, zorder=1)
    ax2.plot(a, R, "o", color="C0", ms=7, zorder=4, label="true risk $R(h_a) = 0.1 + 0.8\\,|a - 2.5|/6$")
    ax2.plot(a, Rhat, "s", mfc="white", mec="C1", mew=1.6, ms=8, zorder=4,
             label="training error $\\hat R_S(h_a)$ on the five points")
    ax2.plot(ties, Rhat[ties], "o", mfc="none", mec="k", ms=16, mew=1.1, zorder=4, label="ERM ties: training error 1/5")
    ax2.plot([], [], color=GREY, lw=1.2, alpha=0.6, label=f"gap $|R - \\hat R_S|$ (largest {gaps.max():.3f})")
    xr = 6.62                                                      # the ruler, just outside the plotting area
    for yv, ls, x0 in [(R_star, ":", -0.2), (R_best, "--", -0.2), (R[pick], ":", pick)]:
        ax2.plot([x0, xr + 0.08], [yv, yv], color=GREY, ls=ls, lw=1, clip_on=False, zorder=1)
    ax2.text(-0.1, R_star + 0.006, "Bayes risk $R^* = 0.1$", fontsize=9, color=GREY_TEXT, va="bottom")
    ax2.text(-0.1, R_best + 0.006, f"best in class {R_best:.3f}", fontsize=9, color=GREY_TEXT, va="bottom")
    ax2.text(pick + 0.12, R[pick] - 0.008, "ERM\npick $h_4$", fontsize=9, color=DARK_ORANGE, ha="left",
             va="top")                                             # two lines: clear of the a = 5 connector
    for lo, hi, txt in [(R_star, R_best, f"approximation\n{approx:.3f}"), (R_best, R[pick], f"estimation\n{est:.3f}")]:
        ax2.annotate("", xy=(xr, hi), xytext=(xr, lo), annotation_clip=False,
                     arrowprops=dict(arrowstyle="<|-|>", color="k", lw=1, shrinkA=0, shrinkB=0, mutation_scale=9))
        ax2.text(xr + 0.12, (lo + hi) / 2, txt, fontsize=9, va="center", clip_on=False)
    xb = xr + 1.48                                                 # a bracket spanning both arrows
    ax2.plot([xb - 0.06, xb, xb, xb - 0.06], [R_star, R_star, R[pick], R[pick]], color="k", lw=1, clip_on=False)
    ax2.text(xb + 0.08, (R_star + R[pick]) / 2, f"excess\nrisk\n{approx + est:.1f}", fontsize=9, va="center",
             clip_on=False)
    ax2.set_xlim(-0.2, 6.2); ax2.set_ylim(0.05, 0.69)
    ax2.set_xticks(a); ax2.set_xticklabels([f"{t}\n$h_{t}$" for t in a])
    ax2.legend(loc="upper center", fontsize=8.5, framealpha=0.95)
    ax2.set_title("(b) True risk and training error of the thresholds $h_0, \\dots, h_6$")
    ax2.set_xlabel("threshold $a$ (the same number line as the input $x$ above)")
    ax2.set_ylabel("error rate")
    fig.tight_layout()
    return fig


def fig_tail_bounds():
    """Section 3: the exact Binomial tail of a test accuracy against Chebyshev and Hoeffding, on the guide's two cases."""
    p, var = 0.8, 0.8 * 0.2                                        # true accuracy and the variance of one 0/1 term
    n1, t1, n2, t2 = 100, 0.1, 1000, 0.05
    lo1, hi1 = stats.binom.cdf(70, n1, p), stats.binom.sf(89, n1, p)          # |k - 80| >= 10
    exact1 = check(lo1 + hi1, 0.017, 5e-4)
    check(lo1, 0.0112, 5e-5); check(hi1, 0.0057, 5e-5)
    exact2 = check(stats.binom.cdf(750, n2, p) + stats.binom.sf(849, n2, p), 0.0001, 1e-5)
    check(exact2, 0.000095, 5e-7)                                  # the caption's and the label's 0.000095
    cheb = lambda u: var / u                                      # noqa: E731  with u = n t^2
    hoef = lambda u: 2 * np.exp(-2 * u)                           # noqa: E731
    u1, u2 = n1 * t1 ** 2, n2 * t2 ** 2
    check(cheb(u1), 0.16, 1e-12); check(hoef(u1), 0.27, 5e-3)
    check(cheb(u2), 0.064, 1e-12); check(hoef(u2), 0.0135, 5e-5)
    check(np.log(40) / (2 * 0.02 ** 2), 4611.1, 0.05)               # the sample sizes of the worked example
    check(1 / (4 * 0.05 * 0.02 ** 2), 12_500, 1e-6)
    check(1.96 ** 2 * 0.25 / 0.02 ** 2, 2401, 0.5)
    cross = brentq(lambda u: cheb(u) - hoef(u), 0.5, 3)          # 1.448: Hoeffding is tighter to the right
    check(cross, 1.45, 5e-3)
    cross_low = brentq(lambda u: cheb(u) - hoef(u), 0.01, 0.5)   # 0.097: the second crossing, where both exceed 1
    check(cross_low, 0.1, 5e-3); assert cheb(cross_low) > 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7))

    # (a) the Binomial(100, 0.8) distribution of the measured accuracy; the far tails in red
    k = np.arange(n1 + 1)
    pmf = stats.binom.pmf(k, n1, p)
    tail = np.abs(k - 80) >= 10
    ax1.bar(k[~tail] / n1, pmf[~tail], width=0.008, color="C0", alpha=0.75, lw=0)
    ax1.bar(k[tail] / n1, pmf[tail], width=0.008, color="C3", lw=0)
    ax1.axvline(p, color="k", ls="--", lw=1)
    ax1.text(p + 0.005, 0.104, "true accuracy 0.8", fontsize=9, va="bottom")
    leader(ax1, (0.685, 0.004), (0.67, 0.05), f"accuracy $\\leq$ 0.70:\nprobability {lo1:.4f}",
           color=DARK_RED, ha="center", relpos=(0.5, 0.0))                       # both labels inside the frame
    leader(ax1, (0.915, 0.0025), (0.93, 0.05), f"accuracy $\\geq$ 0.90:\nprobability {hi1:.4f}",
           color=DARK_RED, ha="center", relpos=(0.5, 0.0))
    ax1.text(0.605, 0.112, f"off by 0.1 or more:\nexact {exact1:.3f}\nChebyshev $\\leq$ {cheb(u1):.2f}\n"
             f"Hoeffding $\\leq$ {hoef(u1):.2f}", fontsize=9, va="top", bbox=CARD, zorder=6)
    ax1.set_xlim(0.6, 1.0); ax1.set_ylim(0, 0.122)
    ax1.set_title("(a) $n = 100$ test examples, true accuracy 0.8")
    ax1.set_xlabel("measured test accuracy"); ax1.set_ylabel("probability")

    # (b) both bounds against n t^2; the exact tails of the two worked cases as black dots
    u = np.linspace(0.01, 4, 800)
    ax2.plot(u, cheb(u), ls=":", color="C0", lw=2, label="Chebyshev $0.16/(nt^2)$")
    ax2.plot(u, hoef(u), ls="--", color="C1", lw=2, label="Hoeffding $2e^{-2nt^2}$")
    ax2.plot([u1, u2], [exact1, exact2], "o", color="k", ms=6.5, zorder=5, label="exact Binomial tail")
    ax2.set_yscale("log")
    ax2.axhline(1, color=GREY, lw=1)
    ax2.text(3.95, 1.25, "a bound above 1 says nothing", fontsize=8.5, color=GREY_TEXT, ha="right", va="bottom")
    ax2.axvline(cross, color=GREY, ls=":", lw=1.2)
    ax2.text(cross - 0.06, 1.3e-3, "Chebyshev\ntighter", fontsize=8.5, color=GREY_TEXT, ha="right", va="center")
    ax2.text(cross + 0.06, 1.3e-3, "Hoeffding\ntighter", fontsize=8.5, color=GREY_TEXT, ha="left", va="center")
    ax2.text(cross + 0.05, 0.8, f"$nt^2 = {cross:.2f}$", fontsize=8.5, color=GREY_TEXT, ha="left",
             va="top")                                                      # just under the y = 1 line
    for uu, ex, txt, va in [(u1, exact1, f"$n = 100$, $t = 0.1$:\nexact {exact1:.3f}", "top"),
                            (u2, exact2, f"$n = 1{{,}}000$, $t = 0.05$:\nexact {exact2:.6f}", "center")]:
        ax2.plot([uu, uu], [ex, max(cheb(uu), hoef(uu))], color=GREY, lw=0.8, zorder=1)
        ax2.plot(uu, cheb(uu), "o", mfc="white", mec="C0", mew=1.4, ms=5, zorder=5)
        ax2.plot(uu, hoef(uu), "o", mfc="white", mec="C1", mew=1.4, ms=5, zorder=5)
        ax2.annotate(txt, (uu, ex), textcoords="offset points", xytext=(7, -2 if va == "top" else 0), fontsize=8.5,
                     va=va, bbox=WHITE_BOX, zorder=6)                    # the nt^2 = 1.45 line passes behind
    ax2.annotate(f"{cheb(u2):.3f}", (u2, cheb(u2)), textcoords="offset points", xytext=(5, 3), fontsize=8.5, color="C0")
    ax2.annotate(f"{hoef(u2):.4f}", (u2, hoef(u2)), textcoords="offset points", xytext=(6, 2), fontsize=8.5,
                 color=DARK_ORANGE, va="bottom")                                 # above the falling dashed line
    ax2.set_xlim(0, 4); ax2.set_ylim(3e-5, 3)
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.set_title("(b) The two bounds against $nt^2$")
    ax2.set_xlabel("$nt^2$ (sample size times squared tolerance)")
    ax2.set_ylabel("$P(|\\mathrm{accuracy} - 0.8| \\geq t)$, log scale")
    fig.tight_layout()
    return fig


def fig_union_and_winners_curse():
    """Section 4: the price of m hypotheses, the best-of-m distribution, and the winner re-scored on fresh data."""
    eps, delta, n_val, acc = 0.02, 0.05, 1000, 0.8
    hoef_n = lambda m: np.log(2 * m / delta) / (2 * eps ** 2)      # noqa: E731  Hoeffding + union bound
    cheb_n = lambda m: m / (4 * delta * eps ** 2)                  # noqa: E731  Chebyshev (variance <= 1/4) + union
    check(hoef_n(1), 4611.1, 0.05)
    check(np.log(2 * 4000 / delta), 11.98, 5e-3)
    check(hoef_n(4000), 14_979, 0.5)                               # the 4,000 decision stumps
    check(np.sqrt(np.log(2 * 4000 / delta) / 2000), 0.077, 5e-4)
    check(np.sqrt(np.log(2 / delta) / 2000), 0.043, 5e-4)
    check(cheb_n(1), 12_500, 1e-6)
    assert int(np.ceil(hoef_n(1e6))) == 21_881                     # a million hypotheses
    check(cheb_n(4000), 5e7, 1e-3)                                 # Chebyshev for the stumps: 5 x 10^7
    emax = {mm: expected_max_std_normal(mm) for mm in (2, 5, 10, 50, 100)}
    for mm, g in zip(emax, (0.56, 1.16, 1.54, 2.25, 2.51)):
        check(emax[mm], g, 5e-3)
    se = check(np.sqrt(acc * (1 - acc) / n_val), 0.0126, 5e-5)
    check(emax[10] * se, 0.019, 5e-4)                              # best of 10 looks 1.9 points better
    check(emax[100] * se, 0.032, 5e-4)                             # best of 100: about 3.2 points
    env = lambda m: np.sqrt(np.log(m / delta) / (2 * n_val))       # noqa: E731  one-sided union envelope
    check(env(10), 0.051, 5e-4)                                    # 0.0515 (the guide prints 0.051)
    check(env(100), 0.062, 5e-4)

    rng = np.random.default_rng(15)                                # winners of 10 equally good models
    reps = 300
    val = rng.binomial(n_val, acc, size=(reps, 10)) / n_val
    best = val.max(axis=1)
    fresh = rng.binomial(n_val, acc, size=reps) / n_val
    assert abs(best.mean() - acc - emax[10] * se) < 0.002 and abs(fresh.mean() - acc) < 0.002
    check(best.mean(), 0.819, 5e-4); check(fresh.mean(), 0.800, 5e-4)          # the caption's simulated averages
    check(100 * (best.mean() - fresh.mean()), 1.9, 0.05)
    check(np.mean(fresh < best), 0.9, 0.02)                                     # "about 90 % of the dots"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.8, 3.75), gridspec_kw={"width_ratios": [1.1, 1.1, 1.0]})

    # (a) examples needed for +-0.02 at 95 % for all m hypotheses at once
    ms = np.logspace(0, 6, 200)
    ax1.plot(ms, hoef_n(ms), "--", color="C0", lw=1.8, label="Hoeffding + union")
    ax1.plot(ms, cheb_n(ms), ":", color="C1", lw=2, label="Chebyshev + union")
    for mm, off_h, ha_h, va_h, off_c, ha_c, va_c in [(1, (5, -3), "left", "top", (14, 3.5), "left", "center"),
                                                     (4000, (0, 5), "center", "bottom", (-5, 3), "right", "bottom"),
                                                     (1e6, (-4, 5), "right", "bottom", (-5, 3), "right", "bottom")]:
        h, c = int(np.ceil(hoef_n(mm))), cheb_n(mm)                # a sample size is a whole number: round up
        ax1.plot(mm, h, "o", color="C0", ms=5, zorder=5)
        ax1.plot(mm, c, "s", color="C1", ms=5, zorder=5)
        ax1.annotate(f"{h:,}", (mm, h), textcoords="offset points", xytext=off_h, ha=ha_h, va=va_h, fontsize=8.5,
                     color="C0")
        e = int(np.floor(np.log10(c)))
        txt = f"{c:,.0f}" if mm == 1 else f"${c / 10 ** e:.3g} \\times 10^{{{e}}}$"
        ax1.annotate(txt, (mm, c), textcoords="offset points", xytext=off_c, ha=ha_c, va=va_c, fontsize=8.5,
                     color=DARK_ORANGE)
    assert int(np.ceil(hoef_n(1))) == 4612 and int(np.ceil(hoef_n(4000))) == 14_979
    ax1.annotate("4,000 stumps", (4000, hoef_n(4000)), textcoords="offset points", xytext=(0, -6), ha="center",
                 va="top", fontsize=8.5, color=GREY_TEXT)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(0.6, 2e6); ax1.set_ylim(1e3, 1e11)
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.22), fontsize=8, handlelength=1.6)
    ax1.set_title("(a) The price of $m$ hypotheses")
    ax1.set_xlabel("number of hypotheses $m$ (log scale)")
    ax1.set_ylabel("examples for all $m$ within $\\pm 0.02$\n(95 % confidence, log scale)")

    # (b) the best validation score of m equally good models (normal approximation)
    x = np.linspace(0.755, 0.885, 1300)
    z = (x - acc) / se
    peak = 0.0
    for mm, col, tcol, ls in [(1, "C0", "C0", "-"), (10, "C1", DARK_ORANGE, "--"), (100, "C2", DARK_GREEN, "-.")]:
        dens = mm / se * stats.norm.pdf(z) * stats.norm.cdf(z) ** (mm - 1)
        peak = max(peak, dens.max())
        ax2.plot(x, dens, color=col, ls=ls, lw=1.8)
        i = int(np.argmax(dens))
        if mm == 1:
            ax2.annotate("one model", (x[i], dens[i]), textcoords="offset points", xytext=(-5, 1), ha="right",
                         va="bottom", fontsize=8.5, color=tcol)
            continue
        else:
            mean = acc + emax[mm] * se
            ax2.plot([mean, mean], [0, np.interp(mean, x, dens)], color=col, lw=1, ls=ls)
            txt = f"best of {mm}:\nmean +{100 * emax[mm] * se:.1f}"
        ax2.annotate(txt, (x[i], dens[i]), textcoords="offset points", xytext=(-4, 2) if mm == 10 else (0, 3),
                     ha="right" if mm == 10 else "center", va="bottom", fontsize=8.5, color=tcol)
    for mm in (10, 100):
        ax2.axvline(acc + env(mm), color="k", ls=":", lw=1.2)
        ax2.text(acc + env(mm) + 0.0013, 2, f"union bound, $m = {mm}$", rotation=90, fontsize=8, va="bottom",
                 color=GREY_TEXT)
    ax2.set_xlim(0.755, 0.885); ax2.set_ylim(0, 1.22 * peak)
    ax2.set_xticks([0.76, 0.78, 0.80, 0.82, 0.84, 0.86, 0.88])
    ax2.set_xticklabels(["0.76", "", "0.80", "", "0.84", "", "0.88"])
    ax2.set_title("(b) Best of $m$ equally good models")
    assert n_val == 1000                                           # the label writes 1{,}000: no gap after the comma
    ax2.set_xlabel(f"validation accuracy (each model truly {acc},\n$n = 1{{,}}000$ validation examples)")
    ax2.set_ylabel("probability density")

    # (c) the winner of 10 re-scored on a fresh test set
    lo_, hi_ = 0.75, 0.87
    ax3.plot([lo_, hi_], [lo_, hi_], "--", color="k", lw=1, zorder=2)
    ax3.text(0.757, 0.761, "equal scores", fontsize=8, rotation=45, rotation_mode="anchor", ha="left",
             va="bottom", color=GREY_TEXT)                                       # ends below the 0.80 line
    ax3.axhline(acc, color=GREY, lw=1.2, zorder=1)
    ax3.text(lo_ + 0.002, acc + 0.0015, "true\naccuracy 0.8", fontsize=8, va="bottom", color=GREY_TEXT)
    ax3.plot(best, fresh, "o", color="C0", ms=3.5, alpha=0.55, mew=0, zorder=3)
    mb, mf = best.mean(), fresh.mean()
    ax3.annotate("", xy=(mb, mf), xytext=(mb, mb), zorder=6,
                 arrowprops=dict(arrowstyle="-|>", color="C3", lw=1.8, shrinkA=0, shrinkB=4, mutation_scale=11))
    ax3.plot(mb, mb, "o", color="C3", ms=5, zorder=6)
    ax3.plot(mb, mf, "D", color="k", ms=6.5, zorder=6)
    ax3.text(0.7525, 0.8535, f"{reps} winners, on average:\n{mb:.3f} on validation (dot)\n"
             f"{mf:.3f} on fresh data (diamond)\n{100 * (mb - mf):.1f} points of optimism gone", fontsize=8,
             va="center", linespacing=1.1, zorder=6)                             # no box: it would hide the frame
    ax3.set_xlim(lo_, hi_); ax3.set_ylim(lo_, hi_); ax3.set_aspect("equal")
    ticks = [0.76, 0.78, 0.80, 0.82, 0.84, 0.86]
    ax3.set_xticks(ticks); ax3.set_yticks(ticks)
    ax3.set_xticklabels(["0.76", "", "0.80", "", "0.84", ""])
    ax3.set_title("(c) The winner of 10 on fresh data")
    ax3.set_xlabel("winner's validation accuracy"); ax3.set_ylabel("its accuracy on a fresh test set")
    ax3.set_anchor("N")                                                          # title level with (a) and (b)
    fig.tight_layout()
    return fig


def fig_shattering():
    """Section 5: the 8 labellings of 3 points for thresholds and intervals; why 4 points defeat lines, 5 rectangles."""
    pts = np.array([1.0, 2.0, 3.0])
    patterns = [tuple(int(c) for c in f"{i:03b}") for i in range(8)]            # 000 ... 111, x1 first
    cuts = [0.5, 1.5, 2.5, 3.5]                                                  # one cut in every gap
    thresholds = {tuple(int(x >= a) for x in pts) for a in cuts}
    intervals = {tuple(int(lo <= x <= hi) for x in pts) for lo in cuts for hi in cuts}
    assert thresholds == {(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)}           # Pi(3) = 4 = n + 1
    assert set(patterns) - intervals == {(1, 0, 1)} and len(intervals) == 7     # Pi(3) = 7

    def line_dichotomies(P):
        """Every labelling of the points P that a line w.x + b can produce (fine sweep over directions)."""
        found = set()
        for th in np.linspace(0, 2 * np.pi, 7201)[:-1] + 1e-4:
            proj = P @ np.array([np.cos(th), np.sin(th)])
            srt = np.sort(proj)
            for b in np.r_[srt[0] - 1, (srt[:-1] + srt[1:]) / 2, srt[-1] + 1]:
                found.add(tuple((proj > b).astype(int)))
        return found
    tri = np.array([(0, 0), (1, 0), (0.5, 0.9)])
    square = np.array([(2, 0), (3, 0), (3, 1), (2, 1)])
    assert len(line_dichotomies(tri)) == 8                                        # 3 points: shattered
    sq = line_dichotomies(square)
    assert len(sq) == 14 and (1, 0, 1, 0) not in sq and (0, 1, 0, 1) not in sq    # XOR is the missing pair

    def box_realises(P, lab):
        """A rectangle realises `lab` iff the bounding box of the positives contains no negative."""
        pos_, neg_ = P[np.array(lab) == 1], P[np.array(lab) == 0]
        if len(pos_) == 0:
            return True
        lo, hi = pos_.min(axis=0), pos_.max(axis=0)
        return not np.any(np.all((neg_ >= lo) & (neg_ <= hi), axis=1))
    diamond = np.array([(0, 1), (1, 0), (0, -1), (-1, 0)])
    assert all(box_realises(diamond, [int(c) for c in f"{i:04b}"]) for i in range(16))   # shattered
    five = np.array([(3, 1), (4, 0), (3, -1), (2, 0), (3.2, 0.1)])
    assert not box_realises(five, [1, 1, 1, 1, 0])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.8, 4.0), gridspec_kw={"width_ratios": [1.12, 1.1, 1.25]})

    # (a) the table of labellings
    cx = [0, 0.75, 1.5]
    col_thr, col_int = 3.0, 4.75
    for r, pat in enumerate(patterns):
        ax1.plot([cx[0] - 0.3, cx[-1] + 0.3], [r, r], color=GREY, lw=0.8, zorder=1)
        for c, bit in zip(cx, pat):
            (positives if bit else negatives)(ax1, (c, r), ms=8.5)
        for col, ok in [(col_thr, pat in thresholds), (col_int, pat in intervals)]:
            ax1.text(col, r, "yes" if ok else "no", ha="center", va="center", fontsize=9,
                     color="k" if ok else GREY_TEXT, fontweight="bold" if ok else "normal")
    r101 = patterns.index((1, 0, 1))
    ax1.add_patch(Rectangle((-0.42, r101 - 0.45), 5.87, 0.9, fc="none", ec="C3", lw=1.8, zorder=4))
    ax1.plot([-0.42, 5.45], [7.65, 7.65], color="k", lw=0.8)
    for col, cnt, vc in [(col_thr, len(thresholds), 1), (col_int, len(intervals), 2)]:
        ax1.text(col, 8.35, f"{cnt} of 8", ha="center", va="center", fontsize=9)
        ax1.text(col, 9.15, f"{vc}", ha="center", va="center", fontsize=9)
    handles = [Line2D([], [], marker="o", ls="none", color="C3", ms=8, label="label 1"),
               Line2D([], [], marker="o", ls="none", mfc="white", mec="k", mew=1.4, ms=8, label="label 0")]
    ax1.legend(handles=handles, loc="lower left", fontsize=8, handletextpad=0.2, borderpad=0.35, labelspacing=0.3,
               framealpha=1)
    ax1.set_xlim(-0.5, 5.52); ax1.set_ylim(9.6, -0.7)
    ax1.set_xticks(cx + [col_thr, col_int]); ax1.set_xticklabels(["$x_1$", "$x_2$", "$x_3$", "threshold", "interval"])
    ax1.set_yticks(list(range(8)) + [8.35, 9.15])
    ax1.set_yticklabels(["".join(map(str, pt)) for pt in patterns] + ["realised", "VC dimension"])
    ax1.tick_params(length=0, labelsize=9); ax1.grid(False)
    ax1.set_title("(a) The 8 labellings of 3 points")
    ax1.set_xlabel("point ($x_1 < x_2 < x_3$) / class"); ax1.set_ylabel("labelling")

    # (b) lines: one labelling of 3 points cut by a line; the XOR square defeats every line
    ax2.add_patch(Polygon([(-0.6, 1.05), (-0.6, -0.55), (1.0, -0.55)], closed=True, fc="C3", alpha=0.10, lw=0))
    ax2.plot([-0.6, 1.0], [1.05, -0.55], color="C0", lw=2)
    positives(ax2, tri[:1]); negatives(ax2, tri[1:])
    ax2.plot(*square[[0, 2]].T, color="C3", lw=2, zorder=2)
    ax2.plot(*square[[1, 3]].T, color="k", lw=1.6, ls="--", zorder=2)
    positives(ax2, square[[0, 2]]); negatives(ax2, square[[1, 3]])
    ax2.plot(2.5, 0.5, "D", mfc="white", mec="k", mew=1.3, ms=6.5, zorder=6)    # the crossing point
    ax2.axvline(1.5, color=GREY, lw=0.8)
    ax2.text(0.45, 1.9, "3 points: all 8\nlabellings work", ha="center", va="top", fontsize=8.5)
    ax2.text(2.5, 1.9, "4 points: XOR\ncannot be split", ha="center", va="top", fontsize=8.5)
    ax2.set_xlim(-0.6, 3.5); ax2.set_ylim(-0.55, 1.98); ax2.set_aspect("equal")
    ax2.set_xticks([0, 1, 2, 3]); ax2.set_yticks([0, 1])
    ax2.set_title("(b) Lines: 3 points yes, 4 points no")
    ax2.set_xlabel("$x_1$"); ax2.set_ylabel("$x_2$")

    # (c) rectangles: the hardest labelling of the diamond; five points where the box traps the middle one
    ax3.add_patch(Rectangle((-0.15, -1.15), 0.3, 2.3, fc=to_rgba("C0", 0.15), ec="C0", lw=1.4, zorder=2))  # solid edge
    positives(ax3, diamond[[0, 2]]); negatives(ax3, diamond[[1, 3]])
    ax3.add_patch(Rectangle((2, -1), 2, 2, fc="none", ec=GREY, lw=1.4, ls="--", zorder=2))
    positives(ax3, five[:4]); negatives(ax3, five[4:])
    ax3.axvline(1.5, color=GREY, lw=0.8)
    ax3.text(0, 2.5, "4 points: even the\nhardest labelling\nworks", ha="center", va="top", fontsize=8.5)
    ax3.text(3, 2.5, "5 points: the box\naround the + points\ntraps the − point", ha="center", va="top",
             fontsize=8.5)
    ax3.set_xlim(-1.45, 4.45); ax3.set_ylim(-1.45, 2.58); ax3.set_aspect("equal")
    ax3.set_xticks([-1, 0, 1, 2, 3, 4]); ax3.set_yticks([-1, 0, 1])
    ax3.set_title("(c) Rectangles: 4 points yes, 5 points no")
    ax3.set_xlabel("$x_1$"); ax3.set_ylabel("$x_2$")
    ax2.set_anchor("N"); ax3.set_anchor("N")                                     # all three titles on one line
    fig.tight_layout()
    return fig


def fig_pac_guarantees():
    """Section 6: realisable intervals (two slivers), guarantees against reality, and the stumps' price list."""
    H, eps, delta = 4000, 0.05, 0.05
    real_n = lambda e, d=delta: (np.log(H) + np.log(1 / d)) / e                 # noqa: E731
    agn_n = lambda e, d=delta: 2 * np.log(2 * H / d) / e ** 2                  # noqa: E731
    check(np.log(H), 8.29, 5e-3); check(np.log(1 / delta), 3.00, 5e-3)
    check(real_n(eps), 226, 0.5)
    check(np.log(2 * H / delta), 11.98, 5e-3)
    check(agn_n(eps), 9586.3, 0.05)                                              # so n = 9,587
    check(agn_n(eps, 0.001), 12_716, 0.5)
    # a sample size is a whole number: round up (226, 9,587 and 12,716 are what panel (c) prints)
    assert [int(np.ceil(v)) for v in (real_n(eps), agn_n(eps), agn_n(eps, 0.001))] == [226, 9587, 12_716]
    check(agn_n(0.1), 2400, 5)                                                   # "about 2,400"
    check(np.log(2 * H / 0.001), 15.9, 0.05)
    check(np.log(2 * H / 0.001) / np.log(2 * H / delta), 4 / 3, 0.01)            # "a third more data"
    ratio = check(agn_n(eps) / real_n(eps), 42, 0.5)                             # 42.46: "42 times", "forty times more"
    real_guar = lambda n: 2 / n * np.log(2 / delta)                              # noqa: E731  intervals, realisable
    vc_bound = lambda n, d=2: np.sqrt(2 * d * np.log(np.e * n / d) / n) + np.sqrt(np.log(1 / delta) / (2 * n))  # noqa: E731
    n_real = check(2 / eps * np.log(2 / delta), 150, 3)                          # "about 150" (147.6)
    check(n_real, 148, 0.5)                                                      # the caption's and the label's 148
    n_vc = check(brentq(lambda n: vc_bound(n) - eps, 1e3, 1e6), 23_500, 0.5)     # "roughly 23,500" (23,500.1)
    check(vc_bound(1000, 3), 0.24, 5e-3)                                         # Section 5: d = 3 at n = 1,000
    mean_err = lambda n: 2 * (1 - 0.6 ** (n + 1)) / (n + 1) - 0.4 * 0.6 ** n     # noqa: E731  exact, about 2/(n+1)
    check(mean_err(1000), 0.002, 5e-5)                                           # "closer to 0.002"

    pos = np.array([0.39, 0.47, 0.55, 0.61]); neg = np.array([0.04, 0.16, 0.27, 0.74, 0.85, 0.95])
    assert np.all((pos >= 0.3) & (pos <= 0.7)) and not np.any((neg >= 0.3) & (neg <= 0.7))
    lo, hi = pos.min(), pos.max()
    sliver_l, sliver_r = lo - 0.3, 0.7 - hi
    err10 = sliver_l + sliver_r
    assert abs(err10 - 0.18) < 1e-12 and abs(err10 - 2 / 11) < 0.005           # about 2/(n + 1) for n = 10
    n_pts = len(pos) + len(neg)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 3.7), gridspec_kw={"width_ratios": [1.3, 1, 1]})

    # (a) ten points, the target interval and the tightest interval around the positives
    ax1.axvspan(0.3, 0.7, color="C0", alpha=0.12, lw=0)
    ax1.text(0.5, 0.93, "target interval [0.3, 0.7]", ha="center", va="center", fontsize=9, color="C0")
    for x0, w in [(0.3, sliver_l), (hi, sliver_r)]:
        ax1.add_patch(Rectangle((x0, -0.13), w, 0.26, fc="C3", alpha=0.35, ec="C3", lw=1, hatch="////", zorder=2))
    ax1.plot([lo, hi], [0.42, 0.42], color="C1", lw=3, solid_capstyle="butt")
    for xe in (lo, hi):
        ax1.plot([xe, xe], [0.34, 0.50], color="C1", lw=2)
        ax1.plot([xe, xe], [0.13, 0.34], color="C1", lw=0.8, ls=":")
    ax1.text(0.5, 0.56, f"tightest interval [{lo:.2f}, {hi:.2f}]", ha="center", va="bottom", fontsize=9,
             color=DARK_ORANGE)
    ax1.axhline(0, color=GREY, lw=0.8, zorder=1)
    positives(ax1, np.c_[pos, np.zeros(4)], ms=8); negatives(ax1, np.c_[neg, np.zeros(6)], ms=8)
    ax1.text(0.5, -0.3, f"missed slivers: error {sliver_l:.2f} + {sliver_r:.2f} = {err10:.2f}", ha="center",
             va="top", fontsize=9, color=DARK_RED)
    ax1.text(0.5, -0.56, "a sliver of width $w$ gets no point\nwith probability $(1 - w)^n$", ha="center",
             va="top", fontsize=9)
    ax1.set_xlim(0, 1); ax1.set_ylim(-0.95, 1.05); ax1.set_yticks([])
    ax1.set_title(f"(a) Realisable intervals, $n = {n_pts}$:\nthe error is two slivers")
    ax1.set_xlabel("input $x$"); ax1.set_ylabel("sample")

    # (b) intervals: mean error, the realisable guarantee for this class (a bound) and the VC bound against n
    n = np.logspace(1, 5, 300)
    ax2.plot(n, mean_err(n), color="C0", lw=2, label="mean error $\\approx 2/(n+1)$")
    ax2.plot(n, real_guar(n), "--", color="C1", lw=1.8, label="guarantee $(2/n)\\ln(2/\\delta)$")
    ax2.plot(n, vc_bound(n), ":", color="C2", lw=2.2, label="VC bound, $d = 2$")
    ax2.axhline(eps, color=GREY, lw=1)
    ax2.plot([n_real, n_vc], [eps, eps], "o", color="k", ms=5.5, zorder=5)
    ax2.annotate(f"{n_real:.0f}", (n_real, eps), textcoords="offset points", xytext=(4, 3), ha="left", va="bottom",
                 fontsize=8.5)                                                   # clear of the solid mean-error line
    ax2.annotate(f"{n_vc:,.0f}", (n_vc, eps), textcoords="offset points", xytext=(-4, -4), ha="right", va="top",
                 fontsize=8.5)                                                   # below-left: inside the frame
    ax2.text(11.5, eps / 1.15, "0.05", fontsize=8.5, color=GREY_TEXT, ha="left", va="top")   # under the line
    ax2.plot(1000, mean_err(1000), "o", color="C0", ms=5.5, zorder=5)
    ax2.annotate(f"actual {mean_err(1000):.3f}\nat $n = 1{{,}}000$", (1000, mean_err(1000)),
                 textcoords="offset points", xytext=(-6, -4), ha="right", va="top", fontsize=8.5, color="C0")
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlim(10, 1.2e5); ax2.set_ylim(1e-5, 1.5)
    ax2.legend(loc="lower left", fontsize=8)
    ax2.set_title("(b) Intervals: guarantees\nagainst reality")
    ax2.set_xlabel("training-set size $n$"); ax2.set_ylabel("error")

    # (c) the 4,000 stumps: realisable against agnostic, and the cheap price of confidence
    e = np.logspace(np.log10(0.02), np.log10(0.2), 200)
    ax3.plot(e, real_n(e), color="C0", lw=2, label="realisable, $\\delta = 0.05$")
    ax3.plot(e, agn_n(e), "--", color="C1", lw=1.8, label="agnostic, $\\delta = 0.05$")
    ax3.plot(e, agn_n(e, 0.001), ":", color="C1", lw=2, label="agnostic, $\\delta = 0.001$")
    for val, col, off, ha, va in [(real_n(eps), "C0", (5, 3), "left", "bottom"),
                                  (agn_n(eps), DARK_ORANGE, (-5, -3), "right", "top"),
                                  (agn_n(eps, 0.001), DARK_ORANGE, (5, 3), "left", "bottom")]:
        ax3.plot(eps, val, "o", color="k", ms=4.5, zorder=5)
        ax3.annotate(f"{int(np.ceil(val)):,}", (eps, val), textcoords="offset points", xytext=off, ha=ha, va=va,
                     fontsize=8.5, color=col)                                    # rounded up, like every sample size
    ax3.annotate("", xy=(eps, agn_n(eps)), xytext=(eps, real_n(eps)),
                 arrowprops=dict(arrowstyle="<|-|>", color="k", lw=0.9, shrinkA=5, shrinkB=5, mutation_scale=9))
    ax3.text(eps * 1.08, np.sqrt(agn_n(eps) * real_n(eps)), f"{ratio:.0f} times", fontsize=8.5, va="center")
    gain = np.log(2 * H / 0.001) / np.log(2 * H / delta) - 1
    leader(ax3, (0.1, agn_n(0.1, 0.001)), (0.062, 6.5e4), f"$\\delta$ from 0.05 to 0.001\n(50 times smaller):\n"
           f"+{100 * gain:.0f} % data", color=DARK_ORANGE, fontsize=8, ha="left", relpos=(0.3, 0.0))
    ax3.set_xscale("log"); ax3.set_yscale("log")
    ax3.set_xticks([0.02, 0.05, 0.1, 0.2]); ax3.set_xticklabels(["0.02", "0.05", "0.1", "0.2"])
    ax3.xaxis.set_minor_formatter(plt.NullFormatter())
    ax3.set_xlim(0.02, 0.2); ax3.set_ylim(10, 2e5)
    ax3.legend(loc="lower left", fontsize=8)
    ax3.set_title("(c) 4,000 stumps:\nexamples needed")
    ax3.set_xlabel("tolerated error $\\varepsilon$"); ax3.set_ylabel("examples $n$ (log scale)")
    fig.tight_layout()
    along_loglog(ax2, real_guar, 1.6e4, "slope $-1$", color=DARK_ORANGE, offset=(0, 3))   # above the dashed line
    along_loglog(ax2, vc_bound, 2.2e3, "slope $-1/2$", color=DARK_GREEN, offset=(0, 4))
    return fig


def fig_margin_and_early_stopping():
    """Section 7: the same ten points separated with margin 0.2 and 0.5; the early-stopping and ridge filters."""
    pos = np.array([(-0.6, 0.6), (0.1, 0.5), (0.55, 0.65), (0.3, 0.9), (-0.25, 0.85)])
    neg = np.array([(-0.5, -0.7), (0.2, -0.5), (0.65, -0.55), (-0.1, -0.9), (-0.75, -0.55)])
    X, y = np.vstack([pos, neg]), np.r_[np.ones(5), -np.ones(5)]
    r = 1.0
    assert np.linalg.norm(X, axis=1).max() <= r                                  # normalised inputs
    w_of = lambda phi: np.array([np.sin(phi), np.cos(phi)])                      # noqa: E731  unit normal
    margins = lambda phi: y * (X @ w_of(phi))                                    # noqa: E731
    phis = np.linspace(-np.pi, np.pi, 72_001)
    best = max(phis, key=lambda f: margins(f).min())
    assert abs(best) < 1e-9 and abs(margins(0.0).min() - 0.5) < 1e-12            # the widest margin: 0.5, w = (0, 1)
    phi02 = brentq(lambda f: margins(f).min() - 0.2, 0.01, 0.8)                  # tilted until the margin is 0.2
    n, delta = 1000, 0.05
    conf = check(np.sqrt(np.log(1 / delta) / (2 * n)), 0.039, 5e-4)
    cases = []
    for rho, phi in [(0.2, phi02), (0.5, 0.0)]:
        cap = (r / rho) ** 2
        cases.append((rho, phi, cap, 2 * np.sqrt(cap / n)))
    check(cases[0][2], 25, 1e-9); check(cases[0][3], 0.316, 5e-4)
    check(cases[1][2], 4, 1e-9); check(cases[1][3], 0.126, 1e-3)
    check(cases[0][3] + conf, 0.355, 5e-4); check(cases[1][3] + conf, 0.165, 5e-4)   # the total slacks
    gd = lambda s2, et: 1 - np.exp(-et * s2)                                     # noqa: E731
    ridge = lambda s2, et: s2 / (s2 + 1 / et)                                    # noqa: E731
    for s2, g_gd, g_r in [(1, 0.99995, 0.909), (0.1, 0.632, 0.5), (0.01, 0.095, 0.091)]:
        check(gd(s2, 10), g_gd, 5e-4); check(ridge(s2, 10), g_r, 5e-4)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10, 3.75), gridspec_kw={"width_ratios": [1, 1, 1.25]})

    # (a), (b) the separating line, its band of half-width rho, the binding points
    th = np.linspace(0, 2 * np.pi, 400)
    L = 1.6
    for ax, (rho, phi, cap, slack), tag in [(ax1, cases[0], "a"), (ax2, cases[1], "b")]:
        w = w_of(phi)
        d = np.array([w[1], -w[0]])                                              # direction of the line
        band = np.array([-L * d - rho * w, L * d - rho * w, L * d + rho * w, -L * d + rho * w])
        ax.add_patch(Polygon(band, closed=True, fc="C0", alpha=0.15, lw=0, zorder=1))
        for s in (-1, 1):
            ax.plot(*np.array([-L * d + s * rho * w, L * d + s * rho * w]).T, color="C0", ls=":", lw=1.2, zorder=1)
        ax.plot(*np.array([-L * d, L * d]).T, color="k", lw=1.6, zorder=2)
        ax.plot(r * np.cos(th), r * np.sin(th), color=GREY, lw=1, zorder=1)
        positives(ax, pos, ms=7.5); negatives(ax, neg, ms=7.5)
        mg = margins(phi)
        binding = X[np.abs(mg - mg.min()) < 1e-9]
        assert abs(mg.min() - rho) < 1e-9 and len(binding) == (1 if tag == "a" else 2)
        ax.plot(binding[:, 0], binding[:, 1], "o", mfc="none", mec="k", ms=15, mew=1.1, zorder=6)
        foot = -0.4 * d                                                          # a point on the line, clear of data
        ax.annotate("", xy=foot + rho * w, xytext=foot, zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=9))
        if tag == "a":                                                           # the 0.2 band is too thin for a box:
            ax.annotate(f"$\\rho = {rho}$", foot + rho * w / 2 - 0.3 * d, ha="center", va="center", fontsize=9,
                        rotation=np.degrees(np.arctan2(d[1], d[0])), rotation_mode="anchor", zorder=7)  # along it
        else:
            ax.annotate(f"$\\rho = {rho}$", foot + rho * w / 2, textcoords="offset points", xytext=(-4, 0),
                        ha="right", va="center", fontsize=9, bbox=WHITE_BOX, zorder=7)
        ax.text(1.06, -1.06, "$r = 1$", fontsize=8.5, color=GREY_TEXT, ha="right", va="bottom")
        ax.text(0, -1.25, f"bound slack at $n = 1{{,}}000$:\n${slack:.3f} + {conf:.3f} = {slack + conf:.3f}$",
                ha="center", va="top", fontsize=8.5, bbox=CARD)
        ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.68, 1.12); ax.set_aspect("equal")
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
        ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax1.set_title(f"(a) Margin {cases[0][0]}: capacity {cases[0][2]:.0f}")
    ax2.set_title(f"(b) Margin {cases[1][0]}: capacity {cases[1][2]:.0f}")

    # (c) gradient-descent filter after eta*t = 10 against the ridge filter with lambda = 0.1
    s2 = np.logspace(-3, 1, 400)
    ax3.plot(s2, gd(s2, 10), color="C0", lw=2, label="GD, $\\eta t = 10$: $1 - e^{-10\\sigma^2}$")
    ax3.plot(s2, ridge(s2, 10), "--", color="C1", lw=2, label="ridge: $\\sigma^2/(\\sigma^2 + 0.1)$")
    ax3.plot(s2, gd(s2, 100), color="C0", lw=1.4, alpha=0.35)
    ax3.plot(s2, ridge(s2, 100), "--", color="C1", lw=1.4, alpha=0.35)
    ax3.plot([], [], color="C0", alpha=0.35, lw=1.4, label="faint: $\\eta t = 100$, $\\lambda = 0.01$")
    ax3.axvline(0.1, color=GREY, ls=":", lw=1.2)
    ax3.text(0.107, 0.33, "$\\sigma^2 = 1/(\\eta t) = 0.1$", fontsize=8.5, color=GREY_TEXT, va="bottom")
    pts = np.array([1, 0.1, 0.01])
    ax3.plot(pts, ridge(pts, 10), "s", mfc="white", mec="C1", mew=1.5, ms=7.5, zorder=5)
    ax3.plot(pts, gd(pts, 10), "o", color="C0", ms=5, zorder=6)                  # on top: visible inside the square at 0.01
    for s, offg, offr in [(1, (-3, 5), (6, -8)), (0.1, (-7, 2), (6, -6)), (0.01, (-6, 6), (6, -9))]:
        ax3.annotate(f"{gd(s, 10):.5f}" if s == 1 else f"{gd(s, 10):.3f}", (s, gd(s, 10)), textcoords="offset points",
                     xytext=offg, ha="right", fontsize=8, color="C0", bbox=WHITE_BOX)
        ax3.annotate(f"{ridge(s, 10):.3f}", (s, ridge(s, 10)), textcoords="offset points", xytext=offr, ha="left",
                     fontsize=8, color=DARK_ORANGE)
    ax3.set_xscale("log"); ax3.set_xlim(1e-3, 10); ax3.set_ylim(0, 1.1)
    ax3.legend(loc="lower right", fontsize=8, framealpha=0.95)
    ax3.set_title("(c) Early stopping acts like ridge")
    ax3.set_xlabel("$\\sigma^2$ of a singular direction (log scale)")
    ax3.set_ylabel("fraction of the least-squares\ncoefficient kept")
    fig.tight_layout()
    return fig


def fig_double_descent_min_norm():
    """Section 8: the isotropic min-norm risk curve with the guide's nine values; which interpolator GD finds."""
    n, s2, b2 = 20, 1.0, 1.0
    under = lambda p: s2 * p / (n - p - 1)                                       # noqa: E731  p < n - 1
    bias = lambda p: b2 * (1 - n / p)                                            # noqa: E731  p > n + 1
    var = lambda p: s2 * n / (p - n - 1)                                         # noqa: E731
    risk = lambda p: under(p) if p < n - 1 else bias(p) + var(p)                 # noqa: E731
    guide = {5: 0.357, 10: 1.11, 15: 3.75, 18: 18.0, 22: 20.1, 25: 5.2, 40: 1.55, 100: 1.05, 400: 1.00}
    for p, g in guide.items():
        check(risk(p), g, 5e-3 if g < 10 else 0.01)
    for p, gb, gv in [(22, 0.091, 20), (40, 0.5, 1.05), (100, 0.8, 0.25), (400, 0.95, 0.05)]:
        check(bias(p), gb, 5e-4); check(var(p), gv, 5e-3)

    xv, yv, eta = np.array([2.0, 1.0]), 5.0, 0.1                                # one equation 2 w1 + w2 = 5
    def gd(w0, steps=40):
        W = [np.array(w0, float)]
        for _ in range(steps):
            W.append(W[-1] - eta * xv * (xv @ W[-1] - yv))
        return np.array(W)
    path0, path1 = gd([0, 0]), gd([-1, 3])
    w_plus = xv * yv / (xv @ xv)                                                 # pinv solution (2, 1)
    w0 = path1[0]
    null_part = w0 - (w0 @ xv) / (xv @ xv) * xv                                  # (-1.4, 2.8)
    assert np.allclose(path0[-1], w_plus, atol=1e-9) and np.allclose(path1[-1], w_plus + null_part, atol=1e-9)
    assert np.allclose(path0[1:4], [[1, 0.5], [1.5, 0.75], [1.75, 0.875]])
    assert np.allclose(path1[1:4], [[-0.2, 3.4], [0.2, 3.6], [0.4, 3.7]])
    assert np.allclose(null_part, [-1.4, 2.8]) and abs(null_part @ xv) < 1e-12
    other = path1[-1]
    nrm_plus, nrm_other = np.linalg.norm(w_plus), np.linalg.norm(other)          # 2.236 and 3.847
    check(nrm_plus, 2.24, 5e-3); check(nrm_other, 3.85, 5e-3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})

    # (a) excess risk against p: the spike at p = n and the second descent to ||beta||^2 = 1
    pu = np.arange(1, n - 1)                                                     # 1 ... 18
    po = np.arange(n + 2, 401)                                                   # 22 ... 400
    ax1.plot(pu, [under(p) for p in pu], color="C0", lw=2)
    ax1.plot(po, [risk(p) for p in po], color="C0", lw=2)
    ax1.plot(po, bias(po), "--", color="C1", lw=1.6)
    ax1.plot(po, var(po), ":", color="C2", lw=2)
    ax1.text(470, 0.5, "bias $\\|\\beta\\|^2(1 - n/p)$", fontsize=8.5, color=DARK_ORANGE, ha="right", va="top")
    ax1.text(29, 0.062, "variance $\\sigma^2 n/(p - n - 1)$", fontsize=8.5, color=DARK_GREEN, ha="left", va="center")
    ax1.text(2.55, 0.078, "below $p = n$: all\nvariance, $\\sigma^2 p/(n - p - 1)$", fontsize=8.5, color="C0",
             ha="left", va="center")
    ax1.axvline(n, color=GREY, ls=":", lw=1.2)
    ax1.text(n * 1.07, 52, "interpolation\nthreshold $p = n$", fontsize=8.5, color=GREY_TEXT, va="top")
    ax1.axhline(b2, color=GREY, lw=1)
    ax1.text(1.12, b2 * 0.9, "predict zero:\nrisk $\\|\\beta\\|^2 = 1$", fontsize=8.5, color=GREY_TEXT, va="top")
    ps = np.array(list(guide))
    ax1.plot(ps, [risk(p) for p in ps], "o", color="C0", ms=5.5, zorder=5)
    for p, off, ha, va in [(5, (5, -3), "left", "top"), (10, (-5, 4), "right", "bottom"),
                           (18, (-5, 0), "right", "center"),
                           (22, (5, 0), "left", "center"), (40, (4, 4), "left", "bottom"),
                           (400, (0, 6), "right", "bottom")]:
        v = risk(p)
        txt = f"{v:.3f}" if v < 1 else (f"{v:.2f}" if v < 10 else f"{v:.1f}")
        ax1.annotate(f"$p = {p}$: {txt}", (p, v), textcoords="offset points", xytext=off, ha=ha, va=va,
                     fontsize=8, color="C0", bbox=WHITE_BOX, zorder=6)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(1, 500); ax1.set_ylim(0.03, 60)
    ax1.set_title(f"(a) Minimum-norm least squares, $n = {n}$")
    ax1.set_xlabel("number of features $p$ (log scale)")
    ax1.set_ylabel("expected excess test risk (log scale)")

    # (b) one equation in two unknowns: GD from 0 meets the solution line at a right angle
    t = np.linspace(-2.5, 4.5, 2)
    ax2.plot(t, yv - 2 * t, color="k", lw=1.8, zorder=2)
    ax2.plot([-0.3, 4.5], [-0.15, 2.25], "--", color=GREY, lw=1.2, zorder=1)     # stops short of the legend
    th = np.linspace(0, 2 * np.pi, 400)
    ax2.plot(nrm_plus * np.cos(th), nrm_plus * np.sin(th), color=GREY, lw=1, zorder=1)
    ax2.plot(path0[:, 0], path0[:, 1], "-", color="C0", lw=1, zorder=3)
    ax2.plot(path0[:7, 0], path0[:7, 1], "o", color="C0", ms=5.5, zorder=4, label="GD from $w_0 = 0$")
    ax2.plot(path1[:, 0], path1[:, 1], "-", color="C1", lw=1, zorder=3)
    ax2.plot(path1[:7, 0], path1[:7, 1], "s", mfc="white", mec="C1", mew=1.4, ms=5.5, zorder=4,
             label="GD from $w_0 = (-1, 3)$")
    right_angle(ax2, w_plus, -xv, np.array([-1.0, 2.0]), size=0.22)
    ax2.plot(*w_plus, "o", color="C0", ms=8, mec="k", zorder=5)
    ax2.plot(*other, "s", color="C1", ms=8, mec="k", zorder=5)
    ax2.annotate("", xy=other, xytext=w_plus, zorder=4,
                 arrowprops=dict(arrowstyle="-|>", color="C3", lw=1.5, shrinkA=6, shrinkB=6, mutation_scale=11))
    boxed(ax2, w_plus, f"$w^+ = (2, 1)$,\nnorm {nrm_plus:.2f}", offset=(22, -8), ha="left", va="top",
          fontsize=8.5, color="C0")
    boxed(ax2, other, f"$({other[0]:.1f}, {other[1]:.1f})$,\nnorm {nrm_other:.2f}", offset=(10, 2), ha="left",
          va="bottom", fontsize=8.5, color=DARK_ORANGE)
    boxed(ax2, w_plus + 0.55 * null_part, f"null-space part of $w_0$:\n$({null_part[0]:.1f}, {null_part[1]:.1f})$,"
          " never changes", offset=(-12, 0), ha="right", va="center", fontsize=8.5, color=DARK_RED)
    ax2.text(2.6, 1.3 + 0.08, "row space", fontsize=8.5, color=GREY_TEXT, rotation=np.degrees(np.arctan2(1, 2)),
             rotation_mode="anchor", ha="left", va="bottom")
    ax2.text(0.2, 4.28, "all interpolators:\n$2w_1 + w_2 = 5$", fontsize=8.5, ha="right", va="top")
    ax2.set_xlim(-1.6, 3.8); ax2.set_ylim(-1.0, 4.4); ax2.set_aspect("equal")    # room under the origin for the legend
    ax2.legend(loc="lower left", fontsize=8.5, framealpha=0.95)
    ax2.set_title("(b) Which interpolator gradient descent finds")
    ax2.set_xlabel("$w_1$"); ax2.set_ylabel("$w_2$")
    fig.tight_layout()
    return fig


FIGURES = {
    "selection-effect": fig_selection_effect,
    "error-decomposition": fig_error_decomposition,
    "tail-bounds": fig_tail_bounds,
    "union-and-winners-curse": fig_union_and_winners_curse,
    "shattering": fig_shattering,
    "pac-guarantees": fig_pac_guarantees,
    "margin-and-early-stopping": fig_margin_and_early_stopping,
    "double-descent-min-norm": fig_double_descent_min_norm,
}


def main():
    ap = argparse.ArgumentParser(description="Draw the Module 15 concept-guide figures.")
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
