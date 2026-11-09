"""Figures for the Module 14 concept guide — Information Theory.

Writes SVG files into part-5-learning-theory/14-information-theory/figures/,
where README.md embeds them. Every number drawn is a worked-example number from
the guide, recomputed here and checked against the value the guide prints, so
picture and text agree exactly. Nothing is random: every curve is an exact
formula, an exact enumeration or the output of a deterministic solver.

    python tools/builders/figures_14.py                     # (re)write every figure
    python tools/builders/figures_14.py huffman-kraft       # only the named figure(s)
    python tools/builders/figures_14.py --preview DIR       # also write PNG previews to DIR
"""
import argparse
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repo root (tools/builders/ -> repo)
sys.path.insert(0, str(ROOT / "tools"))
from figbuild import plt, arrow, save, label, right_angle, GREY  # noqa: E402,F401

import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy import optimize, stats  # noqa: E402

FIG_DIR = ROOT / "part-5-learning-theory/14-information-theory/figures"

WHITE_BOX = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9)  # lifts text off lines and fills
# Text colours: darker than the C0-C3 fills and lines they label, so small text keeps its contrast
GREY_TEXT, DARK_ORANGE, DARK_GREEN, DARK_BLUE, DARK_RED = "0.35", "#b35806", "#1e7b1e", "#17598a", "#b01e1e"


def check(value, guide, tol):
    """Return `value` after confirming that it matches the number the guide prints (to `tol`)."""
    if abs(float(value) - guide) > tol:
        raise AssertionError(f"recomputed {float(value)!r}, but the guide prints {guide}")
    return value


def boxed(ax, xy, text, color="k", offset=(0, 0), fontsize=9, ha="center", va="center"):
    """Like figbuild.label, but on a translucent white card so it stays readable over fills and lines."""
    ax.annotate(text, xy, textcoords="offset points", xytext=offset, color=color, fontsize=fontsize,
                ha=ha, va=va, bbox=WHITE_BOX, zorder=6)


def pointer(ax, xy, xytext, text, color="k", fontsize=9, ha="center", va="center"):
    """Text at `xytext` with a thin arrow to the data point `xy`; the arrow stops short of what it points at."""
    ax.annotate(text, xy=xy, xytext=xytext, color=color, fontsize=fontsize, ha=ha, va=va, zorder=7,
                bbox=WHITE_BOX,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1, shrinkA=1, shrinkB=4, mutation_scale=10))


def node(ax, xy, text, ec, fc="white", fontsize=9, lw=1.5):
    """A rounded tree node; it is opaque and drawn above the branches, so they appear to end at its border."""
    ax.text(*xy, text, ha="center", va="center", fontsize=fontsize, zorder=4,
            bbox=dict(boxstyle="round,pad=0.3", fc=fc, ec=ec, lw=lw))


def branch(ax, p0, p1, text, color=GREY, lw=1.6, fontsize=10):
    """A straight tree branch from p0 to p1, labelled at its midpoint with the bit it stands for."""
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=lw, zorder=1, solid_capstyle="butt")
    ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, text, ha="center", va="center", fontsize=fontsize,
            fontweight="bold", zorder=3, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))


def Hb(p):
    """Binary entropy in bits, with 0 log 0 = 0; accepts scalars and arrays."""
    p = np.asarray(p, dtype=float)
    out = np.zeros_like(p)
    inner = (p > 0) & (p < 1)
    q = p[inner]
    out[inner] = -q * np.log2(q) - (1 - q) * np.log2(1 - q)
    return out if out.ndim else float(out)


def entropy_bits(p):
    """Entropy in bits of a PMF given as any array of probabilities (zeros allowed)."""
    p = np.asarray(p, dtype=float).ravel()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def tilted(values, theta):
    """The exponential family p(v) proportional to exp(theta * v) on the finite set `values`."""
    z = theta * np.asarray(values, dtype=float)
    w = np.exp(z - z.max())
    return w / w.sum()


def maxent_for_mean(values, m):
    """The maximum-entropy PMF on `values` with mean m: solve for theta in p proportional to exp(theta v)."""
    values = np.asarray(values, dtype=float)
    theta = optimize.brentq(lambda t: tilted(values, t) @ values - m, -60, 60, xtol=1e-13)
    return theta, tilted(values, theta)


def entropy_edges(values, means):
    """For each mean m: the largest entropy (the exponential family) and the smallest entropy of a PMF on `values`.

    Entropy is concave, so its minimum over the polytope {p : sum p = 1, sum p v = m} sits at a vertex,
    and the vertices are point masses (m one of the values) or two-point distributions on v_i < m < v_j.
    """
    values = np.sort(np.asarray(values, dtype=float))
    upper, lower = [], []
    for m in means:
        if m <= values[0] + 1e-12 or m >= values[-1] - 1e-12:
            upper.append(0.0)
            lower.append(0.0)
            continue
        upper.append(entropy_bits(maxent_for_mean(values, m)[1]))
        best = 0.0 if np.any(np.isclose(values, m, atol=1e-12)) else np.inf
        for i, vi in enumerate(values):
            for vj in values[i + 1:]:
                if vi < m < vj:
                    best = min(best, Hb((m - vi) / (vj - vi)))
        lower.append(best)
    return np.array(upper), np.array(lower)


# ============================================================================
# FIGURES (one function per file; each returns the matplotlib Figure)
# ============================================================================
def fig_conditioning_chord():
    """Section 2: H(Y | X) averages points of the concave H_b curve, so it lies on a chord below H(Y)."""
    # (a) the example of "For two variables": P(Y = 1) = 0.1 overall, and X = 1 (probability 0.1) makes Y a fair coin
    wa = np.array([0.9, 0.1])                                   # P(X = 0), P(X = 1)
    ca = np.array([(0.1 - 0.1 * 0.5) / 0.9, 0.5])               # P(Y = 1 | X = x); total probability gives 1/18
    check(ca[0], 1 / 18, 1e-15)
    ma = check(wa @ ca, 0.1, 1e-15)                             # the marginal is the weighted average
    hy_a = check(Hb(ma), 0.469, 5e-4)
    hc_a = Hb(ca)
    check(hc_a[0], 0.310, 5e-4)                                 # H_b(1/18) = H_b(0.056)
    hyx_a = check(wa @ hc_a, 0.379, 5e-4)
    gap_a = check(hy_a - hyx_a, 0.090, 5e-4)

    # (b) the weather-umbrella table of the worked example
    joint = np.array([[0.5, 0.1], [0.1, 0.3]])                  # rows sun, rain; columns no umbrella, umbrella
    wb = joint.sum(axis=1)
    cb = joint[:, 1] / wb
    check(wb[0], 0.6, 1e-12); check(cb[0], 1 / 6, 1e-12); check(cb[1], 0.75, 1e-12)
    mb = check(wb @ cb, 0.4, 1e-12)
    hy_b = check(Hb(mb), 0.971, 5e-4)
    hc_b = Hb(cb)
    check(hc_b[0], 0.6500, 5e-5); check(hc_b[1], 0.8113, 5e-5)
    hyx_b = check(wb @ hc_b, 0.7145, 5e-5)
    check(entropy_bits(joint), 1.685, 5e-4)
    check(entropy_bits(joint) - Hb(wb[0]), hyx_b, 1e-12)        # chain rule: H(X, Y) - H(X)
    gap_b = check(hy_b - hyx_b, 0.256, 5e-4)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)   # 0.5 in taller: the legend sits below
    S = 260                                                     # disc area in pt^2 for weight 1
    for ax, xmax, w, c, hc, m, hy, hyx in ((axes[0], 0.62, wa, ca, hc_a, ma, hy_a, hyx_a),
                                           (axes[1], 1.0, wb, cb, hc_b, mb, hy_b, hyx_b)):
        pp = np.linspace(0, xmax, 600)
        ax.plot(pp, Hb(pp), color="k", lw=1.8, zorder=2)
        ax.plot(c, hc, color="C0", lw=1.6, zorder=3)
        ax.scatter(c, hc, s=S * w, color="C0", edgecolors="white", linewidths=1, zorder=5)
        ax.plot([m, m], [0, hyx], color=GREY, ls=":", lw=1, zorder=1)
        ax.plot([m], [hy], "s", color="C3", ms=7.5, mec="white", zorder=6)
        ax.plot([m], [hyx], "D", color="C0", ms=6.5, mec="k", mew=0.8, zorder=6)
        small_gap = hy - hyx < 0.15                             # (a): a short arrow needs small heads to stay legible
        ax.annotate("", xy=(m, hy), xytext=(m, hyx), zorder=5,
                    arrowprops=dict(arrowstyle="<|-|>", color="C3", lw=1.3, shrinkA=2 if small_gap else 4,
                                    shrinkB=2 if small_gap else 4, mutation_scale=6 if small_gap else 9))
        ax.set_xlim(0, xmax); ax.set_ylim(0, 1.1)
        ax.set_xlabel("$P(Y = 1)$"); ax.set_ylabel("binary entropy $H_b$ (bits)")
        ax.tick_params(axis="y", labelleft=True)                # sharey hides (b)'s tick labels; every panel keeps its own

    ax = axes[0]
    ax.plot([ma, 0.62], [hy_a, hy_a], color=GREY, ls=":", lw=1.2, zorder=1)
    ax.text(0.612, hy_a - 0.015, f"$H(Y) = {hy_a:.3f}$", ha="right", va="top", color=DARK_RED, fontsize=9)
    pointer(ax, (ma + 0.003, (hy_a + hyx_a) / 2), (0.33, 0.36), f"gap {gap_a:.3f} $= I(X; Y)$", color=DARK_RED,
            ha="left")
    pointer(ax, (ma + 0.004, hyx_a - 0.01), (0.25, 0.23),
            f"$H(Y \\mid X) = 0.9 \\times {hc_a[0]:.3f} + 0.1 \\times 1$\n$= {hyx_a:.3f}$", color=DARK_BLUE, ha="left")
    pointer(ax, (ca[0], hc_a[0] - 0.02), (0.16, 0.07),
            f"$X = 0$ (weight 0.9): $P(Y{{=}}1 \\mid X{{=}}0) = 1/18$,\n$H(Y \\mid X{{=}}0) = H_b(1/18) = {hc_a[0]:.3f}$",
            color=DARK_BLUE, ha="left")
    pointer(ax, (0.5, 1.0 - 0.025), (0.505, 0.66),
            f"$X = 1$ (weight 0.1):\n$Y$ becomes a fair coin,\n$H(Y \\mid X{{=}}1) = 1$ bit $> {hy_a:.3f}$:\n"
            "this answer leaves\nyou less sure", color=DARK_RED, ha="center", fontsize=8.5)
    ax.set_title("(a) One answer can raise the uncertainty;\nthe average cannot")

    ax = axes[1]
    pointer(ax, (mb - 0.01, hy_b + 0.01), (0.19, 1.03), f"$H(Y) = H_b(0.4) = {hy_b:.3f}$", color=DARK_RED)  # clear of the y tick labels
    boxed(ax, (mb + 0.025, (hy_b + hyx_b) / 2), f"gap {gap_b:.3f}\n$= I(X; Y)$", color=DARK_RED, ha="left")
    pointer(ax, (mb + 0.01, hyx_b - 0.012), (0.47, 0.55),     # left of the rain arrow, right of the sun arrow
            f"$H(Y \\mid X) = 0.6 \\times {hc_b[0]:.4f} + 0.4 \\times {hc_b[1]:.4f}$\n$= {hyx_b:.4f}$", color=DARK_BLUE)
    pointer(ax, (cb[0] - 0.01, hc_b[0] - 0.02), (0.26, 0.40), f"sun (weight 0.6):\n$H_b(1/6) = {hc_b[0]:.4f}$",
            color=DARK_BLUE)                                     # inside the hump, clear of the curve
    pointer(ax, (cb[1] + 0.012, hc_b[1] - 0.02), (0.74, 0.40), f"rain (weight 0.4):\n$H_b(0.75) = {hc_b[1]:.4f}$",
            color=DARK_BLUE)
    handles = [Line2D([], [], ls="none", marker="o", color="C0", mec="white", ms=9,
                      label="one value $x$: $P(Y{=}1 \\mid x)$ and its entropy;\narea proportional to the weight $p(x)$"),
               Line2D([], [], ls="none", marker="s", color="C3", mec="white", ms=7.5,
                      label="$H(Y)$: the curve above the average"),
               Line2D([], [], ls="none", marker="D", color="C0", mec="k", ms=6.5,
                      label="$H(Y \\mid X)$: the chord above the average")]
    # under both panels: the markers are shared, and inside (b) the legend hid the foot of the dotted line at 0.4
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    ax.set_title(f"(b) Weather and umbrella: the gap is\n$I(X; Y) = {gap_b:.3f}$ bits")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def fig_huffman_kraft():
    """Section 3: the worked example's Huffman tree, and its codewords as intervals of [0, 1) (the Kraft sum)."""
    names = "ABCDE"
    p = np.array([0.4, 0.2, 0.2, 0.1, 0.1])
    H = check(entropy_bits(p), 2.122, 5e-4)
    check(-np.log2(p[0]), 1.322, 5e-4); check(-np.log2(p[3]), 3.322, 5e-4)
    # the guide's merge sequence; each merge must take two of the least probable nodes (ties allowed)
    prob = dict(zip(names, p))
    children = {}
    for a, b in [("D", "E"), ("C", "DE"), ("A", "B"), ("AB", "CDE")]:
        assert sorted([prob[a], prob[b]]) == sorted(prob.values())[:2], (a, b)
        prob[a + b] = prob.pop(a) + prob.pop(b)
        children[a + b] = (a, b)
    assert list(prob) == ["ABCDE"]

    def codewords(nd, prefix=""):
        if nd not in children:
            return {nd: prefix}
        left, right = children[nd]
        return {**codewords(left, prefix + "0"), **codewords(right, prefix + "1"), nd: prefix}

    words = codewords("ABCDE")
    assert {s: words[s] for s in names} == {"A": "00", "B": "01", "C": "10", "D": "110", "E": "111"}
    lengths = np.array([len(words[s]) for s in names])
    L = check(p @ lengths, 2.2, 1e-12)
    check(L - H, 0.078, 5e-4); check((L - H) / H, 0.037, 5e-4)
    share = 2.0 ** -lengths
    check(share.sum(), 1.0, 0)                                  # Kraft sum: a full tree
    check(np.sum(p * np.log2(p / share)), L - H, 1e-12)         # so L - H is exactly KL(p || 2^-l)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={"width_ratios": [1, 1.15]})

    # (a) the tree: x positions chosen by hand, depth = length of the node's prefix
    xpos = {"ABCDE": 2.5, "AB": 1.0, "CDE": 3.6, "DE": 4.2, "A": 0.4, "B": 1.6, "C": 3.0, "D": 3.7, "E": 4.7}
    pos = {nd: (x, len(words[nd])) for nd, x in xpos.items()}
    ax = axes[0]
    for parent, (left, right) in children.items():
        branch(ax, pos[parent], pos[left], "0")
        branch(ax, pos[parent], pos[right], "1")
    order = {"DE": "1st", "CDE": "2nd", "AB": "3rd", "ABCDE": "4th"}
    for nd, nth in order.items():
        what = "root" if nd == "ABCDE" else nd
        node(ax, pos[nd], f"{nth} merge:\n{what} {sum(p[names.index(s)] for s in nd):.1f}", "k")
    for s, ps in zip(names, p):
        node(ax, pos[s], f"{s} {ps:g}", "C0", lw=2)
        ax.text(pos[s][0], pos[s][1] + 0.3, words[s], ha="center", va="top", fontsize=11, family="monospace",
                fontweight="bold", color=DARK_RED, zorder=4)
    ax.text(-0.25, 3.05, "expected length\n$L = 0.4{\\times}2 + 0.2{\\times}2 + 0.2{\\times}2$\n"
            f"$\\quad + 0.1{{\\times}}3 + 0.1{{\\times}}3 = {L:.1f}$ bits\nentropy $H = {H:.3f}$ bits",
            ha="left", va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GREY))
    ax.set_xlim(-0.35, 5.15); ax.set_ylim(3.75, -0.45)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([0, 1, 2, 3])
    ax.tick_params(axis="y", length=0)
    ax.set_title("(a) Huffman: merge the two least probable,\nfour times; read 0 = left, 1 = right")
    ax.set_xlabel("symbols, in the order of their codewords"); ax.set_ylabel("depth = codeword length (bits)")

    # (b) the two partitions of [0, 1): by probability, and by the codewords' shares 2^-l
    ax = axes[1]
    ep = np.concatenate([[0], np.cumsum(p)])
    eq = np.concatenate([[0], np.cumsum(share)])
    yp, yq, hh = 1.0, 0.0, 0.6
    ylo = -2.1
    for i, s in enumerate(names):
        fc = "0.84" if i % 2 == 0 else "0.95"
        ax.add_patch(Rectangle((ep[i], yp - hh / 2), p[i], hh, fc=fc, ec="k", lw=1))
        ax.text((ep[i] + ep[i + 1]) / 2, yp, f"{s}\n{p[i]:g}", ha="center", va="center", fontsize=9.5)
        ax.add_patch(Rectangle((eq[i], yq - hh / 2), share[i], hh, fc=fc, ec="k", lw=1))
        frac = {1: "1/2", 2: "1/4", 3: "1/8"}[lengths[i]]
        ax.text((eq[i] + eq[i + 1]) / 2, yq, f"{s}\n{words[s]}\n{frac}", ha="center", va="center", fontsize=9,
                linespacing=1.15, zorder=5,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85) if s == "A" else None)
    ax.add_patch(Rectangle((eq[0], yq - hh / 2), share[0], hh, fc="none", ec="C3", lw=1.6, hatch="///", zorder=3))
    for i in (3, 4):
        ax.add_patch(Rectangle((eq[i], yq - hh / 2), share[i], hh, fc="none", ec="C0", lw=2.6, zorder=3))
    for k in range(1, 5):
        ax.plot([ep[k], eq[k]], [yp - hh / 2, yq + hh / 2], ":", color=GREY_TEXT, lw=1.2)
        bits = ""
        v = eq[k]
        while v > 0:                                            # exact for these dyadic fractions
            v *= 2
            bits += str(int(v))
            v -= int(v)
        ax.text(eq[k], yq - hh / 2 - 0.05, f"{eq[k]:g}\n$= 0.{bits}_2$", ha="center", va="top", fontsize=8.5)
    handles = [Patch(fc="none", ec="C3", hatch="///", lw=1.4,
                     label=f"A: a quarter of the line for probability 0.4:\n2 bits, where $-\\log_2 0.4 = {-np.log2(0.4):.2f}$"),
               Patch(fc="none", ec="C0", lw=2.4,
                     label=f"D, E: an eighth each for probability 0.1:\n3 bits, where $-\\log_2 0.1 = {-np.log2(0.1):.2f}$")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, (-0.72 - ylo) / (1.4 - ylo)), fontsize=8.5,
              handlelength=1.6, framealpha=1)
    ax.text(0.5, -1.82, "Kraft: 1/4 + 1/4 + 1/4 + 1/8 + 1/8 = 1: "    # plain text: stacked fractions are too small
            "no gaps, no overlaps\n"
            f"$L - H = {L - H:.3f}$ bits $= D_{{\\mathrm{{KL}}}}(p \\,\\|\\, 2^{{-\\ell}})$: the mismatch of the rows",
            ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GREY))
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(ylo, 1.4)
    ax.grid(False)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([yq, yp]); ax.set_yticklabels(["codeword's\nshare $2^{-\\ell}$", "probability\n$p_i$"])
    ax.tick_params(axis="y", length=0)
    ax.set_title("(b) Codewords are intervals of $[0, 1)$;\nthe Kraft sum is their total length")
    ax.set_xlabel("position in $[0, 1)$"); ax.set_ylabel("partition")
    fig.tight_layout()
    return fig


def fig_arithmetic_coding():
    """Section 3: arithmetic coding of H, H, T with the 90/10 coin; the 2-bit overhead is paid once per message."""
    p_heads = 0.9
    message = "HHT"
    lo, width = 0.0, 1.0
    rows = []
    for s in message:
        rows.append((lo, width))
        if s == "H":
            width = p_heads * width
        else:
            lo, width = lo + p_heads * width, (1 - p_heads) * width
    check(width, 0.081, 1e-12); check(lo, 0.729, 1e-12)
    bits = check(-np.log2(width), 3.63, 5e-3)
    check(-2 * np.log2(0.9) - np.log2(0.1), bits, 1e-12)        # = 0.152 + 0.152 + 3.322
    # the widest binary interval [k/2^n, (k+1)/2^n) inside [lo, lo + width), i.e. the shortest codeword
    for n_bits in range(1, 12):
        k = math.ceil(lo * 2 ** n_bits - 1e-12)
        if (k + 1) / 2 ** n_bits <= lo + width + 1e-12:
            break
    a, b = k / 2 ** n_bits, (k + 1) / 2 ** n_bits
    word = format(k, f"0{n_bits}b")
    assert (word, a, b) == ("11000", 0.75, 0.78125)
    assert n_bits == math.ceil(bits) + 1 <= bits + 2
    h = check(Hb(0.1), 0.469, 5e-4)
    crossover = 2 / (1 - h)                                     # 0.469 n + 2 = n
    check(crossover, 3.77, 5e-3)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})

    # (a) each row is the current interval stretched to full width, split 9 : 1
    ax = axes[0]
    hh = 0.42
    for r, (s, (lo_r, w_r)) in enumerate(zip(message, rows)):
        y = 3 - r
        keep_heads = s == "H"
        ax.add_patch(Rectangle((0, y - hh / 2), p_heads, hh, fc="C0", alpha=0.6 if keep_heads else 0.12, ec="k", lw=0.8))
        ax.add_patch(Rectangle((p_heads, y - hh / 2), 1 - p_heads, hh, fc="C1", alpha=0.12 if keep_heads else 0.6,
                               ec="k", lw=0.8))
        ax.text(p_heads / 2, y, "H: 0.9 of it", ha="center", va="center", fontsize=9)
        ax.text(p_heads + (1 - p_heads) / 2, y, "T", ha="center", va="center", fontsize=9)
        ax.text(-0.02, y, f"$[{lo_r:g}, {lo_r + w_r:g})$", ha="right", va="center", fontsize=9)
        k0, k1 = (0.0, p_heads) if keep_heads else (p_heads, 1.0)
        for xa, xb in ((k0, 0.0), (k1, 1.0)):
            ax.plot([xa, xb], [y - hh / 2, y - 1 + hh / 2], ":", color=GREY_TEXT, lw=1)
    # the last row: the final interval, and the codeword's interval inside it
    ax.add_patch(Rectangle((0, -hh / 2), 1, hh, fc="0.9", ec="k", lw=0.8))
    ra, rb = (a - lo) / width, (b - lo) / width
    check(ra, 0.259, 5e-4); check(rb, 0.645, 5e-4)
    ax.add_patch(Rectangle((ra, -hh / 2), rb - ra, hh, fc="none", ec="C3", hatch="///", lw=1.6, zorder=3))
    ax.text((ra + rb) / 2, 0, f"{word}", ha="center", va="center", fontsize=10, family="monospace",
            fontweight="bold", color=DARK_RED, zorder=5, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    ax.text(-0.02, 0, f"$[{lo:g}, {lo + width:g})$", ha="right", va="center", fontsize=9)
    ax.text(0.5, -0.42, f"width $0.9 \\times 0.9 \\times 0.1 = {width:g}$ = the probability of HHT\n"
            f"$-\\log_2 {width:g} = {bits:.2f}$ bits $= 0.152 + 0.152 + 3.322$\n"
            f"codeword {word} $= [{a:g}, {b:g})$: {n_bits} bits $\\leq {bits:.2f} + 2$",
            ha="center", va="top", fontsize=9)
    ax.set_xlim(-0.33, 1.02); ax.set_ylim(-1.45, 3.35)
    ax.grid(False)
    ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels(["flip 1: H", "flip 2: H", "flip 3: T", "codeword"])
    ax.set_xticks([0, 0.5, 0.9, 1]); ax.set_xticklabels(["0", "0.5", "0.9", "1"])
    ax.tick_params(axis="y", length=0)
    ax.set_title("(a) Encoding H, H, T with the 90/10 coin:\nkeep the flip's share of the interval")
    ax.set_xlabel("position inside the current interval (rescaled)"); ax.set_ylabel("step")

    # (b) whole-message cost: symbol code n bits, arithmetic at most n H + 2, entropy n H
    ax = axes[1]
    n = np.linspace(0, 100, 201)
    ax.plot(n, n, color="C0", lw=2, label="symbol code (e.g. Huffman): $n$ bits")
    ax.plot(n, h * n + 2, color="C3", lw=2, label=f"arithmetic coding: $\\leq {h:.3f}\\,n + 2$ bits")
    ax.plot(n, h * n, color="k", lw=1.4, ls="--", label=f"entropy: ${h:.3f}\\,n$ bits")
    for nn in (10, 100):
        ax.plot([nn] * 3, [nn, h * nn + 2, h * nn], "o", color="k", ms=3.5, zorder=5, clip_on=False)
    check(h * 10, 4.69, 5e-3); check(h * 10 + 2, 6.69, 5e-3)
    check(h * 100, 46.9, 5e-2); check(h * 100 + 2, 48.9, 5e-2)
    label(ax, (100, 100), "100", offset=(-6, 0), ha="right", va="center", fontsize=8.5, color=DARK_BLUE)
    label(ax, (100, h * 100 + 2), f"$\\leq$ {h * 100 + 2:.1f}", offset=(-5, 6), ha="right", va="bottom", fontsize=8.5,
          color=DARK_RED)
    label(ax, (100, h * 100), f"{h * 100:.1f}", offset=(-5, -9), ha="right", va="top", fontsize=8.5)
    pointer(ax, (11, 5.5), (40, 5.5), f"$n$ = 10: 10, $\\leq$ {h * 10 + 2:.2f} and {h * 10:.2f} bits",
            fontsize=8.5, ha="left")
    # HHT's 5 bits against 3 is NOT this crossing: its own surprise, 3.63 bits, already exceeds 3 (the guide says so)
    assert bits > 3, bits
    pointer(ax, (crossover + 0.6, crossover + 1.2), (26, 66),
            f"symbol code and arithmetic\nbound cross at $n = {crossover:.2f}$:\nbelow it, the +2 bits\n"
            "outweigh the saving", fontsize=8.5)
    ax.set_xlim(0, 100); ax.set_ylim(0, 105)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title("(b) The +2 bits are paid once per message")
    ax.set_xlabel("message length $n$ (flips, 10% of them tails)"); ax.set_ylabel("bits for the whole message")
    fig.tight_layout()
    return fig


def fig_cross_entropy_areas():
    """Section 4: entropy, cross-entropy and KL as areas: width = how often, height = bits spent."""
    p = np.array([0.9, 0.1])
    q = np.array([0.5, 0.5])
    sp, sq = -np.log2(p), -np.log2(q)                           # ideal code lengths of the two codes
    check(sp[0], 0.152, 5e-4); check(sp[1], 3.322, 5e-4); check(sq[0], 1.0, 0)
    hp = check(p @ sp, 0.469, 5e-4)
    check(p[0] * sp[0], 0.137, 5e-4); check(p[1] * sp[1], 0.332, 5e-4)
    hpq = check(p @ sq, 1.000, 5e-4)
    kl_pq = check(p @ np.log2(p / q), 0.531, 5e-4)
    extra_pq = check(p[0] * (sq[0] - sp[0]), 0.763, 5e-4)       # heads: 1 bit instead of 0.152
    saved_pq = check(p[1] * (sp[1] - sq[1]), 0.232, 5e-4)       # tails: 1 bit instead of 3.322
    check(extra_pq - saved_pq, kl_pq, 1e-12); check(hpq - hp, kl_pq, 1e-12)
    hq = check(q @ sq, 1.0, 1e-12)
    hqp = check(q @ sp, 1.737, 5e-4)
    kl_qp = check(q @ np.log2(q / p), 0.737, 5e-4)
    saved_qp = check(q[0] * (sq[0] - sp[0]), 0.424, 5e-4)
    extra_qp = check(q[1] * (sp[1] - sq[1]), 1.161, 5e-4)
    check(extra_qp - saved_qp, kl_qp, 1e-12); check(hqp - hq, kl_qp, 1e-12)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True)

    def rect(ax, x0, w, y0, y1, **kw):
        ax.add_patch(Rectangle((x0, y0), w, y1 - y0, **kw))

    # (a) source p, code for p
    ax = axes[0]
    rect(ax, 0, p[0], 0, sp[0], fc="C0", alpha=0.5, ec="k", lw=1)
    rect(ax, p[0], p[1], 0, sp[1], fc="C0", alpha=0.5, ec="k", lw=1)
    pointer(ax, (0.45, sp[0] / 2), (0.45, 0.8), f"heads: ${p[0]:g} \\times {sp[0]:.3f} = {p[0] * sp[0]:.3f}$",
            color=DARK_BLUE, fontsize=8.5)
    pointer(ax, (p[0], 2.3), (0.5, 2.3), f"tails: ${p[1]:g} \\times {sp[1]:.3f}$\n$= {p[1] * sp[1]:.3f}$",
            color=DARK_BLUE, fontsize=8.5)
    ax.text(0.42, 3.2, "width × height summed:\nthe average bits per flip", ha="center", va="center", fontsize=8.5,
            color=GREY_TEXT)
    ax.set_title(f"(a) Code for $p$, used on $p$:\n$H(p) = {hp:.3f}$ bits")
    ax.set_ylabel("bits spent on the outcome\n($-\\log_2$ of the code's probability)")

    # (b) source p, fair-coin code q
    ax = axes[1]
    rect(ax, 0, p[0], 0, sq[0], fc="C1", alpha=0.4, ec="k", lw=1)
    rect(ax, p[0], p[1], 0, sq[1], fc="C1", alpha=0.4, ec="k", lw=1)
    rect(ax, 0, p[0], 0, sp[0], fc="none", ec="k", lw=1, ls="--")
    rect(ax, p[0], p[1], 0, sp[1], fc="none", ec="k", lw=1, ls="--")
    rect(ax, 0, p[0], sp[0], sq[0], fc="none", ec="C3", hatch="///", lw=0, zorder=3)
    rect(ax, p[0], p[1], sq[1], sp[1], fc="none", ec="C2", hatch="..", lw=1.4, ls=":", zorder=3)
    boxed(ax, (0.45, (sp[0] + 1) / 2), f"+{extra_pq:.3f} extra on heads", color=DARK_RED, fontsize=9)
    pointer(ax, (p[0], 2.3), (0.5, 2.3), f"$-${saved_pq:.3f} saved\non tails", color=DARK_GREEN, fontsize=9)
    ax.text(0.42, 3.2, f"net ${extra_pq:.3f} - {saved_pq:.3f}$\n$= {kl_pq:.3f} = D_{{\\mathrm{{KL}}}}(p \\,\\|\\, q)$",
            ha="center", va="center", fontsize=9)
    ax.set_title(f"(b) Fair-coin code $q$, used on $p$:\n$H(p, q) = {hpq:.3f} = {hp:.3f} + {kl_pq:.3f}$")

    # (c) roles swapped: source q, code for p
    ax = axes[2]
    rect(ax, 0, q[0], 0, sp[0], fc="C0", alpha=0.5, ec="k", lw=1)
    rect(ax, q[0], q[1], 0, sp[1], fc="C0", alpha=0.5, ec="k", lw=1)
    rect(ax, 0, 1, 0, sq[0], fc="none", ec="k", lw=1, ls="--")
    rect(ax, 0, q[0], sp[0], sq[0], fc="none", ec="C2", hatch="..", lw=1.4, ls=":", zorder=3)
    rect(ax, q[0], q[1], sq[1], sp[1], fc="none", ec="C3", hatch="///", lw=0, zorder=3)
    boxed(ax, (0.25, (sp[0] + 1) / 2), f"$-${saved_qp:.3f} saved\non heads", color=DARK_GREEN, fontsize=9)
    boxed(ax, (0.75, 2.2), f"+{extra_qp:.3f} extra\non tails", color=DARK_RED, fontsize=9)
    # four short lines: (c) is narrower now that it has its own y axis, and the block must fit between the spine and
    # the tails bar at x = 0.5
    ax.text(0.25, 2.6, f"net ${extra_qp:.3f} - {saved_qp:.3f}$\n$= {kl_qp:.3f}$\n$= D_{{\\mathrm{{KL}}}}(q \\,\\|\\, p)$,\n"
            f"not {kl_pq:.3f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"(c) Roles swapped: code for $p$ on $q$:\n$H(q, p) = {hqp:.3f} = {hq:.3f} + {kl_qp:.3f}$")

    for ax, edges in zip(axes, ([0, 0.9, 1], [0, 0.9, 1], [0, 0.5, 1])):
        ax.set_xlim(0, 1); ax.set_ylim(0, 3.6)
        ax.set_xticks(edges); ax.set_xticklabels([f"{e:g}" for e in edges])
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("how often the outcome happens (width)")
        ax.tick_params(axis="y", labelleft=True)                # sharey hides them on (b), (c); every panel keeps its own
    for ax in axes[1:]:
        ax.set_ylabel("bits spent on the outcome")               # one line: the full wording is on (a)
    handles = [Patch(fc="C0", alpha=0.5, ec="k", label="code built for $p = (0.9, 0.1)$"),
               Patch(fc="C1", alpha=0.4, ec="k", label="code built for $q = (0.5, 0.5)$"),
               Patch(fc="none", ec="C3", hatch="///", lw=0, label="extra bits"),
               Patch(fc="none", ec="C2", hatch="..", ls=":", label="bits saved"),
               Patch(fc="none", ec="k", ls="--", lw=1, label="dashed: the source's own code")]   # the reference in (b), (c)
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def fig_kl_direction():
    """Section 4: where each direction of the KL divergence charges; one Gaussian fitted to two humps both ways."""
    def kl_gauss(m1, s1, m2, s2):
        return np.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5

    kl_nw = check(kl_gauss(0, 1, 1, 2), 0.443, 5e-4)
    kl_wn = check(kl_gauss(1, 2, 0, 1), 1.307, 5e-4)
    x = np.linspace(-12, 12, 4001)                              # the lesson's grid
    narrow, wide = stats.norm.pdf(x, 0, 1), stats.norm.pdf(x, 1, 2)
    f_nw = narrow * np.log(narrow / wide)
    f_wn = wide * np.log(wide / narrow)
    check(np.trapezoid(f_nw, x), kl_nw, 1e-5); check(np.trapezoid(f_wn, x), kl_wn, 1e-5)
    tails = (x < -1) | (x > 3)
    share = check(np.trapezoid(np.where(tails, f_wn, 0), x) / kl_wn, 0.87, 5e-3)
    # the label in (b) says most of it comes from x > 3 (narrow <= 0.0044 there); on -1.85 < x < -1 narrow is the
    # larger density and the integrand is negative, so "narrow is tiny" holds for the right tail only
    right = np.trapezoid(np.where(x > 3, f_wn, 0), x) / kl_wn
    assert right > share / 2 and stats.norm.pdf(3) < 0.005, right
    w4, n4 = stats.norm.pdf(4, 1, 2), stats.norm.pdf(4)
    check(w4, 0.065, 5e-4); check(n4, 0.00013, 5e-6); r4 = check(np.log(w4 / n4), 6.2, 0.05)

    # (c) the lesson's fits: grid KL, Nelder-Mead from mu = 1, sigma = 1
    mix = 0.5 * stats.norm.pdf(x, -3, 1) + 0.5 * stats.norm.pdf(x, 3, 1)

    def kl_grid(a, b):
        mask = a > 1e-300
        a_safe, b_safe = np.where(mask, a, 1.0), np.maximum(b, 1e-300)
        return float(np.trapezoid(np.where(mask, a * np.log(a_safe / b_safe), 0.0), x))

    def gauss(theta):
        return stats.norm.pdf(x, theta[0], np.exp(theta[1]))

    theta0 = np.array([1.0, 0.0])
    fwd = optimize.minimize(lambda th: kl_grid(mix, gauss(th)), theta0, method="Nelder-Mead")
    rev = optimize.minimize(lambda th: kl_grid(gauss(th), mix), theta0, method="Nelder-Mead")
    mu_f, sd_f = check(fwd.x[0], 0.0, 5e-4), check(np.exp(fwd.x[1]), math.sqrt(10), 5e-4)   # variance 10
    mu_r, sd_r = check(rev.x[0], 3.0, 0.05), check(np.exp(rev.x[1]), 1.0, 0.05)            # N(3, about 1)
    check(mu_r, 2.984, 5e-4); check(sd_r, 1.023, 5e-4)          # as the lesson prints them
    # the costs printed by the lesson (not drawn or quoted in the guide): each fit under its own and the other criterion
    check(fwd.fun, 0.462, 5e-4); check(rev.fun, 0.689, 5e-4)
    check(kl_grid(mix, gauss(rev.x)), 7.86, 5e-3)               # the one-hump fit, scored by the forward KL
    check(kl_grid(gauss(fwd.x), mix), 0.932, 5e-4)              # the broad fit, scored by the reverse KL
    middle_f = check(2 * stats.norm.cdf(1.5 / sd_f) - 1, 0.36, 5e-3)
    middle_d = check(stats.norm.cdf(-1.5) - stats.norm.cdf(-4.5), 0.067, 5e-4)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    thin = np.arange(x.size) % 4 == 0                          # draw on every 4th grid point (step 0.024)
    xs = thin & (x >= -5) & (x <= 7)
    for ax, f, title in ((axes[0], f_nw, "(a) Narrow described by wide:\n$D_{\\mathrm{KL}}(\\mathrm{narrow} \\,\\|\\, "
                                         f"\\mathrm{{wide}}) = {kl_nw:.3f}$ nats"),
                         (axes[1], f_wn, "(b) Wide described by narrow:\n$D_{\\mathrm{KL}}(\\mathrm{wide} \\,\\|\\, "
                                         f"\\mathrm{{narrow}}) = {kl_wn:.3f}$ nats")):
        ax.axhline(0, color="k", lw=0.8)
        ax.fill_between(x[xs], 0, f[xs], where=f[xs] > 0, interpolate=True, fc="C3", alpha=0.15, lw=0)
        ax.fill_between(x[xs], 0, f[xs], where=f[xs] > 0, interpolate=True, fc="none", ec="C3", hatch="///", lw=0)
        ax.fill_between(x[xs], 0, f[xs], where=f[xs] < 0, interpolate=True, fc="none", ec="C2", hatch="..", lw=0)
        ax.plot(x[xs], f[xs], color="0.2", lw=1, label="the integrand $a \\ln(a/b)$ of $D_{\\mathrm{KL}}(a \\,\\|\\, b)$")
        ax.plot(x[xs], narrow[xs], color="C0", lw=1.6, label="narrow $\\mathcal{N}(0, 1)$")
        ax.plot(x[xs], wide[xs], color="C1", lw=1.6, ls="--", label="wide $\\mathcal{N}(1, 2^2)$")
        ax.set_xlim(-5, 7); ax.set_ylim(-0.18, 0.75)
        ax.set_title(title)
        ax.set_xlabel("$x$")
    axes[0].set_ylabel("density, and the KL integrand\n(nats per unit of $x$)")
    axes[1].sharey(axes[0]); axes[1].set_ylabel("density, and the KL integrand")   # same limits; units as on (a)
    h, _ = axes[0].get_legend_handles_labels()
    handles = [h[1], h[2], h[0],
               Patch(fc="C3", alpha=0.35, ec="C3", hatch="///", lw=0, label="integrand $> 0$: a cost"),
               Patch(fc="none", ec="C2", hatch="..", lw=0, label="integrand $< 0$: a credit")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.34, -0.01))
    axes[0].text(1, 0.62, "narrow's mass sits where\nwide is still sizeable: cheap", ha="center", va="center",
                 fontsize=8.5)
    axes[1].text(-4.8, 0.61, f"{share:.0%} of the {kl_wn:.3f}\ncomes from $x < -1$\nor $x > 3$, most of it\n"
                 "from $x > 3$, where\nnarrow is tiny", ha="left", va="center", fontsize=8.5, color=DARK_RED)
    pointer(axes[1], (4, w4 * r4 + 0.01), (4.2, 0.63),
            f"$x = 4$: wide {w4:.3f},\nnarrow {n4:.5f},\n$\\ln$ ratio {r4:.1f}", fontsize=8)

    ax = axes[2]
    xc = thin & (x >= -9) & (x <= 9)
    q_f = gauss(fwd.x)
    xb = np.linspace(-1.5, 1.5, 61)
    ax.fill_between(x[xc], mix[xc], color="0.75", alpha=0.7, lw=0, label="data $p$: two humps")
    ax.fill_between(xb, stats.norm.pdf(xb, mu_f, sd_f), fc="C0", alpha=0.25, lw=0)
    ax.plot(x[xc], q_f[xc], color="C0", lw=2,
            label=f"forward fit $\\mathcal{{N}}({abs(mu_f):.0f}, {sd_f:.2f}^2)$:\nmode-covering (maximum likelihood)")
    ax.plot(x[xc], gauss(rev.x)[xc], color="C1", lw=2, ls="--",
            label=f"reverse fit $\\mathcal{{N}}({mu_r:.2f}, {sd_r:.2f}^2)$: mode-seeking")
    ax.plot(x[xc], stats.norm.pdf(x[xc], -mu_r, sd_r), color="C1", lw=1.6, ls=":", label="its mirror image: equally good")
    ax.set_xlim(-9, 9); ax.set_ylim(0, 0.97)
    ax.legend(loc="upper center", fontsize=8, framealpha=0.95)
    pointer(ax, (0, 0.06), (0, 0.5), f"shaded: {middle_f:.0%} of the broad\nfit's mass lies in $|x| < 1.5$,\n"
            f"where the data have {middle_d:.1%}", color=DARK_BLUE, fontsize=8.5)
    ax.set_title("(c) One Gaussian $q$ fitted to two humps")
    ax.set_xlabel("$x$"); ax.set_ylabel("density")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def fig_information_diagram():
    """Section 5: joint, conditional and marginal entropies as lengths; mutual information is the overlap."""
    umbrella = np.array([[0.5, 0.1], [0.1, 0.3]])               # weather (rows) x umbrella (columns)
    prev, sens, spec = 0.01, 0.99, 0.95
    test = np.array([[sens * prev, (1 - sens) * prev],          # disease (rows) x test result + / - (columns)
                     [(1 - spec) * (1 - prev), spec * (1 - prev)]])
    for v, g in zip(test.ravel(), (0.0099, 0.0001, 0.0495, 0.9405)):
        check(v, g, 1e-12)

    def parts(J):
        hx, hy, hxy = entropy_bits(J.sum(axis=1)), entropy_bits(J.sum(axis=0)), entropy_bits(J)
        return dict(hx=hx, hy=hy, hxy=hxy, hy_x=hxy - hx, hx_y=hxy - hy, i=hx + hy - hxy)

    u, t = parts(umbrella), parts(test)
    check(u["hx"], 0.971, 5e-4); check(u["hxy"], 1.685, 5e-4); check(u["hy_x"], 0.7145, 5e-5); check(u["i"], 0.256, 5e-4)
    check(t["hx"], 0.0808, 5e-5); check(t["hy"], 0.3251, 5e-5); check(t["hxy"], 0.3651, 5e-5)
    check(t["i"], 0.0407, 5e-5); check(t["i"] / t["hx"], 0.50, 5e-3); check(t["hx_y"], 0.040, 5e-4)
    healthy = check(0.99 * Hb(0.95), 0.2835, 5e-5)              # the healthy's share of H(T | D)
    check(t["hy_x"] - healthy, 0.01 * Hb(0.99), 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    hh = 0.62
    for ax, d, (X, Y), xmax, title in (
            (axes[0], u, ("X", "Y"), 1.8, "(a) Weather $X$ and umbrella $Y$"),
            (axes[1], t, ("D", "T"), 0.39, "(b) Disease $D$ and test $T$, prevalence 1%\n(on a finer scale than (a))")):
        # each row: (start, end, colour, alpha); the row's label names the parts in order
        rows = {3: [(0, d["hxy"], "0.75", 1)],
                2: [(0, d["hx"], "C0", 0.55), (d["hx"], d["hxy"], "C1", 0.22)],
                1: [(0, d["hx_y"], "C0", 0.22), (d["hx_y"], d["hxy"], "C1", 0.55)],
                0: [(d["hx_y"], d["hx"], "C2", 0.25)]}
        for y, segs in rows.items():
            for x0, x1, col, al in segs:
                ax.barh(y, x1 - x0, left=x0, height=hh, color=col, alpha=al, ec="k", lw=0.8)
                if y == 0:
                    ax.barh(y, x1 - x0, left=x0, height=hh, fc="none", ec="C2", hatch="///", lw=0)
                small = (x1 - x0) / xmax < 0.12                   # the two 0.04-bit segments of (b)
                if small:                                         # too narrow to hold the number: write it under the bar
                    ax.annotate(f"{x1 - x0:.4f}", (x0, y - hh / 2), xytext=(2, -1.5), textcoords="offset points",
                                ha="left", va="top", fontsize=8, bbox=dict(WHITE_BOX, boxstyle="round,pad=0.08"),
                                zorder=5)
                else:
                    ax.text((x0 + x1) / 2, y, f"{x1 - x0:.4f}", ha="center", va="center", fontsize=8.5,
                            bbox=dict(WHITE_BOX, boxstyle="round,pad=0.08") if y == 0 else None, zorder=5)
        for xv in (d["hx_y"], d["hx"]):
            ax.axvline(xv, color=GREY_TEXT, ls=":", lw=1, zorder=0)
        ax.set_yticks([3, 2, 1, 0])
        ax.set_yticklabels([f"$H({X},{Y})$", f"$H({X}) + H({Y} \\mid {X})$", f"$H({X} \\mid {Y}) + H({Y})$",
                            f"$I({X}; {Y})$"])
        ax.set_xlim(0, xmax); ax.set_ylim(-0.6, 3.5)
        ax.tick_params(axis="y", length=0)                      # a tick mark beside "0.0401" would read as a minus sign
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        ax.set_xlabel("bits"); ax.set_ylabel("decomposition")
    axes[0].text(u["hx"] + 0.03, 0, "the overlap of the $H(X)$\nand $H(Y)$ bars", ha="left", va="center", fontsize=8.5)
    axes[1].text(t["hx"] + 0.006, 0, f"the test removes {t['i'] / t['hx']:.0%} of\nthe {t['hx']:.4f} bits about $D$",
                 ha="left", va="center", fontsize=8.5)
    axes[1].text((t["hx"] + t["hxy"]) / 2, 2 - 0.2, f"({healthy:.4f} of it from the 5% false alarms)",
                 ha="center", va="center", fontsize=8, color="0.25")
    fig.tight_layout()
    return fig


def fig_elbo_jensen():
    """Section 6: the ELBO is E_q[ln w] for the importance weight w = p(x, z)/q(z), whose q-average is p(x)."""
    prior = np.array([0.5, 0.5])
    lik = np.array([0.8, 0.2])
    joint = prior * lik
    evidence = check(joint.sum(), 0.5, 1e-12)
    log_ev = check(np.log(evidence), -0.693, 5e-4)
    post = joint / evidence
    check(post[0], 0.8, 1e-12)

    def kl(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        m = a > 0
        return float(np.sum(a[m] * np.log(a[m] / b[m])))

    def elbo(qv):
        qv = np.asarray(qv, float)
        m = qv > 0
        return float(np.sum(qv[m] * np.log(joint[m] / qv[m])))

    qs = [(np.array([0.5, 0.5]), "C0", "D"), (np.array([0.95, 0.05]), "C1", "D"), (post, "C2", "*")]
    for (qv, _, _), e_guide, rec_guide, klp_guide in zip(qs, (-0.916, -0.787, -0.693), (-0.916, -0.292, -0.500),
                                                         (0.0, 0.495, 0.193)):
        w = joint / qv
        check(qv @ w, evidence, 1e-12)                          # every q averages w to p(x)
        check(elbo(qv), e_guide, 5e-4)
        check(qv @ np.log(w), elbo(qv), 1e-12)
        check(qv @ np.log(lik), rec_guide, 5e-4); check(kl(qv, prior), klp_guide, 5e-4)
        check(log_ev - elbo(qv), kl(qv, post), 1e-12)           # the gap is KL(q || posterior)
    gap0 = check(log_ev - elbo(qs[0][0]), 0.223, 5e-4)
    gap1 = check(log_ev - elbo(qs[1][0]), 0.094, 5e-4)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    names = ("$q = (0.5, 0.5)$", "$q = (0.95, 0.05)$", "$q$ = posterior $(0.8, 0.2)$")

    def draw_q(ax, scale, ms_diamond, ms_star):
        """The chords of the two q's (discs of area proportional to q(z)) and the three ELBO marks at w = p(x)."""
        for qv, col, mk in qs:
            e = elbo(qv)
            if mk == "*":
                ax.plot([evidence], [e], "*", color=col, ms=ms_star, mec="k", mew=0.6, zorder=7)
                continue
            w = joint / qv
            ax.plot(w, np.log(w), color=col, lw=1.6, zorder=3)
            if scale:                                           # a white rim would swallow the tiny q = 0.05 disc
                ax.scatter(w, np.log(w), s=scale * qv, color=col, edgecolors=["white" if v >= 0.1 else col for v in qv],
                           linewidths=1, zorder=5)
            ax.plot([evidence], [e], "D", color=col, ms=ms_diamond, mec="k", mew=0.8, zorder=6)

    ax = axes[0]
    ww = np.linspace(0.16, 2.15, 400)
    ax.plot(ww, np.log(ww), color="k", lw=1.8, zorder=2)
    ax.axvline(evidence, color=GREY_TEXT, ls=":", lw=1.2, zorder=1)
    ax.text(evidence + 0.03, 0.78, "every $q$ with both $q(z) > 0$\naverages $w$ to $p(x) = 0.5$", ha="left", va="top",
            fontsize=8.5, color=GREY_TEXT)                      # q(z) = 0 for one z would drop that z's p(x, z)
    draw_q(ax, 150, 6, 13)
    # label offsets (points) beside each disc; w = 0.8 sits above-left, where no chord crosses it
    w_offsets = {0.8: ((-8, 8), "right"), 0.2: ((8, -10), "left"), 0.421: ((-12, 0), "right"), 2.0: ((-6, 8), "right")}
    for (qv, _, _) in qs[:2]:
        for wz in joint / qv:
            off, ha = w_offsets[round(wz, 3)]
            label(ax, (wz, np.log(wz)), f"$w = {wz:.3g}$", offset=off, ha=ha, va="center", fontsize=8, color="0.3")
    ax.set_xlim(0, 2.15); ax.set_ylim(-1.8, 0.85)
    ax.set_title("(a) ELBO = average of $\\ln w$ (a chord);\n$\\log p(x) = \\ln$ of the average $w$ (the curve)")
    ax.set_xlabel("importance weight $w(z) = p(x, z)\\,/\\,q(z)$; disc area $\\propto q(z)$")
    ax.set_ylabel("$\\ln w$ (nats)")

    # a magnified view of w = p(x), where the three ELBOs and the curve meet
    axin = ax.inset_axes([0.53, 0.12, 0.44, 0.39])
    wz = np.linspace(0.44, 0.56, 200)
    axin.plot(wz, np.log(wz), color="k", lw=1.8, zorder=2)
    axin.axvline(evidence, color=GREY_TEXT, ls=":", lw=1, zorder=1)
    draw_q(axin, 0, 7, 15)
    # the level log p(x) that both gap arrows end on (the curve reaches it only at w = 0.5, between the arrows);
    # it stops just past the orange arrow, so it does not run through the "gap 0.094" label
    axin.hlines(log_ev, 0.44, evidence + 0.014, colors="k", lw=0.9, linestyles="-.", zorder=1)
    for (qv, col, _), dx, txt_off, ha in zip(qs[:2], (-0.012, 0.012), ((-4, -14), (4, 10)), ("right", "left")):
        e = elbo(qv)
        axin.annotate("", xy=(evidence + dx, log_ev), xytext=(evidence + dx, e), zorder=6,
                      arrowprops=dict(arrowstyle="<|-|>", color=col, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=8))
        axin.annotate(f"gap {log_ev - e:.3f}", (evidence + dx, (log_ev + e) / 2), textcoords="offset points",
                      xytext=txt_off, ha=ha, va="center", fontsize=8, color=DARK_BLUE if col == "C0" else DARK_ORANGE,
                      zorder=7)
    axin.set_xlim(0.44, 0.56); axin.set_ylim(-0.96, -0.64)
    axin.set_xticks([0.45, 0.5, 0.55]); axin.set_yticks([-0.9, -0.8, -0.7])
    axin.tick_params(labelsize=7, pad=1.5)
    axin.set_title("zoom at $w = 0.5$; each gap\nis $D_{\\mathrm{KL}}(q \\,\\|\\, p(z \\mid x))$", fontsize=8)
    axin.set_xlabel("$w$", fontsize=7.5, labelpad=0.5); axin.set_ylabel("$\\ln w$", fontsize=7.5, labelpad=0.5)
    ax.indicate_inset_zoom(axin, edgecolor="0.3", lw=0.8)

    ax = axes[1]
    qq = np.linspace(0, 1, 401)
    rec = qq * np.log(lik[0]) + (1 - qq) * np.log(lik[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        klp = np.nan_to_num(qq * np.log(qq / prior[0])) + np.nan_to_num((1 - qq) * np.log((1 - qq) / prior[1]))
    el = rec - klp
    check(el[0], np.log(joint[1]), 1e-12); check(el[-1], np.log(joint[0]), 1e-12)
    ax.fill_between(qq, el, log_ev, color="C3", alpha=0.15, lw=0,
                    label="gap $= D_{\\mathrm{KL}}(q \\,\\|\\, p(z \\mid x))$")
    ax.axhline(log_ev, color="k", lw=1, ls="-.", label=f"$\\log p(x) = {log_ev:.3f}$")
    ax.plot(qq, rec, color="0.35", lw=1.6, ls="--", label="reconstruction $\\mathbb{E}_q[\\ln p(x \\mid z)]$")
    ax.plot(qq, -klp, color="0.35", lw=1.8, ls=":", label="$-D_{\\mathrm{KL}}(q \\,\\|\\, \\mathrm{prior})$")
    ax.plot(qq, el, color="k", lw=2, label="ELBO = their sum")
    for (qv, col, mk) in qs:
        ax.plot([qv[0]], [elbo(qv)], mk, color=col, ms=13 if mk == "*" else 6.5, mec="k", mew=0.6 if mk == "*" else 0.8,
                zorder=6)
    h, lab = ax.get_legend_handles_labels()
    order = [4, 2, 3, 1, 0]                                     # ELBO, its two terms, the ceiling, the gap
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="lower right", fontsize=8.5, framealpha=0.95)
    ax.set_xlim(0, 1); ax.set_ylim(-2.4, 0.1)
    ax.set_title("(b) Two terms pull against each other;\nthey balance at the posterior, $q(z{=}1) = 0.8$")
    ax.set_xlabel("$q(z = 1)$"); ax.set_ylabel("nats")

    handles = [Line2D([], [], ls="none", marker="D", color=col, mec="k", ms=6.5) if mk == "D" else
               Line2D([], [], ls="none", marker="*", color=col, mec="k", ms=13) for (_, col, mk) in qs]
    minus = lambda v: f"{v:.3f}".replace("-", "−")              # noqa: E731  (a true minus sign in plain text)
    labels = [f"{names[0]}: ELBO {minus(elbo(qs[0][0]))}, gap {gap0:.3f}",
              f"{names[1]}: ELBO {minus(elbo(qs[1][0]))}, gap {gap1:.3f}",
              f"{names[2]}: ELBO $= \\log p(x) = {log_ev:.3f}$, gap 0"]
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, -0.01), columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def fig_maxent_frontier():
    """Section 7: every PMF as a point (mean, entropy); the maximum-entropy family is the top edge."""
    faces = np.arange(1, 7)
    theta, p_die = maxent_for_mean(faces, 4.5)
    check(theta, 0.371, 5e-4); check(np.exp(theta), 1.45, 5e-3)
    for v, g in zip(p_die, (0.054, 0.079, 0.114, 0.165, 0.240, 0.347)):
        check(v, g, 5e-4)
    h_star = check(entropy_bits(p_die), 2.328, 5e-4)
    h_fair = check(np.log2(6), 2.585, 5e-4)
    check(h_fair - h_star, 0.257, 5e-4)
    alt = np.array([0, 0, 0, 0.5, 0.5, 0])
    check(alt @ faces, 4.5, 1e-12); h_alt = check(entropy_bits(alt), 1.0, 1e-12)
    low = np.array([0.125, 0, 0, 0, 0.875, 0])                  # the least uncertain PMF with mean 4.5
    check(low @ faces, 4.5, 1e-12)
    means = np.linspace(1, 6, 601)
    up, lo = entropy_edges(faces, means)
    h_low = check(lo[np.argmin(np.abs(means - 4.5))], entropy_bits(low), 1e-12)

    scores = np.array([2.0, 1.0, 0.0, -1.0])
    temps = {}
    for T, e_g, h_g in ((0.5, None, 0.657), (1, 1.49, 1.37), (2, 1.08, 1.80)):
        pT = tilted(scores, 1 / T)
        es, hs = pT @ scores, entropy_bits(pT)
        if e_g is not None:
            check(es, e_g, 5e-3)
        check(hs, h_g, 5e-3 if T != 0.5 else 5e-4)
        temps[T] = (es, hs)
    check(tilted(scores, 1.0)[0], 0.644, 5e-4); check(tilted(scores, 0.5)[0], 0.455, 5e-4)
    smeans = np.linspace(-1, 2, 601)
    sup, slo = entropy_edges(scores, smeans)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))

    ax = axes[0]
    ax.fill_between(means, lo, up, color="0.85", lw=0)
    ax.plot(means, up, color="C0", lw=2)
    ax.plot(means, lo, color="0.55", lw=0.8)
    ax.plot([4.5, 4.5], [h_low, h_star], color="k", lw=2.2, solid_capstyle="butt", zorder=4)
    ax.plot([3.5], [h_fair], "o", color="k", ms=6, zorder=6)
    ax.plot([4.5], [h_star], "*", color="C0", ms=16, mec="k", mew=0.6, zorder=6)
    ax.plot([4.5], [h_alt], "s", color="C3", ms=7, mec="white", zorder=6)
    ax.plot([4.5], [h_low], "o", color="0.45", ms=5, zorder=6)
    ax.text(3.5, h_fair + 0.07, f"fair die: {h_fair:.3f}", ha="center", va="bottom", fontsize=8.5)
    pointer(ax, (4.5 + 0.05, h_star + 0.02), (5.3, 2.56), f"$p(k) \\propto e^{{{theta:.3f}k}}$:\n{h_star:.3f} bits",
            color=DARK_BLUE, fontsize=9.5)                      # 9.5 pt keeps the exponent 0.371 legible
    pointer(ax, (4.5 - 0.06, h_alt), (3.5, 1.02),
            "$(0, 0, 0, 0.5, 0.5, 0)$: 1 bit;\nit claims that faces\n1, 2, 3 and 6 never occur",
            color=DARK_RED, fontsize=8.5)
    ax.text(4.40, h_low - 0.09, f"least:\n{h_low:.3f}", ha="center", va="top", fontsize=8, color=GREY_TEXT)  # in the valley
    ax.text(4.42, 1.75, "all PMFs\nwith mean 4.5", ha="right", va="center", fontsize=8.5)
    ax.text(2.35, 1.3, "all PMFs on\n$\\{1, \\ldots, 6\\}$", ha="center", va="center", fontsize=8.5, color=GREY_TEXT)
    ax.text(1.05, 2.56, "top edge: the\nexponential family,\nmax-ent per mean", ha="left", va="center",
            fontsize=8.5, color=DARK_BLUE)
    ax.set_xlim(1, 6); ax.set_ylim(0, 2.85)                     # headroom: "fair die" and the top-left label clear the spine
    ax.set_title("(a) Every die distribution is a point;\nmaximum entropy is the top edge")
    ax.set_xlabel("mean of the die"); ax.set_ylabel("entropy (bits)")

    ax = axes[1]
    ax.fill_between(smeans, slo, sup, color="0.85", lw=0)
    pos_T = smeans >= 0.5
    ax.plot(smeans[pos_T], sup[pos_T], color="C0", lw=2)
    ax.plot(smeans[~pos_T], sup[~pos_T], color="C0", lw=1, ls="--")
    ax.plot(smeans, slo, color="0.55", lw=0.8)
    for es, hs in (temps[0.5], temps[1], temps[2], (0.5, 2.0), (2.0, 0.0)):
        ax.plot([es], [hs], "o", color="C0", ms=6.5, mec="k", mew=0.8, zorder=6, clip_on=False)
    # labels sit outside the arch, to its upper right (E[s] cannot exceed max(s) = 2, so the strip beyond is empty)
    for T in (0.5, 1, 2):
        es, hs = temps[T]
        txt = f"$T = {T:g}$:\n{hs:.3f} bits" if T == 0.5 else f"$T = {T}$: $\\mathbb{{E}}[s] = {es:.2f}$,\n{hs:.2f} bits"
        label(ax, (es, hs), txt, color=DARK_BLUE, offset=(7, 3), ha="left", va="bottom", fontsize=8.5)
    label(ax, (0.5, 2.0), "$T \\to \\infty$: uniform, 2 bits", color=DARK_BLUE, offset=(0, 7), ha="center", fontsize=8.5)
    label(ax, (2.0, 0.0), "$T \\to 0$:\nargmax", color=DARK_BLUE, offset=(6, 3), ha="left", fontsize=8.5)
    ax.annotate("", xy=(0.68, 1.72), xytext=(1.62, 0.95),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2, connectionstyle="arc3,rad=0.25"))
    ax.text(0.95, 1.2, "raising $T$", fontsize=9, ha="center", va="center")
    ax.text(-0.12, 1.12, "dashed: $T < 0$\n(favours low\nscores)", fontsize=8.5, color=GREY_TEXT, ha="center",
            va="center")
    ax.set_xlim(-1, 2.6); ax.set_ylim(0, 2.35)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1, 1.5, 2])
    ax.set_title("(b) softmax$(s/T)$ is the top edge\nfor the scores $s = (2, 1, 0, -1)$")
    ax.set_xlabel("expected score $\\mathbb{E}[s]$"); ax.set_ylabel("entropy (bits)")
    fig.tight_layout()
    return fig


FIGURES = {
    "conditioning-chord": fig_conditioning_chord,
    "huffman-kraft": fig_huffman_kraft,
    "arithmetic-coding": fig_arithmetic_coding,
    "cross-entropy-areas": fig_cross_entropy_areas,
    "kl-direction": fig_kl_direction,
    "information-diagram": fig_information_diagram,
    "elbo-jensen": fig_elbo_jensen,
    "maxent-frontier": fig_maxent_frontier,
}


def main():
    ap = argparse.ArgumentParser(description="Draw the Module 14 concept-guide figures.")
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
