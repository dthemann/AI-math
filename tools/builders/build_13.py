#!/usr/bin/env python3
"""Builder for Module 13 — Linear Models and Regularisation.

Generates lesson.ipynb, exercises.ipynb and solutions.ipynb into
part-5-learning-theory/13-linear-models-and-regularization. Hidden answers for
the exercise self-checks are computed here by *executing the solution code*.
"""
import pathlib
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repo root (tools/builders/ -> repo)
sys.path.insert(0, str(ROOT / "tools"))
from nbbuild import Notebook, ExerciseSet, sha_of  # noqa: E402

import numpy as np  # noqa: E402

MOD = ROOT / "part-5-learning-theory/13-linear-models-and-regularization"
warnings.filterwarnings("ignore")


def safe_to_hash(x: float, decimals: int = 3, margin: float = 2e-4) -> float:
    """Assert that x is not within `margin` of a rounding boundary at `decimals` places."""
    frac = abs(x) * 10 ** decimals
    dist = abs(frac - np.floor(frac) - 0.5)   # distance (in units of the last digit) to the .5 boundary
    assert dist > margin * 10 ** decimals, f"hidden value {x!r} too close to a rounding boundary"
    return x


# =============================================================================
# LESSON NOTEBOOK
# =============================================================================
nb = Notebook("Module 13 — Linear Models and Regularisation")

nb.md(r"""
This notebook walks through the ideas of the module with code you can edit and re-run:
empirical versus true risk, ordinary least squares derived three ways, polynomial features
and overfitting, ridge regression through the SVD, the lasso by coordinate descent, logistic
and Poisson regression fitted by Newton's method, the bias–variance decomposition measured by
simulation, cross-validation and learning curves, and the diagnostics that tell you when a
fit is lying.

Read the [concept guide](README.md) first, or keep it open alongside — every section here
mirrors a numbered section there. Code cells build each object **from scratch in NumPy**
first and then check against the scikit-learn call that does the same.
""")

nb.code(r"""
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, stats
from sklearn.datasets import load_breast_cancer, load_diabetes
rng = np.random.default_rng(42)
plt.rcParams["figure.figsize"] = (7, 4)
np.set_printoptions(precision=4, suppress=True)
warnings.filterwarnings("ignore")
""")

# ---------------------------------------------------------------- Section 1
nb.md(r"""
## 1. Empirical risk versus true risk

Supervised learning picks a function $f$ from a hypothesis class to minimise the
**empirical risk** $\hat R_n(f) = \frac1n\sum_i \ell(f(x_i), y_i)$, hoping that the
**true risk** $R(f) = \mathbb{E}[\ell(f(X), Y)]$ on fresh data is small too. The two are
not the same thing, and the gap between them grows with the flexibility of the class.

We generate $y = \sin(2\pi x) + \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, 0.3^2)$,
fit polynomials of increasing degree on $n = 30$ training points, and estimate the true risk
on 20,000 fresh points (a stand-in for the expectation we cannot compute).
""")

nb.code(r"""
def f_true(x):
    return np.sin(2 * np.pi * x)

sigma = 0.3
n_train = 30
x_tr = rng.uniform(0, 1, n_train)
y_tr = f_true(x_tr) + sigma * rng.normal(size=n_train)
x_fresh = rng.uniform(0, 1, 20_000)                     # "the population"
y_fresh = f_true(x_fresh) + sigma * rng.normal(size=20_000)

degrees = np.arange(0, 10)
emp_risk, true_risk = [], []
for d in degrees:
    coef = np.polyfit(x_tr, y_tr, d)                    # least squares in the polynomial basis
    emp_risk.append(np.mean((np.polyval(coef, x_tr) - y_tr) ** 2))
    true_risk.append(np.mean((np.polyval(coef, x_fresh) - y_fresh) ** 2))
emp_risk, true_risk = np.array(emp_risk), np.array(true_risk)

print("degree  empirical risk (train MSE)   true risk (fresh MSE)   gap")
for d, e, t in zip(degrees, emp_risk, true_risk):
    print(f"{d:6d}  {e:26.4f}   {t:21.4f}   {t - e:6.3f}")
print(f"\nirreducible noise sigma^2 = {sigma**2:.3f}")

plt.semilogy(degrees, emp_risk, "s--", label="empirical risk (training data)")
plt.semilogy(degrees, true_risk, "o-", label="true risk (20,000 fresh points)")
plt.axhline(sigma ** 2, color="gray", ls=":", label="noise floor sigma^2")
plt.title("Training error flatters the model; fresh data does not")
plt.xlabel("polynomial degree"); plt.ylabel("mean squared error (log scale)"); plt.legend(); plt.show()
""")

nb.md(r"""
Training error falls monotonically with the degree — a richer class always fits the data
it was fitted on at least as well. The true risk is lowest at degree 3 ($0.097$) and higher for
every larger degree (up to $0.14$ at degree 6). With a single training set of 30 points the
curve is bumpy rather than a clean U; Section 8 averages over 200 training sets and shows the
clean shape. Only the true risk respects the noise floor $\sigma^2 = 0.09$: the training error
dips below it from degree 3 on, and that optimism is exactly the gap. Everything that follows
in this module is about understanding, controlling and *estimating* that gap.

**Try it yourself:** set `n_train = 300` and re-run. The gap shrinks for every degree — more
data is the one regulariser that costs no bias.
""")

# ---------------------------------------------------------------- Section 2
nb.md(r"""
## 2. Ordinary least squares, three ways

For the model $y = \beta_0 + \beta_1 x$ on the five points of the concept guide, the OLS
coefficients can be reached by

1. **geometry** — the normal equations $X^\top X\hat\beta = X^\top y$ (the residual is
   orthogonal to the columns of $X$);
2. **calculus** — gradient descent on $\operatorname{RSS}(\beta) = \|y - X\beta\|^2$ with
   gradient $-2X^\top(y - X\beta)$;
3. **probability** — numerical maximum likelihood under $y_i \sim \mathcal{N}(\beta^\top x_i, \sigma^2)$.

We also compute the hat matrix $H$, leverages, $R^2$, $\hat\sigma^2 = \operatorname{RSS}/(n-p)$
and the standard error of the slope.
""")

nb.code(r"""
x5 = np.array([1., 2., 3., 4., 5.])
y5 = np.array([2., 3., 5., 4., 6.])
X5 = np.column_stack([np.ones(5), x5])
n, p = X5.shape

# (1) geometry: normal equations
beta_ne = np.linalg.solve(X5.T @ X5, X5.T @ y5)

# (2) calculus: gradient descent on RSS
beta_gd = np.zeros(2)
eta = 0.03          # stable iff eta < 2 / lambda_max((2/n) X^T X) = 0.0845; the slow direction (eigenvalue
                    # 0.85 of X^T X) then shrinks by 1 - eta (2/n) 0.85 = 0.99 per step, hence 3000 steps
for _ in range(3000):
    beta_gd -= eta * (-2 * X5.T @ (y5 - X5 @ beta_gd)) / n

# (3) probability: maximise the Gaussian log-likelihood numerically over (beta0, beta1, log sigma)
def neg_loglik(theta):
    b, log_s = theta[:2], theta[2]
    return -np.sum(stats.norm.logpdf(y5, loc=X5 @ b, scale=np.exp(log_s)))
res = optimize.minimize(neg_loglik, x0=np.array([0., 0., 0.]), method="BFGS")
beta_ml, sigma_ml = res.x[:2], np.exp(res.x[2])

print("normal equations:   ", beta_ne)
print("gradient descent:   ", beta_gd)
print("maximum likelihood: ", beta_ml, "  sigma_MLE^2 = %.4f" % sigma_ml**2)
print("np.linalg.lstsq:    ", np.linalg.lstsq(X5, y5, rcond=None)[0])

# hat matrix, residuals, fit statistics
H = X5 @ np.linalg.solve(X5.T @ X5, X5.T)
y_hat = H @ y5
e = y5 - y_hat
rss, tss = e @ e, ((y5 - y5.mean()) ** 2).sum()
sigma2_hat = rss / (n - p)
se = np.sqrt(np.diag(sigma2_hat * np.linalg.inv(X5.T @ X5)))
print("\nfitted values:", y_hat, "  residuals:", e)
print("X^T e = ", np.round(X5.T @ e, 10) + 0.0, " (residual orthogonal to the columns)")   # + 0.0 prints -0. as 0.
print("leverages h_ii:", np.diag(H), "  sum = %.1f = p" % np.trace(H))
print("RSS = %.2f, TSS = %.2f, R^2 = %.3f" % (rss, tss, 1 - rss / tss))
print("sigma^2 (unbiased, RSS/(n-p)) = %.4f   vs MLE RSS/n = %.4f" % (sigma2_hat, rss / n))
print("SE(beta) =", se, "  t for slope = %.2f, two-sided p = %.3f"
      % (beta_ne[1] / se[1], 2 * stats.t.sf(beta_ne[1] / se[1], df=n - p)))

xx = np.linspace(0.5, 5.5, 50)
plt.scatter(x5, y5, color="k", zorder=3, label="data")
plt.plot(xx, beta_ne[0] + beta_ne[1] * xx, label="OLS fit  y = 1.3 + 0.9 x")
plt.vlines(x5, y_hat, y5, color="tab:red", label="residuals")
plt.title("OLS: the fitted line makes the residuals orthogonal to (1, x)")
plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.show()
""")

nb.md(r"""
All three routes land on $\hat\beta = (1.3, 0.9)$, and `lstsq` agrees. Note the two noise
estimates: maximum likelihood divides the RSS by $n$ and is biased low; the unbiased estimate
divides by $n - p = 3$. The leverages $0.6, 0.3, 0.2, 0.3, 0.6$ sum to $p = 2$ and are largest
at the ends of the $x$-range — those points pull hardest on the line, which matters again in
Sections 9 and 10.
""")

# ---------------------------------------------------------------- Section 3
nb.md(r"""
## 3. Basis expansion and overfitting

A model that is linear in its *coefficients* can be as curved as you like in $x$: replace $x$
by features $\phi(x) = (1, x, x^2, \dots, x^k)$ and run the same least squares. Two things go
wrong when $k$ is large. Statistically, a degree-9 polynomial through 10 points interpolates
them exactly and oscillates wildly in between. Numerically, the columns $x^k$ have wildly
different scales and neighbouring ones rise almost in step, so the design matrix is badly
conditioned (Module 03) unless you **standardise** $x$ first.
""")

nb.code(r"""
x10 = np.linspace(0, 1, 10)
y10 = f_true(x10) + sigma * rng.normal(size=x10.size)
x_test = rng.uniform(0, 1, 2000)
y_test = f_true(x_test) + sigma * rng.normal(size=2000)
grid = np.linspace(0, 1, 300)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, d in zip(axes, [1, 3, 9]):
    coef = np.polyfit(x10, y10, d)
    tr_rmse = np.sqrt(np.mean((np.polyval(coef, x10) - y10) ** 2))
    te_rmse = np.sqrt(np.mean((np.polyval(coef, x_test) - y_test) ** 2))
    ax.plot(grid, f_true(grid), "k:", label="truth sin(2 pi x)")
    ax.plot(grid, np.polyval(coef, grid), label=f"degree {d} fit")
    ax.scatter(x10, y10, color="tab:red", zorder=3, label="10 training points")
    ax.set_ylim(-2, 2); ax.set_title(f"degree {d}: train RMSE {tr_rmse:.2f}, test RMSE {te_rmse:.2f}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
axes[0].legend(loc="lower left", fontsize=8)
fig.suptitle("Polynomial features: underfit (1), about right (3), interpolate the noise (9)")
plt.tight_layout(); plt.show()

# conditioning of the design matrix, raw versus standardised x
def poly_design(x, degree):
    return np.column_stack([x ** k for k in range(degree + 1)])
x_raw = np.linspace(0, 10, 11)
x_std = (x_raw - x_raw.mean()) / x_raw.std()
for d in [3, 6, 9]:
    print(f"degree {d}: condition number raw x = {np.linalg.cond(poly_design(x_raw, d)):10.3e}"
          f"   standardised x = {np.linalg.cond(poly_design(x_std, d)):10.3e}")
""")

nb.md(r"""
The degree-9 curve passes through every training point (train RMSE 0.00) yet its error on
fresh data (0.49) is far worse than the cubic's (0.31): it has memorised the noise, and the
wiggles between the points are the price. Degree 1 cannot bend at all and is worst of the
three on both counts. The condition numbers show the second problem: with raw $x \in [0, 10]$
the degree-9 design matrix is conditioned like $10^{11}$, so you lose about eleven digits in
the solve; standardising brings it down by seven orders of magnitude. **Always standardise
before adding powers or a penalty** — the next two sections rely on it.

**Try it yourself:** change the training sample to 30 points (`np.linspace(0, 1, 30)`).
Degree 9 is no longer an interpolant; how much does its test RMSE improve?
""")

# ---------------------------------------------------------------- Section 4
nb.md(r"""
## 4. Ridge regression: shrinkage along singular directions

Ridge minimises $\|y - X\beta\|^2 + \lambda\|\beta\|^2$ and has the closed form
$\hat\beta_\lambda = (X^\top X + \lambda I)^{-1}X^\top y$. Through the SVD $X = UDV^\top$,

$$\hat\beta_\lambda = \sum_j \frac{d_j}{d_j^2 + \lambda}\,\langle u_j, y\rangle\,v_j
\qquad\text{so each OLS component is multiplied by the filter factor } \frac{d_j^2}{d_j^2 + \lambda},$$

and the effective degrees of freedom are $\operatorname{df}(\lambda) = \sum_j d_j^2/(d_j^2+\lambda)$.

The design below has six standardised features of which $x_1$ is almost a copy of $x_0$
(correlation 0.98) and $x_3$ is moderately correlated with $x_2$. The true coefficients are
$(2, 0, -1.5, 0.8, 0, 0)$.
""")

nb.code(r"""
from sklearn.linear_model import Ridge

def make_design(n=60, seed=0):
    g = np.random.default_rng(seed)
    Z = g.normal(size=(n, 6))
    Z[:, 1] = Z[:, 0] + 0.2 * g.normal(size=n)          # x1 is a noisy copy of x0
    Z[:, 3] = 0.6 * Z[:, 2] + 0.8 * g.normal(size=n)    # x3 partly overlaps x2
    X = (Z - Z.mean(axis=0)) / Z.std(axis=0)            # standardise
    beta_true = np.array([2., 0., -1.5, 0.8, 0., 0.])
    y = X @ beta_true + 1.5 * g.normal(size=n)
    return X, y - y.mean(), beta_true                   # centred y: no intercept needed

Xr, yr, beta_true = make_design()
print("correlation(x0, x1) = %.3f" % np.corrcoef(Xr[:, 0], Xr[:, 1])[0, 1])

def ridge_closed_form(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

def ridge_svd(X, y, lam):
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt.T @ ((d / (d ** 2 + lam)) * (U.T @ y))

beta_ols = ridge_closed_form(Xr, yr, 0.0)
print("true coefficients:", beta_true)
print("OLS:              ", beta_ols, "  (x0 and x1 fight over the shared signal)")
for lam in [1., 10., 100.]:
    b = ridge_closed_form(Xr, yr, lam)
    assert np.allclose(b, ridge_svd(Xr, yr, lam))
    assert np.allclose(b, Ridge(alpha=lam, fit_intercept=False).fit(Xr, yr).coef_)
    print(f"ridge lambda={lam:5.0f}:", b, " ||beta|| = %.2f" % np.linalg.norm(b))
print("(closed form == SVD formula == sklearn.linear_model.Ridge for every lambda)")

# coefficient path, filter factors and effective degrees of freedom
lams = np.logspace(-2, 3, 60)
path = np.array([ridge_closed_form(Xr, yr, lam) for lam in lams])
U, d, Vt = np.linalg.svd(Xr, full_matrices=False)
print("\nsingular values of X:", d)
print("smallest right singular vector v_6 (the direction the data barely constrain):", Vt[-1])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for j in range(6):
    axes[0].semilogx(lams, path[:, j], label=f"beta_{j} (true {beta_true[j]:g})")
axes[0].axhline(0, color="gray", lw=0.5)
axes[0].set_title("Ridge coefficient path"); axes[0].set_xlabel("lambda"); axes[0].set_ylabel("coefficient")
axes[0].legend(fontsize=7, ncol=2)
for j in range(6):
    axes[1].semilogx(lams, d[j] ** 2 / (d[j] ** 2 + lams),
                     label=f"d_{j+1} = {d[j]:.2f}" + (" (direction x1 - x0)" if j == 5 else ""))
axes[1].semilogx(lams, (d[:, None] ** 2 / (d[:, None] ** 2 + lams[None, :])).sum(0) / 6, "k--", label="df(lambda) / 6")
axes[1].set_title("Filter factors d_j^2 / (d_j^2 + lambda)"); axes[1].set_xlabel("lambda"); axes[1].set_ylabel("fraction of OLS component kept")
axes[1].legend(fontsize=7)
for ax in axes:
    for l in (1, 10, 100):                                # the lambdas quoted in the text below
        ax.axvline(l, color="gray", lw=0.5, ls=":")
plt.tight_layout(); plt.show()
""")

nb.md(r"""
OLS splits the shared signal between $x_0$ and $x_1$ almost arbitrarily ($3.60$ and $-1.46$
where the truth is $2$ and $0$ — note the opposite signs). The smallest singular value,
$d_6 \approx 0.94$, belongs to the direction $v_6 \approx (x_1 - x_0)/\sqrt2$ — exactly the
"difference" the data cannot resolve — and its filter factor ($0.47$ at $\lambda = 1$, $0.08$
at $\lambda = 10$) is the first to collapse as $\lambda$ grows. By $\lambda = 10$ the two
coefficients are $1.14$ and $0.74$: both positive, both wrong individually, but their *sum*
($1.88$, the quantity the data actually determine) is close to the true $2$. The other
directions, with $d_j^2$ between 22 and 129, keep 69–93 % of their weight at $\lambda = 10$ and
are only seriously shrunk when $\lambda$ reaches their scale. The effective degrees of freedom
slide from 6 towards 0: $5.4$ at $\lambda = 1$, $4.3$ at $\lambda = 10$, $1.9$ at $\lambda = 100$
(the dotted vertical lines in both panels mark these three values of $\lambda$).

The next cell draws the same story in the plane of the two twins: the residual sum of squares
as a function of $(\beta_0, \beta_1)$, with the other four coefficients held at their OLS
values, and the ridge path running through it.
""")

nb.code(r"""
# Ridge in the (beta_0, beta_1) plane: the data pin down the sum of the twins, not their difference
R_rest = yr - Xr[:, 2:] @ beta_ols[2:]                     # hold beta_2..beta_5 at their OLS values
b0g, b1g = np.meshgrid(np.linspace(-0.5, 4.5, 151), np.linspace(-2.5, 2.5, 151))
rss_01 = ((R_rest[:, None] - Xr[:, :2] @ np.vstack([b0g.ravel(), b1g.ravel()])) ** 2).sum(axis=0).reshape(b0g.shape)
rss_min = rss_01.min()
lam_fine = np.logspace(-2, 3, 200)
path_fine = np.array([ridge_closed_form(Xr, yr, l) for l in lam_fine])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
cs = axes[0].contour(b0g, b1g, rss_01, levels=rss_min + np.array([5, 20, 50, 100, 200]), colors="gray", linewidths=0.8)
axes[0].clabel(cs, fmt=lambda v: f"+{v - rss_min:.0f}", fontsize=7)
axes[0].plot(path_fine[:, 0], path_fine[:, 1], color="tab:blue", lw=2, label="ridge path (lambda 0.01 to 1000)")
for l, mk in [(1, "o"), (10, "s"), (100, "^")]:
    b_l = ridge_closed_form(Xr, yr, l)
    axes[0].plot(b_l[0], b_l[1], mk, color="tab:blue", ms=7, label=f"lambda = {l}: ({b_l[0]:.2f}, {b_l[1]:.2f})")
axes[0].plot(*beta_ols[:2], "kX", ms=9, label=f"OLS ({beta_ols[0]:.2f}, {beta_ols[1]:.2f})")
axes[0].plot(2, 0, "r*", ms=13, label="truth (2, 0)")
axes[0].set_aspect("equal"); axes[0].legend(fontsize=7, loc="upper right")
axes[0].set_title("RSS contours (+ above the minimum) over (beta_0, beta_1)")
axes[0].set_xlabel("beta_0 (coefficient of x0)"); axes[0].set_ylabel("beta_1 (coefficient of x1)")
axes[1].semilogx(lam_fine, path_fine[:, 0] + path_fine[:, 1], color="tab:green", lw=2, label="sum beta_0 + beta_1")
axes[1].semilogx(lam_fine, path_fine[:, 0] - path_fine[:, 1], color="tab:purple", lw=2, ls="--", label="difference beta_0 - beta_1")
axes[1].axhline(2, color="k", ls=":", lw=1, label="true value of both (= 2)")
for l in (1, 10, 100):
    axes[1].axvline(l, color="gray", lw=0.5, ls=":")
axes[1].set_title("Ridge shrinks the poorly determined difference first")
axes[1].set_xlabel("lambda"); axes[1].set_ylabel("coefficient combination"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

nb.md(r"""
**Notice that** the contours form a long, thin valley along the line $\beta_0 + \beta_1 \approx 2.1$ — the
direction $v_6$ the data barely constrain — whose lowest point, the centre of every contour, is OLS at
$(3.60, -1.46)$, pushed far along the valley from the truth by the noise.
Ridge walks back along the valley floor: near $\lambda \approx 1.35$ it passes $(2.04, 0.05)$, almost exactly the
truth, and by $\lambda = 10$ the difference $\beta_0 - \beta_1$ has collapsed from $5.06$ to $0.41$ while the sum
has only moved from $2.14$ to $1.88$. The sum shrinks substantially only for $\lambda \gtrsim 30$ ($1.55$ at
$\lambda = 30$, $1.0$ at $\lambda = 100$). The difference is pushed past its true value of 2 towards 0, and that
overshoot is the bias ridge pays for removing the variance.

**Try it yourself:** in the Bayesian reading $\lambda = \sigma^2/\tau^2$. The noise here has
$\sigma = 1.5$; which prior standard deviation $\tau$ on the coefficients corresponds to
$\lambda = 10$? Does it look reasonable next to the true coefficients?
""")

# ---------------------------------------------------------------- Section 5
nb.md(r"""
## 5. Lasso: soft-thresholding and coordinate descent

The lasso minimises $\tfrac12\|y - X\beta\|^2 + \lambda\|\beta\|_1$. For an orthonormal design
the solution is the **soft-thresholding** of the OLS coefficients,
$S_\lambda(z) = \operatorname{sign}(z)\max(|z| - \lambda, 0)$; in general **coordinate descent**
applies the same operator one coordinate at a time to the partial residual:

$$\beta_j \leftarrow \frac{S_\lambda\!\left(x_j^\top r^{(j)}\right)}{\|x_j\|^2},
\qquad r^{(j)} = y - \sum_{k\ne j} x_k\beta_k .$$

scikit-learn's `Lasso(alpha)` minimises $\frac{1}{2n}\|y - X\beta\|^2 + \alpha\|\beta\|_1$,
so $\lambda = n\alpha$.
""")

nb.code(r"""
from sklearn.linear_model import Lasso

def soft_threshold(z, lam):
    return np.sign(z) * np.maximum(np.abs(z) - lam, 0.0)

def lasso_cd(X, y, lam, n_iter=500):
    n, p = X.shape
    beta = np.zeros(p)
    r = y.copy()                                    # full residual y - X beta
    col_sq = (X ** 2).sum(axis=0)
    for _ in range(n_iter):
        for j in range(p):
            r += X[:, j] * beta[j]                  # partial residual without feature j
            beta[j] = soft_threshold(X[:, j] @ r, lam) / col_sq[j]
            r -= X[:, j] * beta[j]
    return beta

print("soft_threshold([3, -0.5, 1.2], 1) =", soft_threshold(np.array([3., -0.5, 1.2]), 1.0) + 0.0)   # + 0.0 prints -0. as 0.
for lam in [5., 20., 60.]:
    b_cd = lasso_cd(Xr, yr, lam)
    b_sk = Lasso(alpha=lam / len(yr), fit_intercept=False, tol=1e-10, max_iter=100_000).fit(Xr, yr).coef_
    print(f"lasso lambda={lam:4.0f}: {b_cd + 0.0}   max |ours - sklearn| = {np.abs(b_cd - b_sk).max():.1e}")
print("true:              ", beta_true)

# lasso path on the diabetes data (10 standardised features, centred target)
Xd, yd = load_diabetes(return_X_y=True)
names = load_diabetes().feature_names
Xd_s = (Xd - Xd.mean(axis=0)) / Xd.std(axis=0)
yd_c = yd - yd.mean()
alphas = np.logspace(-1, 1.8, 40)
lasso_path = np.array([lasso_cd(Xd_s, yd_c, a * len(yd_c), n_iter=300) for a in alphas])
n_nonzero = (np.abs(lasso_path) > 1e-8).sum(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
z = np.linspace(-3, 3, 200)
axes[0].plot(z, z, "k:", label="OLS (identity)")
axes[0].plot(z, soft_threshold(z, 1.0), label="lasso: soft threshold, lambda = 1")
axes[0].plot(z, z / 2, label="ridge: z / (1 + lambda), lambda = 1")
axes[0].set_title("Orthonormal design: how each penalty moves a coefficient")
axes[0].set_xlabel("OLS coefficient"); axes[0].set_ylabel("penalised coefficient"); axes[0].legend(fontsize=8)
for j in range(10):
    axes[1].semilogx(alphas, lasso_path[:, j], label=names[j])
axes[1].axhline(0, color="gray", lw=0.5)
y_lab = lasso_path[0].copy()                             # name each curve at its left end,
for _ in range(100):                                     # nudging labels apart where curves meet
    for j0, j1 in zip(np.argsort(y_lab)[:-1], np.argsort(y_lab)[1:]):
        if y_lab[j1] - y_lab[j0] < 3.0:
            push = (3.0 - (y_lab[j1] - y_lab[j0])) / 2
            y_lab[j0] -= push; y_lab[j1] += push
for j in range(10):
    axes[1].text(alphas[0] / 1.08, y_lab[j], names[j], color=f"C{j}", fontsize=7, ha="right", va="center")
axes[1].set_xlim(alphas[0] / 1.9, alphas[-1] * 1.15)
axes[1].set_title("Lasso path on the diabetes data (coordinate descent)")
axes[1].set_xlabel("alpha (sklearn convention, lambda = n alpha)"); axes[1].set_ylabel("standardised coefficient")
axes[1].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()
for a, k in zip(alphas[::8], n_nonzero[::8]):
    print(f"alpha = {a:6.2f}: {k:2d} non-zero coefficients")
""")

nb.md(r"""
Our twenty-line coordinate descent matches scikit-learn to about $10^{-10}$. On the synthetic
design the lasso does what ridge cannot: already at $\lambda = 5$ it sets the coefficient of
the near-duplicate $x_1$ to exactly zero and gives $x_0$ its full weight ($2.00$, the truth);
at $\lambda = 20$ the other two irrelevant coefficients ($x_4$, $x_5$) join $x_1$ at exactly
zero, so all three true zeros are found, while the survivors are shrunk ($x_3$ to $0.05$, just
before it too is dropped at $\lambda \approx 21$). Which of two near-duplicates survives is
decided by tiny differences in correlation with $y$ — the *choice* between them is arbitrary,
the *selection* of the pair is not. On the diabetes data the path shows the order in which
features enter as the penalty relaxes (read the right panel from right to left; each curve is
named at its left end): `bmi` and `s5` (a serum triglyceride measure) first, then blood
pressure and `s3`, then sex, `s6` and `s1`. `s4` and `s2` stay at zero for most of the path
because they are highly correlated with features already in (`s2` with `s1` at $0.90$, `s4`
with `s3` at $-0.74$) and add little once those are in. `age` also enters only at the far left
($\alpha \approx 0.24$, about where `s2` does), but it stays close to zero ($-0.28$ at
$\alpha = 0.1$) because its own effect is negligible. Variables can also leave: `s3` drops out
again at the far left, once `s1` and `s2` are both in.

The next cell puts ridge and the lasso side by side on the synthetic design. Each path is
drawn against its own budget, the size of $\beta$ in that penalty's norm as a fraction of the
OLS size, so both run from 0 (everything shrunk away) to 1 (OLS).
""")

nb.code(r"""
# Ridge versus lasso on the same synthetic design, each against its own constraint budget
lam_max = np.abs(Xr.T @ yr).max()                        # for lambda >= lam_max the lasso solution is all zeros
lam_lasso = np.logspace(-1, np.log10(lam_max), 40)
path_lasso = np.array([lasso_cd(Xr, yr, l, n_iter=300) for l in lam_lasso])
path_ridge = np.array([ridge_closed_form(Xr, yr, l) for l in np.logspace(-2, 4, 80)])
budget_r = np.linalg.norm(path_ridge, axis=1) / np.linalg.norm(beta_ols)
budget_l = np.abs(path_lasso).sum(axis=1) / np.abs(beta_ols).sum()

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for j in range(6):
    axes[0].plot(budget_r, path_ridge[:, j], label=f"beta_{j} (true {beta_true[j]:g})")
    axes[1].plot(budget_l, path_lasso[:, j])
for l in (5.0, 20.0):
    bud = np.abs(lasso_cd(Xr, yr, l)).sum() / np.abs(beta_ols).sum()
    axes[1].axvline(bud, color="gray", ls=":", lw=1); axes[1].text(bud, 3.2, f" lambda = {l:g}", fontsize=8)
axes[0].set_title("Ridge: smooth shrinkage, no exact zeros"); axes[1].set_title("Lasso: piecewise linear, exact zeros")
axes[0].set_xlabel("||beta||_2 / ||beta_OLS||_2  (0 = all zero, 1 = OLS)")
axes[1].set_xlabel("||beta||_1 / ||beta_OLS||_1  (0 = all zero, 1 = OLS)")
axes[0].set_ylabel("coefficient"); axes[0].legend(fontsize=7, ncol=2, loc="upper left", title="same colours in both panels", title_fontsize=7)
for ax in axes:
    ax.axhline(0, color="gray", lw=0.5)
plt.tight_layout(); plt.show()
""")

nb.md(r"""
**Notice that** the ridge curves bend smoothly and never stay at zero — $\beta_1$ merely crosses it, at a
budget of about $0.63$ ($\lambda \approx 1.2$), on its way from $-1.46$ to positive values — and all six reach
zero together only at the far left, whereas the lasso curves are straight between kinks and hit zero at
definite points, where they stay. Reading the lasso panel from the right (OLS) to the left: the
near-duplicate $x_1$ is exactly zero for every $\lambda \ge 1.3$, $x_4$ from $\lambda \approx 8.6$ and $x_5$ from $\lambda \approx 19.4$, so by the $\lambda = 20$ line all three
truly irrelevant coefficients are zero; then $x_3$ ($\lambda \approx 21$), $x_2$ ($\lambda \approx 52$) and
finally $x_0$ ($\lambda \approx 108$, where the whole vector is zero) follow. Ridge instead ends with
$\beta_0 \approx \beta_1$: it splits the shared signal between the twins.

**Try it yourself:** turn `lasso_cd` into an elastic net by adding $\frac{\lambda_2}{2}\|\beta\|^2$ to the
objective; the update becomes $S_\lambda(x_j^\top r^{(j)})/(\|x_j\|^2 + \lambda_2)$. With $\lambda_2 = 20$, do
$x_0$ and $x_1$ now share the weight?
""")

# ---------------------------------------------------------------- Section 6
nb.md(r"""
## 6. Logistic regression by Newton's method (IRLS)

For binary $y$, $p(x) = \sigma(\beta^\top x)$ and the negative log-likelihood
$\ell(\beta) = \sum_i[\log(1 + e^{\beta^\top x_i}) - y_i\beta^\top x_i]$ has

$$\nabla\ell = X^\top(p - y), \qquad \nabla^2\ell = X^\top W X, \quad W = \operatorname{diag}(p_i(1-p_i)).$$

Newton's step $\beta \leftarrow \beta - (X^\top WX)^{-1}X^\top(p - y)$ is a weighted least-squares
fit, hence *iteratively reweighted least squares*. We add an L2 penalty $\frac{\lambda}{2}\|\beta_{1:}\|^2$
(not on the intercept) and fit the standardised breast-cancer data (569 tumours, 30 features,
target 1 = benign). scikit-learn's `LogisticRegression(C)` solves the same problem with
$\lambda = 1/C$.
""")

nb.code(r"""
from sklearn.linear_model import LogisticRegression

bc = load_breast_cancer()
Xb = (bc.data - bc.data.mean(axis=0)) / bc.data.std(axis=0)
yb = bc.target.astype(float)
Xb1 = np.column_stack([np.ones(len(yb)), Xb])          # intercept column first

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def logistic_nll(beta, X, y, lam, pen):
    z = X @ beta
    return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * lam * np.sum(pen * beta ** 2)

def logistic_newton(X, y, lam=1.0, n_iter=50, tol=1e-10):
    beta = np.zeros(X.shape[1])
    pen = np.ones(X.shape[1]); pen[0] = 0.0            # do not penalise the intercept
    history = [logistic_nll(beta, X, y, lam, pen)]
    for it in range(n_iter):
        p = sigmoid(X @ beta)
        grad = X.T @ (p - y) + lam * pen * beta
        W = p * (1 - p)
        Hess = X.T @ (W[:, None] * X) + lam * np.diag(pen)
        step = np.linalg.solve(Hess, grad)
        beta = beta - step
        history.append(logistic_nll(beta, X, y, lam, pen))
        if np.abs(step).max() < tol:
            break
    return beta, np.array(history)

lam = 1.0
beta_nt, hist = logistic_newton(Xb1, yb, lam=lam)
print("penalised negative log-likelihood per Newton iteration:")
print(np.round(hist, 4))

clf = LogisticRegression(C=1.0 / lam, tol=1e-10, max_iter=10_000).fit(Xb, yb)
beta_sk = np.r_[clf.intercept_, clf.coef_.ravel()]
print("\nmax |Newton - sklearn| = %.1e" % np.abs(beta_nt - beta_sk).max())
p_hat = sigmoid(Xb1 @ beta_nt)
print("training accuracy = %.4f" % np.mean((p_hat > 0.5) == yb))
print("calibration: mean predicted probability %.4f  vs  observed rate %.4f" % (p_hat.mean(), yb.mean()))
order = np.argsort(-np.abs(beta_nt[1:]))[:5]
print("\nlargest standardised effects (odds ratio per standard deviation of the feature):")
for j in order:
    print(f"  {bc.feature_names[j]:24s} beta = {beta_nt[1 + j]:7.3f}   odds ratio = {np.exp(beta_nt[1 + j]):.3f}")
""")

nb.md(r"""
Newton converges in about ten iterations and lands on the same coefficients as scikit-learn.
The calibration identity $\sum_i p_i = \sum_i y_i$ holds exactly: with an intercept, the score
equation forces the predicted probabilities to average to the observed rate. Each coefficient
is a log odds ratio per standard deviation: a tumour one standard deviation higher in "worst
texture" has about $0.27\times$ the odds of being benign, all else equal.

How fast is "about ten iterations"? The next cell runs plain gradient descent on the same
penalised objective and plots both methods' distance to the optimum.
""")

nb.code(r"""
# Newton versus gradient descent on the same penalised objective
lam_bc = 1.0   # the penalty behind beta_nt and hist above (Section 9 rebinds lam)
pen_bc = np.ones(Xb1.shape[1]); pen_bc[0] = 0.0
L_bc = np.linalg.eigvalsh(Xb1.T @ Xb1).max() / 4 + lam_bc  # largest curvature anywhere (at beta = 0): safe step 1/L
b_gd = np.zeros(Xb1.shape[1]); gd_hist = [logistic_nll(b_gd, Xb1, yb, lam_bc, pen_bc)]
for _ in range(2000):
    b_gd = b_gd - (Xb1.T @ (sigmoid(Xb1 @ b_gd) - yb) + lam_bc * pen_bc * b_gd) / L_bc
    gd_hist.append(logistic_nll(b_gd, Xb1, yb, lam_bc, pen_bc))
gap_gd = np.array(gd_hist) - hist[-1]                      # distance to the optimum after 0, 1, 2, ... steps
gap_nt = hist - hist[-1]
keep = gap_nt > 1e-13                                      # Newton's last iterates are optimal to machine precision
steps_nt = np.arange(len(gap_nt))[keep][1:]                # from step 1 on (a log axis has no step 0)
plt.loglog(np.arange(1, len(gap_gd)), gap_gd[1:], label=f"gradient descent, step 1/L (L = {L_bc:.0f})")
plt.loglog(steps_nt, gap_nt[steps_nt], "o-", label="Newton / IRLS")
for k in steps_nt[-3:]:
    plt.annotate(f"{gap_nt[k]:.1e}", (k, gap_nt[k]), textcoords="offset points", xytext=(8, 0), fontsize=8)
plt.title("Penalised logistic regression: distance to the optimum")
plt.xlabel("number of steps (log scale)"); plt.ylabel("objective minus its minimum (log scale)"); plt.legend(); plt.show()
print("gradient descent after 2000 steps is still %.3f above the minimum" % gap_gd[-1])
""")

nb.md(r"""
**Notice that** Newton's first four steps cut the distance by a factor of only 2 to 4 each — far from the
optimum the quadratic model behind each step is rough — and then the distance collapses: $3.5\times10^{-2}$,
$7.1\times10^{-5}$ and $3.6\times10^{-10}$ after steps 6, 7 and 8, the exponent roughly doubling each time. That
is quadratic convergence. Gradient descent with the safe step $1/L$ is still $0.056$ above the minimum after
2,000 steps. The safe step is set by the steepest curvature anywhere ($L \approx 1890$, at the starting point
$\beta = 0$), while the flattest direction has curvature of only about 1 (the penalty), so each step removes
only about $1/1890$ of the remaining error along it. Newton rescales every direction by its own curvature
(Module 05).
""")

nb.md(r"""
### Separable data: why the unpenalised MLE does not exist

If a hyperplane separates the classes perfectly, scaling $\beta$ up only makes the likelihood
better, so plain gradient ascent never stops. We compare eight points that are separable with
the same points after two labels are swapped.
""")

nb.code(r"""
xs = np.array([-2., -1.5, -1., -0.5, 0.5, 1., 1.5, 2.])
Xs1 = np.column_stack([np.ones(8), xs])
y_sep = (xs > 0).astype(float)                         # perfectly separable at x = 0
y_over = y_sep.copy(); y_over[2] = 1.0; y_over[5] = 0.0  # two labels swapped: overlapping

def gradient_ascent(X, y, lam=0.0, n_iter=3000, lr=0.5):
    beta = np.zeros(2); norms = []
    for _ in range(n_iter):
        p = sigmoid(X @ beta)
        beta += lr * (X.T @ (y - p) - lam * np.r_[0.0, beta[1]])
        norms.append(np.linalg.norm(beta))
    return beta, np.array(norms)

runs = {"separable, lambda = 0": gradient_ascent(Xs1, y_sep),
        "overlapping, lambda = 0": gradient_ascent(Xs1, y_over),
        "separable, lambda = 1": gradient_ascent(Xs1, y_sep, lam=1.0)}
for name, (b, norms) in runs.items():
    p = sigmoid(Xs1 @ b)
    nll = -np.sum(np.where(name.startswith("sep"), y_sep, y_over) * np.log(p)
                  + (1 - np.where(name.startswith("sep"), y_sep, y_over)) * np.log(1 - p))
    print(f"{name:26s} after 3000 steps: beta = {np.round(b, 4) + 0.0},  ||beta|| = {norms[-1]:6.2f},  NLL = {nll:.4f}")
    plt.semilogx(np.arange(1, 3001), norms, label=name)
plt.title("Gradient ascent on the log-likelihood: separable data never converges")
plt.xlabel("iteration"); plt.ylabel("||beta||"); plt.legend(); plt.show()
""")

nb.md(r"""
On the overlapping data the coefficients settle within a hundred steps. On the separable
data the norm keeps growing — slowly, because the gradient $X^\top(y - p)$ shrinks as the
probabilities saturate, but without limit. From about step 100 on the blue curve is close to a
straight line on this log-scaled axis: $\|\beta\|$ grows like $\log t$, by about 4.2 to 4.5 for
every tenfold increase in the number of steps (6.9 at step 100, 11.1 at step 1,000, 13.3 at step
3,000). The negative log-likelihood creeps towards zero, and
`np.linalg.solve` in a Newton implementation would eventually hit a singular $X^\top WX$.
The L2 penalty makes the objective strictly convex and the fit stops at a finite $\beta$. This
is why scikit-learn regularises by default and why "my logistic regression coefficients are
huge" usually means "my classes are (nearly) separable".

Why does the likelihood keep rewarding a larger $\beta$? The next cell draws the fitted
probability curve at four moments of the separable run, next to the penalised fit.
""")

nb.code(r"""
# Why the separable fit never stops: the likelihood rewards an ever steeper sigmoid
def ga_snapshots(y, lam=0.0, lr=0.5, n_iter=3000, snap_at=(10, 100, 1000, 3000)):
    # the same update as gradient_ascent, keeping beta at a few steps and the NLL at every step
    beta = np.zeros(2); snaps, nll = {}, np.empty(n_iter)
    for t in range(1, n_iter + 1):
        beta += lr * (Xs1.T @ (y - sigmoid(Xs1 @ beta)) - lam * np.r_[0.0, beta[1]])
        z = Xs1 @ beta
        nll[t - 1] = np.sum(np.logaddexp(0, z) - y * z)
        if t in snap_at:
            snaps[t] = beta.copy()
    return snaps, nll

snaps_sep, nll_sep = ga_snapshots(y_sep)
snaps_pen, _ = ga_snapshots(y_sep, lam=1.0)
_, nll_over = ga_snapshots(y_over)
xg8 = np.linspace(-3, 3, 400)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for c, (t, bt) in zip(plt.cm.Blues(np.linspace(0.4, 1.0, 4)), snaps_sep.items()):
    axes[0].plot(xg8, sigmoid(bt[0] + bt[1] * xg8), color=c, label=f"lambda = 0, step {t}: beta_1 = {bt[1]:.1f}")
bp_ = snaps_pen[3000]
axes[0].plot(xg8, sigmoid(bp_[0] + bp_[1] * xg8), "--", color="tab:green", lw=2, label=f"lambda = 1, step 3000: beta_1 = {bp_[1]:.2f}")
axes[0].scatter(xs, y_sep, color="k", zorder=3, label="the 8 separable points")
axes[0].set_title("Steeper is always better on separable data"); axes[0].set_xlabel("x"); axes[0].set_ylabel("fitted P(y = 1 | x)")
axes[0].legend(fontsize=7)
steps = np.arange(1, 3001)
axes[1].loglog(steps, nll_sep, label="separable, lambda = 0: NLL -> 0, never reached")
axes[1].loglog(steps, nll_over, "--", label="overlapping, lambda = 0: settles at %.2f" % nll_over[-1])
axes[1].set_title("Negative log-likelihood during gradient ascent"); axes[1].set_xlabel("iteration"); axes[1].set_ylabel("NLL (log scale)")
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

nb.md(r"""
**Notice that** every block of iterations makes the fitted sigmoid steeper — $\beta_1 = 3.8, 6.9, 11.1, 13.3$
after 10, 100, 1,000 and 3,000 steps — pushing each fitted probability closer to its 0/1 label, so the negative
log-likelihood keeps falling ($0.33, 0.065, 0.0077, 0.0026$) towards 0 without reaching it: the "best" curve is
a step at $x = 0$, which needs $\beta_1 = \infty$. The penalised fit (dashed, $\beta_1 = 1.35$) stops at a gentle
curve that still classifies all eight points correctly, and on the overlapping data the NLL settles at $4.23$
within ten steps.

**Try it yourself:** separable data are common in high dimensions, when $p$ is large relative to $n$. Fit
`logistic_newton` with `lam=0.0` to the first 100 rows of `Xb1` (31 columns) with `n_iter=10`, `20` and `30`,
and print `np.linalg.norm(beta)` and the last entry of the history: $\|\beta\|$ grows by about 26 per Newton
step (203, 466, 724) while the negative log-likelihood heads for 0. With the default `n_iter=50`, wrapped in
`try`/`except`, more and more weights $p_i(1 - p_i)$ become exactly 0 (once $\beta^\top x_i$ exceeds about 37,
$p_i$ rounds to 1 in floating point, so $1 - p_i = 0$), the steps blow up after about 40
iterations and `np.linalg.solve` finally fails with a singular $X^\top WX$ — the failure described above.
Then try `lam=1e-3`: about 17 Newton steps and a finite $\beta$.
""")

# ---------------------------------------------------------------- Section 7
nb.md(r"""
## 7. Generalised linear models: Poisson regression

A GLM pairs an exponential-family distribution with a link function; with the canonical link
the score equations are always $X^\top(y - \mu) = 0$ and Newton's method is IRLS with
$W_{ii} = \operatorname{Var}(y_i)$. For counts, $y_i \sim \text{Poisson}(\mu_i)$ with
$\log\mu_i = \log t_i + \beta^\top x_i$, where $t_i$ is the **exposure** (an offset with
coefficient fixed to 1). Below: synthetic motor-insurance claims — each policy has an exposure
between 0.2 and 1 years, a standardised driver-age score and an urban indicator, with true
coefficients $(-0.3, -0.35, 0.5)$. We fit by plain gradient ascent, by Newton, and with
`sklearn.linear_model.PoissonRegressor`, then compute the deviance.
""")

nb.code(r"""
from sklearn.linear_model import PoissonRegressor

n_pol = 600
age_z = rng.normal(size=n_pol)
urban = rng.binomial(1, 0.4, size=n_pol).astype(float)
exposure = rng.uniform(0.2, 1.0, size=n_pol)
Xp = np.column_stack([np.ones(n_pol), age_z, urban])
beta_pois_true = np.array([-0.3, -0.35, 0.5])
claims = rng.poisson(exposure * np.exp(Xp @ beta_pois_true)).astype(float)
offset = np.log(exposure)
print("policies: %d, total claims: %d, share with zero claims: %.2f" % (n_pol, claims.sum(), (claims == 0).mean()))

def poisson_loglik(beta, X, y, offset):
    eta = offset + X @ beta
    return np.sum(y * eta - np.exp(eta))               # up to the constant -sum(log y!)

# (a) gradient ascent on the log-likelihood: gradient X^T (y - mu)
beta_ga = np.zeros(3); ll_hist = []
for it in range(2000):
    mu = np.exp(offset + Xp @ beta_ga)
    beta_ga += 0.05 * Xp.T @ (claims - mu) / n_pol
    ll_hist.append(poisson_loglik(beta_ga, Xp, claims, offset))

# (b) Newton / IRLS: Hessian X^T diag(mu) X
beta_nt = np.zeros(3)
nt_ll = [poisson_loglik(beta_nt, Xp, claims, offset)]   # log-likelihood after 0, 1, 2, ... Newton steps
for it in range(25):
    mu = np.exp(offset + Xp @ beta_nt)
    step = np.linalg.solve(Xp.T @ (mu[:, None] * Xp), Xp.T @ (claims - mu))
    beta_nt += step
    nt_ll.append(poisson_loglik(beta_nt, Xp, claims, offset))
    if np.abs(step).max() < 1e-12:
        break

# (c) scikit-learn: model the *rate* y / t with sample weights t (equivalent to the offset)
pr = PoissonRegressor(alpha=0.0, tol=1e-12, max_iter=10_000).fit(Xp[:, 1:], claims / exposure, sample_weight=exposure)
beta_sk = np.r_[pr.intercept_, pr.coef_]

print("true coefficients:      ", beta_pois_true)
print("gradient ascent (2000): ", beta_ga)
print("Newton (%2d iterations):  " % (it + 1), beta_nt)
print("sklearn PoissonRegressor:", beta_sk)
print("baseline rate exp(b0) = %.2f claims per policy-year (a rural driver with an average age score)" % np.exp(beta_nt[0]))
print("rate ratios exp(b_age), exp(b_urban) = %.2f, %.2f  -> urban policies claim %.0f%% more often"
      % (np.exp(beta_nt[1]), np.exp(beta_nt[2]), 100 * (np.exp(beta_nt[2]) - 1)))

def poisson_deviance(y, mu):
    terms = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0) - (y - mu)
    return 2 * terms.sum()

mu_hat = np.exp(offset + Xp @ beta_nt)
mu_null = exposure * claims.sum() / exposure.sum()     # intercept-only model: one overall rate
print("\nresidual deviance = %.1f on %d degrees of freedom   (null deviance %.1f)"
      % (poisson_deviance(claims, mu_hat), n_pol - 3, poisson_deviance(claims, mu_null)))

# distance to the maximum log-likelihood after each step (the -sum(log y!) constant cancels)
ll_star = poisson_loglik(beta_nt, Xp, claims, offset)
gap_ga, gap_pn = ll_star - np.array(ll_hist), ll_star - np.array(nt_ll)
k_ga = gap_ga > 1e-12; k_pn = (gap_pn > 1e-12) & (np.arange(len(gap_pn)) > 0)
plt.loglog(np.arange(1, len(gap_ga) + 1)[k_ga], gap_ga[k_ga], label="gradient ascent (step 0.05 / n)")
plt.loglog(np.arange(len(gap_pn))[k_pn], gap_pn[k_pn], "o-", label="Newton / IRLS")
plt.title("Poisson regression: distance to the maximum log-likelihood")
plt.xlabel("number of steps (log scale)"); plt.ylabel("max log-lik minus log-lik (log scale)"); plt.legend(loc="lower center"); plt.show()
""")

nb.md(r"""
Three fits, one answer. Newton needs a handful of iterations where gradient ascent needs
hundreds, because the Hessian $X^\top\operatorname{diag}(\mu)X$ rescales each direction
correctly (Module 05). The plot shows the same picture as for logistic regression in Section 6:
Newton is about $10^{-7}$ below the maximum after three steps, while gradient ascent is still
$3.3$ below it after 100 steps and $0.03$ below after 500. The coefficients are read as **rate
ratios**: $e^{\hat\beta_{\text{urban}}}$ is the factor by which the claim rate is multiplied for
urban drivers, and $e^{\hat\beta_0}$ is the baseline rate itself. The residual deviance is
close to its degrees of freedom, as it should be for Poisson data with counts of this size
(about 0.6 claims per policy). For real claims the Pearson statistic
$\sum_i(y_i - \hat\mu_i)^2/\hat\mu_i$ is often 1.5–2 times its degrees of freedom
(overdispersion), a signal to inflate the standard errors; at real claim frequencies of
0.05–0.15 per policy the deviance itself falls below its degrees of freedom and cannot show
this (concept guide, Section 7).

The next cell makes the rate ratios visible: it bins the policies by age score and compares
the observed claim rate in each bin with the fitted curves.
""")

nb.code(r"""
# Rate ratios made visible: binned observed claim rates against the fitted log-linear rates
edges = np.quantile(age_z, np.linspace(0, 1, 9))                     # 8 bins with equal numbers of policies
age_bin = np.clip(np.searchsorted(edges, age_z, side="right") - 1, 0, 7)
aa = np.linspace(-2.6, 2.6, 100)
for u, col, mk, ls, name in [(0, "tab:blue", "o", "-", "rural"), (1, "tab:red", "s", "--", "urban")]:
    m = [(age_bin == k) & (urban == u) for k in range(8)]
    rate = np.array([claims[mb].sum() / exposure[mb].sum() for mb in m])          # claims per policy-year
    err = np.array([np.sqrt(claims[mb].sum()) / exposure[mb].sum() for mb in m])  # Poisson standard error
    plt.errorbar([age_z[mb].mean() for mb in m], rate, yerr=err, fmt=mk, color=col, capsize=3,
                 label=f"{name}: observed claims / exposure")
    plt.plot(aa, np.exp(beta_nt[0] + beta_nt[1] * aa + beta_nt[2] * u), color=col, ls=ls, label=f"{name}: fitted rate")
a0 = 1.8
plt.annotate("", xy=(a0, np.exp(beta_nt[0] + beta_nt[1] * a0 + beta_nt[2])), xytext=(a0, np.exp(beta_nt[0] + beta_nt[1] * a0)),
             arrowprops=dict(arrowstyle="<->"))
plt.text(a0 + 0.05, np.exp(beta_nt[0] + beta_nt[1] * a0 + beta_nt[2] / 2), f"x {np.exp(beta_nt[2]):.2f}", fontsize=9)
plt.yscale("log"); plt.yticks([0.3, 0.5, 1, 2, 3], ["0.3", "0.5", "1", "2", "3"])
plt.gca().yaxis.set_minor_formatter(plt.NullFormatter())
plt.title("Poisson GLM: the urban effect is the same ratio at every age")
plt.xlabel("standardised driver-age score"); plt.ylabel("claims per policy-year (log scale)"); plt.legend(fontsize=7); plt.show()
""")

nb.md(r"""
**Notice that** on the log scale the two fitted rate curves are parallel straight lines: one standard deviation
of the age score multiplies the claim rate by $e^{-0.42} = 0.66$, and being urban multiplies it by
$e^{0.44} = 1.55$ at every age. A log link turns additive effects on $\eta$ into multiplicative rate ratios. The
points are claims divided by exposure in eight age bins — the rate that the offset $\log t$ makes the model
describe — and 11 of the 16 lie within one error bar of their line and 15 within two, about what pure Poisson
noise produces (68 % and 95 %).
""")

# ---------------------------------------------------------------- Section 8
nb.md(r"""
## 8. The bias–variance decomposition, measured

For $y = f(x) + \varepsilon$ and a model $\hat f$ fitted on a random training set $D$,

$$\mathbb{E}\big[(y - \hat f(x))^2\big] = \sigma^2 + \big(f(x) - \mathbb{E}_D[\hat f(x)]\big)^2 + \mathbb{E}_D\big[(\hat f(x) - \mathbb{E}_D[\hat f(x)])^2\big].$$

The expectation over $D$ is exactly what a simulation can approximate: draw 200 training sets
of $n = 30$ points, fit a polynomial of each degree to each, and look at the spread of the 200
fitted curves on a test grid. We also measure the test error directly and check that the
three terms add up to it.
""")

nb.code(r"""
def bias_variance(degree, n_train=30, n_rep=200, sigma=0.3, seed=0):
    g = np.random.default_rng(seed)
    x_grid = np.linspace(0, 1, 101)
    f_grid = f_true(x_grid)
    preds = np.empty((n_rep, len(x_grid)))
    test_mse = np.empty(n_rep)
    for r in range(n_rep):
        x = g.uniform(0, 1, n_train)
        y = f_true(x) + sigma * g.normal(size=n_train)
        coef = np.polyfit(x, y, degree)
        preds[r] = np.polyval(coef, x_grid)
        y_grid = f_grid + sigma * g.normal(size=len(x_grid))          # fresh noisy targets
        test_mse[r] = np.mean((y_grid - preds[r]) ** 2)
    bias2 = np.mean((preds.mean(axis=0) - f_grid) ** 2)
    var = np.mean(preds.var(axis=0))
    return bias2, var, test_mse.mean(), preds, x_grid

degs = np.arange(0, 11)
table = np.array([bias_variance(d)[:3] for d in degs])
print("degree   bias^2   variance   noise   bias^2+var+noise   measured test MSE")
for d, (b2, v, m) in zip(degs, table):
    print(f"{d:6d}  {b2:7.4f}  {v:9.4f}  {sigma**2:6.3f}  {b2 + v + sigma**2:17.4f}  {m:18.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].semilogy(degs, table[:, 0], "o-", label="bias^2 (estimated)")
axes[0].semilogy(degs, table[:, 1], "s-", label="variance")
axes[0].semilogy(degs, np.full_like(degs, sigma ** 2, dtype=float), "k:", label="noise sigma^2")
axes[0].semilogy(degs, table[:, 2], "^-", label="test MSE")
axes[0].semilogy(degs, table[:, 1] / 200, color="gray", ls="--", lw=1,
                 label="Monte Carlo floor of bias^2 (variance / 200)")
axes[0].set_title("Bias^2 falls, variance rises: the U-curve"); axes[0].set_xlabel("polynomial degree"); axes[0].set_ylabel("error (log scale)")
axes[0].set_ylim(5e-5, 3e3)                                # head room for the legend above the curves
axes[0].legend(fontsize=7, loc="upper left")
for d, c in [(1, "tab:blue"), (3, "tab:green"), (9, "tab:red")]:
    _, _, _, preds, x_grid = bias_variance(d)
    for r in range(15):
        axes[1].plot(x_grid, preds[r], color=c, alpha=0.25, lw=0.8)
    axes[1].plot(x_grid, preds.mean(axis=0), color=c, lw=2, label=f"degree {d}: mean of 200 fits")
axes[1].plot(x_grid, f_true(x_grid), "k--", label="truth")
axes[1].set_ylim(-2.5, 2.5); axes[1].set_title("15 fitted curves per degree (thin) and their mean (thick)")
axes[1].set_xlabel("x"); axes[1].set_ylabel("prediction"); axes[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
""")

nb.md(r"""
The decomposition is exact up to Monte Carlo error: the sum of the three estimated terms
tracks the measured test MSE in every row. Degree 1 is all bias — the mean of its 200 fits is
a straight line through a sine. Degree 9 is all variance — the individual fits swing by
several units near the edges of the interval, though their *average* is close to the truth
except at the very edge, where even 200 fits are too few to average out the swings. Degree 3
balances the two best (test MSE $0.111$), with degrees 4 and 5 close behind. For degrees 8–10
the bias² estimate is itself Monte Carlo noise: the mean of 200 wildly varying fits is off by
about variance/200 in squared error (the dashed grey line), and the estimates are no larger than
that floor explains (below it at degrees 8 and 10, $0.035$ against $0.026$ at degree 9), so the
apparent rise at degrees 9 and 10 is not real bias. Regularisation moves
along the same trade-off without changing the degree: increasing $\lambda$ in ridge raises
bias and lowers variance exactly as decreasing the degree does here.

The table averages over the whole grid of inputs. The next cell zooms in on a single input,
$x_0 = 0.05$ near the left edge, and draws the 200 predictions there for degrees 1, 3 and 9.
""")

nb.code(r"""
# The decomposition at one input: 200 predictions at x0 = 0.05 for degrees 1, 3 and 9
i0 = 5                                                      # x_grid[5] = 0.05, near the edge of the data
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
for ax, d, c in zip(axes, [1, 3, 9], ["tab:blue", "tab:green", "tab:red"]):
    _, _, _, preds_d, x_grid = bias_variance(d)              # same seed as the table: the same 200 fits
    v, f0 = preds_d[:, i0], f_true(x_grid[i0])
    ax.hist(np.clip(v, -3, 4), bins=np.linspace(-3, 4, 71), color=c, alpha=0.6)
    ax.axvline(f0, color="k", ls="--", label=f"truth f(x0) = {f0:.2f}")
    ax.axvline(v.mean(), color=c, lw=2, label=f"mean of 200 fits = {v.mean():.2f}")
    n_out = int(((v < -3) | (v > 4)).sum())
    if n_out:
        ax.text(0.02, 0.97, f"{n_out} fits beyond the axis\n(min {v.min():.1f}, max {v.max():.1f}),\npiled at the edges",
                transform=ax.transAxes, va="top", fontsize=7)
    ax.set_title(f"degree {d}: bias^2 = {(v.mean() - f0) ** 2:.3f}, variance = {v.var():.3f}")
    ax.set_xlabel(f"prediction at x0 = {x_grid[i0]:.2f}")
    ax.set_ylabel("number of training sets (of 200)")
    ax.legend(fontsize=7, borderaxespad=0.3)
plt.tight_layout(); plt.show()
""")

nb.md(r"""
**Notice that** at $x_0 = 0.05$ the straight line's 200 predictions form a tight cluster (variance $0.041$)
centred $0.56$ above the truth, so its error there is almost all bias ($0.316$). The degree-9 predictions are
centred on the truth but spread over several units: their variance of $3.4$ comes mostly (about 90 %) from
the eight fits that shoot beyond the axis, to values between $-9.1$ and $17.2$. The cubic is both centred and
tight. Averaging bias² + variance over the grid of inputs and adding $\sigma^2 = 0.09$ gives the rows of the
table above.

**Try it yourself:** build the table with `bias_variance(d, n_train=300)`. The variance of degrees 0–3 drops
by roughly a factor of 10 (it scales like $p/n$), that of degrees 4 and 5 by about 20, and that of degrees
6–10 by factors of 50 to 10,000, because at $n = 30$ their variance came from wild swings at the edges. The
bottom of the U moves from degree 3 to degree 5: with more data you can afford a more flexible model.
""")

# ---------------------------------------------------------------- Section 9
nb.md(r"""
## 9. Cross-validation, the leave-one-out shortcut and learning curves

$k$-fold cross-validation estimates the true risk by holding out each fold in turn. We use it
to choose $\lambda$ for ridge on the diabetes data with all 65 degree-2 polynomial features
(10 linear, 10 squares, 45 interactions) — a setting where regularisation matters. One of the
squares, `sex^2`, duplicates `sex` exactly (sex takes only two values), so $X^\top X$ is
singular and only $\lambda > 0$ gives a unique fit. Error bars are the standard error of the
fold means; the **one-standard-error rule** picks the largest $\lambda$ whose error is within
one standard error of the minimum.
""")

nb.code(r"""
from sklearn.preprocessing import PolynomialFeatures

P = PolynomialFeatures(degree=2, include_bias=False).fit_transform(Xd)
P = (P - P.mean(axis=0)) / P.std(axis=0)   # scaled on all 442 rows: harmless here because it ignores y,
                                           # but a Pipeline would refit the scaling inside each training fold
n_d = len(yd)
print("design matrix with degree-2 features:", P.shape)

def kfold_indices(n, k, g):
    return np.array_split(g.permutation(n), k)

def ridge_with_intercept(Xtr, ytr, lam):
    mu, ym = Xtr.mean(axis=0), ytr.mean()
    b = np.linalg.solve((Xtr - mu).T @ (Xtr - mu) + lam * np.eye(Xtr.shape[1]), (Xtr - mu).T @ (ytr - ym))
    return b, mu, ym

def cv_ridge(X, y, lam, folds):
    fold_mse = []
    for f in range(len(folds)):
        test = folds[f]
        train = np.concatenate([folds[g] for g in range(len(folds)) if g != f])
        b, mu, ym = ridge_with_intercept(X[train], y[train], lam)   # centring learned on the training fold only
        pred = (X[test] - mu) @ b + ym
        fold_mse.append(np.mean((y[test] - pred) ** 2))
    return np.array(fold_mse)

folds = kfold_indices(n_d, 10, np.random.default_rng(0))
lams = np.logspace(-2, 4, 31)
cv = np.array([cv_ridge(P, yd, lam, folds) for lam in lams])          # shape (31, 10)
cv_mean, cv_se = cv.mean(axis=1), cv.std(axis=1, ddof=1) / np.sqrt(10)
i_best = int(np.argmin(cv_mean))
i_1se = int(np.max(np.where(cv_mean <= cv_mean[i_best] + cv_se[i_best])[0]))
print(f"lambda minimising CV error: {lams[i_best]:.1f}  (CV RMSE {np.sqrt(cv_mean[i_best]):.2f})")
print(f"one-standard-error rule:    {lams[i_1se]:.1f}  (CV RMSE {np.sqrt(cv_mean[i_1se]):.2f})")
print(f"smallest penalty on the grid (lambda = {lams[0]:g}, close to OLS): CV RMSE {np.sqrt(cv_mean[0]):.2f}")

plt.errorbar(lams, np.sqrt(cv_mean), yerr=cv_se / (2 * np.sqrt(cv_mean)), fmt="o-", capsize=3, label="10-fold CV RMSE +/- 1 SE")
plt.axvline(lams[i_best], color="tab:green", ls="--", label="minimum")
plt.axvline(lams[i_1se], color="tab:orange", ls=":", label="one-SE rule")
plt.axhline(np.sqrt(cv_mean[i_best] + cv_se[i_best]), color="gray", ls="--", lw=1,
            label="minimum + 1 SE (one-SE threshold)")
plt.xscale("log"); plt.title("Choosing lambda for ridge on 65 polynomial features (diabetes data)")
plt.xlabel("lambda"); plt.ylabel("cross-validated RMSE"); plt.legend(); plt.show()
""")

nb.md(r"""
The curve is the U of Section 8 seen through cross-validation: too little penalty and the 65
features overfit; too much and the model is pulled towards the mean. The minimum sits around
$\lambda \approx 100$, and the one-standard-error rule picks a larger, simpler model that is
statistically indistinguishable from it: the dashed grey line is the minimum plus one standard
error, and the rule takes the largest $\lambda$ whose point lies below it ($\lambda = 251$; the
next grid value, 398, misses by a hair, 57.19 against 57.17).

### The leave-one-out shortcut

For OLS, ridge and other penalised least-squares fits $\hat y = Hy$ the leave-one-out error needs
no refitting: $\operatorname{CV}_{\text{LOO}} = \frac1n\sum_i\big(\frac{y_i - \hat y_i}{1 - h_{ii}}\big)^2$.
This is not true of every linear smoother: for $k$-nearest neighbours, deleting a point changes its
neighbourhood and the shortcut fails (concept guide, Section 9). We verify the identity against brute
force (442 refits) for ridge; `RidgeCV` uses the same identity.
""")

nb.code(r"""
import time
from sklearn.linear_model import RidgeCV

def loo_ridge_shortcut(X, y, lam):
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    H = Xc @ np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T)
    h = np.diag(H) + 1.0 / len(y)                    # + 1/n: the intercept's share of the leverage
    e = yc - H @ yc
    return np.mean((e / (1 - h)) ** 2)

def loo_ridge_brute(X, y, lam):
    errs = []
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        b, mu, ym = ridge_with_intercept(X[m], y[m], lam)
        errs.append((y[i] - ((X[i] - mu) @ b + ym)) ** 2)
    return np.mean(errs)

lam = 100.0
t0 = time.time(); loo_fast = loo_ridge_shortcut(P, yd, lam); t_fast = time.time() - t0
t0 = time.time(); loo_slow = loo_ridge_brute(P, yd, lam); t_slow = time.time() - t0
print(f"LOO MSE at lambda = {lam:g}: shortcut {loo_fast:.6f} ({t_fast*1e3:.1f} ms)   brute force {loo_slow:.6f} ({t_slow*1e3:.0f} ms)")
loo_curve = np.array([loo_ridge_shortcut(P, yd, l) for l in lams])
rcv = RidgeCV(alphas=lams).fit(P, yd)                # efficient LOO internally
print(f"LOO-optimal lambda: ours {lams[np.argmin(loo_curve)]:.1f}   sklearn RidgeCV {rcv.alpha_:.1f}")
""")

nb.md(r"""
The shortcut agrees with 442 explicit refits to every printed digit and runs tens to hundreds
of times faster; compare the two timings printed above (the ratio depends on the machine). The
extra $1/n$ in the leverage is the intercept's contribution: the fitted value
$\bar y + \hat\beta^\top(x_i - \bar x)$ is a linear smoother whose hat matrix is
$\frac1n\mathbf{1}\mathbf{1}^\top + H_c$.

### Learning curves

Finally, plot training and validation error against the training-set size $n$ for an
underfitting, a reasonable and an overfitting model.
""")

nb.code(r"""
def learning_curve(degree, sizes, n_rep=40, sigma=0.3, seed=1):
    g = np.random.default_rng(seed)
    tr, va = [], []
    for n in sizes:
        tr_n, va_n = [], []
        for _ in range(n_rep):
            x = g.uniform(0, 1, n); y = f_true(x) + sigma * g.normal(size=n)
            coef = np.polyfit(x, y, degree)
            tr_n.append(np.mean((np.polyval(coef, x) - y) ** 2))
            xv = g.uniform(0, 1, 500); yv = f_true(xv) + sigma * g.normal(size=500)
            va_n.append(np.mean((np.polyval(coef, xv) - yv) ** 2))
        tr.append(np.mean(tr_n)); va.append(np.median(va_n))     # median: degree 9 at n = 12 has wild outliers
    return np.array(tr), np.array(va)

sizes = np.array([12, 15, 20, 30, 50, 80, 120, 200, 400])
fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, d in zip(axes, [1, 3, 9]):
    tr, va = learning_curve(d, sizes)
    ax.semilogx(sizes, tr, "s--", label="training error (mean of 40 runs)")
    ax.semilogx(sizes, va, "o-", label="validation error (median of 40 runs)")
    ax.axhline(sigma ** 2, color="gray", ls=":", label="noise floor")
    off = va > 0.6                                       # points above the plotted range
    if off.any():
        ax.annotate("validation error off scale:\n" + "\n".join(f"n = {n}: {v:.4g}" for n, v in zip(sizes[off], va[off])),
                    xy=(sizes[off][-1], 0.6), xytext=(40, 0.32), fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax.set_ylim(0, 0.6); ax.set_title(f"degree {d}"); ax.set_xlabel("training-set size n")
    ax.set_xticks([12, 20, 50, 100, 200, 400]); ax.set_xticklabels(["12", "20", "50", "100", "200", "400"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
axes[0].set_ylabel("mean squared error"); axes[0].legend(fontsize=8)
fig.suptitle("Learning curves: high bias (left) vs high variance (right)")
plt.tight_layout(); plt.show()
""")

nb.md(r"""
Degree 1: the two curves meet by $n \approx 100$ at a high plateau ($\approx 0.29$) — more data
cannot help a model that cannot represent the truth. Degree 9: a huge gap at small $n$ (below
$n = 30$ the validation error is off the scale, as the annotation lists) that closes slowly as
$n$ grows — the signature of variance, and the case where more data *does* help. Degree 3
converges quickly to the noise floor. When a model disappoints, this plot tells you whether to
collect data or to change the model.

**Try it yourself:** the CV curve above used a single random fold assignment. Re-run the
CV cell with `np.random.default_rng(1)` for the folds. How much does the chosen $\lambda$
move? That variability is why nested CV is needed before you *report* the score of the
winner.
""")

# ---------------------------------------------------------------- Section 10
nb.md(r"""
## 10. Diagnostics: residuals, leverage and multicollinearity

Three quick checks after any fit: residuals against fitted values (should be a structureless
band), leverage (points far out in feature space, $h_{ii} > 2p/n$), and variance inflation
factors $\operatorname{VIF}_j = 1/(1 - R_j^2)$ for correlated features.
""")

nb.code(r"""
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

# (a) heteroscedastic noise: the funnel
xa = rng.uniform(1, 10, 150)
ya = 2 + 0.5 * xa + 0.15 * xa * rng.normal(size=150)      # noise grows with x
Xa = np.column_stack([np.ones(150), xa]); ba = np.linalg.lstsq(Xa, ya, rcond=None)[0]
axes[0].scatter(Xa @ ba, ya - Xa @ ba, s=12); axes[0].axhline(0, color="k", lw=0.8)
axes[0].set_title("(a) funnel: variance grows with the fit"); axes[0].set_xlabel("fitted value"); axes[0].set_ylabel("residual")

# (b) a missing non-linearity: the curve
xb_ = rng.uniform(-2, 2, 150)
yb_ = 1 + xb_ + 0.8 * xb_ ** 2 + 0.4 * rng.normal(size=150)
Xb_ = np.column_stack([np.ones(150), xb_]); bb = np.linalg.lstsq(Xb_, yb_, rcond=None)[0]
axes[1].scatter(Xb_ @ bb, yb_ - Xb_ @ bb, s=12); axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_title("(b) curve: the model is missing x^2"); axes[1].set_xlabel("fitted value"); axes[1].set_ylabel("residual")

# (c) one high-leverage point steers the whole line
x_lev = np.r_[x5, 10.0]; y_lev = np.r_[y5, 4.0]
X_lev = np.column_stack([np.ones(6), x_lev])
H_lev = X_lev @ np.linalg.solve(X_lev.T @ X_lev, X_lev.T)
b_with = np.linalg.lstsq(X_lev, y_lev, rcond=None)[0]
b_without = np.linalg.lstsq(X5, y5, rcond=None)[0]
xx = np.linspace(0, 11, 50)
axes[2].scatter(x5, y5, color="k", zorder=3); axes[2].scatter([10], [4], color="tab:red", zorder=3, label=f"new point, leverage {H_lev[-1, -1]:.2f}")
axes[2].plot(xx, b_without[0] + b_without[1] * xx, "k--", label="fit without it")
axes[2].plot(xx, b_with[0] + b_with[1] * xx, "tab:red", label="fit with it")
axes[2].set_title("(c) leverage: 2p/n = %.2f" % (2 * 2 / 6)); axes[2].set_xlabel("x"); axes[2].set_ylabel("y"); axes[2].legend(fontsize=8)
plt.tight_layout(); plt.show()
print("leverages with the extra point:", np.diag(H_lev))

# variance inflation factors on the diabetes features
def vif(X):
    out = []
    for j in range(X.shape[1]):
        others = np.column_stack([np.ones(len(X)), np.delete(X, j, axis=1)])
        bj = np.linalg.lstsq(others, X[:, j], rcond=None)[0]
        r2 = 1 - ((X[:, j] - others @ bj) ** 2).sum() / ((X[:, j] - X[:, j].mean()) ** 2).sum()
        out.append(1 / (1 - r2))
    return np.array(out)
v = vif(Xd_s)
b_ols_d = np.linalg.lstsq(np.column_stack([np.ones(n_d), Xd_s]), yd, rcond=None)[0][1:]
print("\nfeature   VIF     OLS coefficient (standardised)")
for name, vj, bj in zip(names, v, b_ols_d):
    print(f"{name:7s} {vj:7.2f}   {bj:8.2f}" + ("   <- strongly collinear" if vj > 10 else ""))
r_12 = np.corrcoef(Xd_s[:, 4], Xd_s[:, 5])[0, 1]
print("correlation(s1, s2) = %.3f: on its own that gives VIF 1 / (1 - r^2) = %.1f" % (r_12, 1 / (1 - r_12 ** 2)))
print("R^2 of s1 regressed on the other nine features = 1 - 1/VIF = %.3f" % (1 - 1 / v[4]))
""")

nb.md(r"""
Panel (a) is heteroscedasticity: the OLS coefficients are still unbiased but the standard
errors and prediction intervals are wrong (too narrow where the noise is large). Panel (b)
says the model is missing a term — a quadratic fixes it. Panel (c) shows a single point with
leverage $0.84$ (the threshold $2p/n$ is $0.67$) rotating the fitted line; a point like this
deserves a check of the data before it is allowed to vote. The VIF table explains the diabetes
coefficients. `s1` and `s2` are correlated at $0.90$, which by itself would give a VIF of only
about 5; but `s1` is almost a linear combination of `s2`–`s5` ($R^2 = 0.98$ when regressed on
the other nine features), so their VIFs are 59 and 39 and they receive large OLS coefficients
of opposite sign — the same symptom as $x_0, x_1$ in Section 4, and the reason the lasso path
in Section 5 kept at most one of them over most of its length. The table flags `s3` and `s5`
as well: the serum block as a whole is nearly collinear.
""")

# ---------------------------------------------------------------- Summary
nb.md(r"""
## Summary

- Training error estimates the empirical risk and flatters flexible models; only fresh data
  (or cross-validation) estimates the true risk.
- OLS is one answer with three derivations — projection, zero gradient, Gaussian maximum
  likelihood; the hat matrix $H$ gives fitted values, leverages and the LOO shortcut.
- Basis expansion keeps the model linear in its coefficients while bending in $x$; standardise
  before adding powers or penalties.
- Ridge multiplies each singular-direction component by $d_j^2/(d_j^2 + \lambda)$: the directions
  the data barely constrain are shrunk first; $\operatorname{df}(\lambda)$ measures what is left.
- Lasso is soft-thresholding; coordinate descent solves it in a few lines and produces exact
  zeros; among correlated features the choice is arbitrary but the selection is not.
- Logistic and Poisson regression are GLMs: score $X^\top(y - \mu)$, Newton = IRLS; on
  separable data the unpenalised MLE does not exist.
- Expected squared error = noise + bias² + variance, measurable by simulation; complexity and
  regularisation move along the same trade-off.
- $k$-fold CV with error bars, the one-standard-error rule and learning curves tell you how
  much to regularise and whether more data would help; nested CV keeps the reported score honest.
- Residual plots, leverage and VIF catch heteroscedasticity, influential points and
  collinearity before they reach production.

## Next: open `exercises.ipynb`

Twelve exercises with instant self-checks, from the normal equations to an end-to-end
regularised regression with nested cross-validation and a bootstrap confidence interval.
""")

nb.save(MOD / "lesson.ipynb")
print("lesson cells:", len(nb.cells))

# =============================================================================
# EXERCISES — solution code is executed here to compute the hidden answers
# =============================================================================
SETUP = r"""
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge, Lasso, PoissonRegressor
from sklearn.preprocessing import PolynomialFeatures
rng = np.random.default_rng(0)
plt.rcParams["figure.figsize"] = (7, 4)
np.set_printoptions(precision=4, suppress=True)
warnings.filterwarnings("ignore")

def make_design(n=60, seed=0):
    # six standardised features; x1 is a noisy copy of x0, x3 overlaps x2; centred target
    g = np.random.default_rng(seed)
    Z = g.normal(size=(n, 6))
    Z[:, 1] = Z[:, 0] + 0.2 * g.normal(size=n)
    Z[:, 3] = 0.6 * Z[:, 2] + 0.8 * g.normal(size=n)
    X = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    beta_true = np.array([2., 0., -1.5, 0.8, 0., 0.])
    y = X @ beta_true + 1.5 * g.normal(size=n)
    return X, y - y.mean(), beta_true

def make_poly_diabetes():
    # all 65 degree-2 features of the diabetes data, standardised; centred target
    X, y = load_diabetes(return_X_y=True)
    P = PolynomialFeatures(degree=2, include_bias=False).fit_transform(X)
    P = (P - P.mean(axis=0)) / P.std(axis=0)
    return P, y - y.mean()
"""

ex = ExerciseSet(
    "Module 13 — Exercises",
    intro_md=r"""
Exercises for **Module 13 — Linear models and regularisation**. They follow the order of the
[concept guide](README.md): the normal equations and $R^2$, polynomial features and
standardisation, soft-thresholding, ridge in closed form, the lasso by coordinate descent,
the logistic-regression gradient and Newton step, the bias–variance decomposition by
simulation, $k$-fold cross-validation, a conceptual question on standardisation, Poisson
regression with an offset, the leave-one-out shortcut, and a mini-project on the diabetes
data. Use only NumPy (plus the scikit-learn objects named in a prompt) and keep everything
seeded.
""",
    setup_code=SETUP,
)

ns: dict = {}
exec(SETUP, ns)  # gives the builder the same np/rng/helper names as the notebook


def run_solution(src: str) -> None:
    """Execute solution code inside the shared namespace (hashes come from *running* it)."""
    exec(src, ns)


# ---------------------------------------------------------------- Ex 1
SOL1 = r"""
def ols_fit(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)

def r_squared(y, y_hat):
    rss = np.sum((y - y_hat) ** 2)
    tss = np.sum((y - np.mean(y)) ** 2)
    return float(1.0 - rss / tss)
"""
run_solution(SOL1)
_g = np.random.default_rng(3)
_X1 = np.column_stack([np.ones(50), _g.normal(size=(50, 3))])
_y1 = _X1 @ np.array([1.0, 2.0, -1.0, 0.5]) + _g.normal(size=50)
_r2_hidden = ns["r_squared"](_y1, _X1 @ ns["ols_fit"](_X1, _y1))
safe_to_hash(_r2_hidden)
h1 = sha_of(_r2_hidden)

ex.add(
    title="OLS via the normal equations and R^2",
    difficulty=1,
    prompt_md=r"""
Implement

* `ols_fit(X, y)` — the least-squares coefficients $\hat\beta = (X^\top X)^{-1}X^\top y$ for a
  design matrix `X` (which already contains the intercept column if one is wanted). Use
  `np.linalg.solve` on the normal equations; do **not** call `lstsq`, `pinv` or `inv`.
* `r_squared(y, y_hat)` — the coefficient of determination $R^2 = 1 - \operatorname{RSS}/\operatorname{TSS}$
  as a Python `float`, with $\operatorname{TSS} = \sum_i (y_i - \bar y)^2$.

The first checks use the five-point example of the concept guide, $x = (1,2,3,4,5)$,
$y = (2,3,5,4,6)$, whose answer you can verify by hand.
""",
    starter=r"""
def ols_fit(X, y):
    # YOUR CODE HERE  (normal equations with np.linalg.solve)
    return None

def r_squared(y, y_hat):
    # YOUR CODE HERE
    return None
""",
    solution=SOL1,
    check=r"""
_x5 = np.array([1., 2., 3., 4., 5.]); _y5 = np.array([2., 3., 5., 4., 6.])
_X5 = np.column_stack([np.ones(5), _x5])
try:
    b5 = ols_fit(_X5, _y5)
except Exception:
    b5 = None
check_close('five-point example: beta = (1.3, 0.9)', b5, np.array([1.3, 0.9]), tol=1e-9)
try:
    r2_5 = r_squared(_y5, _X5 @ b5)
except Exception:
    r2_5 = None
check_close('five-point example: R^2 = 0.81', r2_5, 0.81, tol=1e-9)
_g = np.random.default_rng(3)
_X = np.column_stack([np.ones(50), _g.normal(size=(50, 3))])
_y = _X @ np.array([1.0, 2.0, -1.0, 0.5]) + _g.normal(size=50)
try:
    b = ols_fit(_X, _y)
except Exception:
    b = None
check_close('matches np.linalg.lstsq on a 50 x 4 design', b, np.linalg.lstsq(_X, _y, rcond=None)[0], tol=1e-8)
try:
    _orth = b is not None and bool(np.allclose(_X.T @ (_y - _X @ b), 0, atol=1e-8))
except Exception:
    _orth = False
check('residual is orthogonal to the columns (X^T e = 0)', _orth)
try:
    r2 = r_squared(_y, _X @ b)
except Exception:
    r2 = None
check('R^2 is a Python float between 0 and 1', isinstance(r2, float) and 0 < r2 < 1)
check_hash('hidden: R^2 of the 50-point fit (3 decimals)', r2, 'HASH1')
""".replace("HASH1", h1),
    explanation_md=r"""
The normal equations $X^\top X\hat\beta = X^\top y$ say the residual is orthogonal to every
column of $X$; `np.linalg.solve` solves them without forming an explicit inverse, which is
both faster and more accurate. $R^2$ compares the residual sum of squares with the spread of
$y$ around its mean, so it is the fraction of variance the model explains; with an intercept
in the model it lies in $[0, 1]$. For the five-point data the hand calculation gives
$\hat\beta = (1.3, 0.9)$, $\operatorname{RSS} = 1.9$, $\operatorname{TSS} = 10$. A common
wrong turn is to compute TSS around zero instead of around $\bar y$, which inflates $R^2$.
""",
)

# ---------------------------------------------------------------- Ex 2
SOL2 = r"""
def poly_features(x, degree):
    x = np.asarray(x, dtype=float)
    return np.column_stack([x ** k for k in range(degree + 1)])

def standardize(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    return (X - mean) / std, mean, std
"""
run_solution(SOL2)

ex.add(
    title="Polynomial features and standardisation",
    difficulty=1,
    prompt_md=r"""
Implement

* `poly_features(x, degree)` — for a 1-D array `x` of length $n$, the $n\times(\text{degree}+1)$
  design matrix with columns $x^0, x^1, \dots, x^{\text{degree}}$ (in that order). Do not use
  `np.vander` or `PolynomialFeatures`.
* `standardize(X)` — return `(Z, mean, std)` where `Z` has each column of `X` centred and
  divided by its (population, `ddof=0`) standard deviation; `mean` and `std` are 1-D arrays
  with one entry per column.

The checks confirm that a degree-9 polynomial interpolates 10 points exactly and that
standardising shrinks the condition number of a polynomial design matrix.
""",
    starter=r"""
def poly_features(x, degree):
    # YOUR CODE HERE
    return None

def standardize(X):
    # YOUR CODE HERE  (return Z, mean, std)
    return None
""",
    solution=SOL2,
    check=r"""
_x = np.array([0.5, 1.0, 2.0])
try:
    Phi = poly_features(_x, 3)
except Exception:
    Phi = None
check('poly_features(x, 3) has shape (3, 4)', Phi is not None and np.shape(Phi) == (3, 4))
check_close('columns are 1, x, x^2, x^3', Phi, np.vander(_x, 4, increasing=True), tol=1e-12)
_x10 = np.linspace(0, 1, 10); _y10 = np.sin(2 * np.pi * _x10)
try:
    _V = poly_features(_x10, 9)
    _c = np.linalg.solve(_V, _y10)
    _interp_err = float(np.abs(_V @ _c - _y10).max())
except Exception:
    _interp_err = None
check('degree 9 interpolates 10 points exactly', _interp_err is not None and _interp_err < 1e-6)
_g = np.random.default_rng(5)
_X = _g.normal(size=(40, 3)) * np.array([1.0, 100.0, 0.01]) + np.array([5.0, -3.0, 0.2])
try:
    Z, mu, sd = standardize(_X)
except Exception:
    Z, mu, sd = None, None, None
try:
    _Z = np.asarray(Z, dtype=float)
    _mean0 = Z is not None and _Z.shape == _X.shape and bool(np.allclose(_Z.mean(axis=0), 0, atol=1e-10))
    _std1 = Z is not None and _Z.shape == _X.shape and bool(np.allclose(_Z.std(axis=0), 1, atol=1e-10))
except Exception:
    _mean0 = _std1 = False
check('standardised columns have mean 0', _mean0)
check('standardised columns have standard deviation 1 (ddof=0)', _std1)
check_close('mean returned correctly (one per column)', mu, _X.mean(axis=0), tol=1e-10,
            hint='a 1-D array of shape (p,), such as X.mean(axis=0) without keepdims=True')
check_close('std returned correctly (one per column, ddof=0)', sd, _X.std(axis=0), tol=1e-10,
            hint='a 1-D array of shape (p,), such as X.std(axis=0) without keepdims=True')
try:
    _xr = np.linspace(0, 10, 11)
    _cond_raw = np.linalg.cond(poly_features(_xr, 5))
    _cond_std = np.linalg.cond(poly_features(standardize(_xr[:, None])[0].ravel(), 5))
except Exception:
    _cond_raw = _cond_std = None
check('standardising x shrinks the condition number of the degree-5 design by > 100x',
      _cond_raw is not None and _cond_std is not None and _cond_raw > 100 * _cond_std)
""",
    explanation_md=r"""
A list comprehension over the powers, stacked as columns, is all that `poly_features` needs;
the column of ones is $x^0$ and plays the role of the intercept. Because $n$ distinct points
give an invertible $n\times n$ Vandermonde matrix, a degree-$(n-1)$ polynomial fits them
exactly — zero training error, and (Section 3) useless predictions between the points. The
standardisation uses the population standard deviation (`ddof=0`), the convention of
`StandardScaler`; whichever you choose, the same `mean` and `std` must be applied to new data,
which is why the function returns them. The condition-number check shows the numerical reason
to standardise: on $x \in [0, 10]$ the powers $1$ to $x^5$ span five orders of magnitude,
and neighbouring powers such as $x^4$ and $x^5$ rise almost in step.
""",
)

# ---------------------------------------------------------------- Ex 3
SOL3 = r"""
def soft_threshold(z, lam):
    z = np.asarray(z, dtype=float)
    return np.sign(z) * np.maximum(np.abs(z) - lam, 0.0)
"""
run_solution(SOL3)
_g = np.random.default_rng(8)
_z3 = _g.normal(size=25)
_n_nonzero3 = int((ns["soft_threshold"](_z3, 0.8) != 0).sum())
h3 = sha_of(_n_nonzero3)

ex.add(
    title="The soft-thresholding operator",
    difficulty=1,
    prompt_md=r"""
Implement the soft-thresholding operator, vectorised over a NumPy array `z`:

$$S_\lambda(z) = \operatorname{sign}(z)\,\max(|z| - \lambda,\ 0).$$

`soft_threshold(z, lam)` must work for arrays and for Python scalars, and must return exactly
`0.0` (not a tiny number) wherever $|z| \le \lambda$. This is the lasso solution for an
orthonormal design and the building block of coordinate descent in Exercise 5.
""",
    starter=r"""
def soft_threshold(z, lam):
    # YOUR CODE HERE
    return None
""",
    solution=SOL3,
    check=r"""
try:
    got = soft_threshold(np.array([3.0, -0.5, 1.2]), 1.0)
except Exception:
    got = None
check_close('S_1(3, -0.5, 1.2) = (2, 0, 0.2)', got, np.array([2.0, 0.0, 0.2]), tol=1e-12)
try:
    got0 = soft_threshold(np.array([3.0, -0.5, 1.2]), 0.0)
except Exception:
    got0 = None
check_close('lambda = 0 is the identity', got0, np.array([3.0, -0.5, 1.2]), tol=1e-12)
try:
    gs = soft_threshold(-2.5, 1.0)
except Exception:
    gs = None
check_close('works on a scalar: S_1(-2.5) = -1.5', gs, -1.5, tol=1e-12)
try:
    gz = soft_threshold(np.array([0.3, -0.7]), 0.7)
except Exception:
    gz = None
check('exactly zero inside the threshold', gz is not None and np.all(gz == 0.0))
_g = np.random.default_rng(8)
_z = _g.normal(size=25)
try:
    _k = int((soft_threshold(_z, 0.8) != 0).sum())
except Exception:
    _k = None
check_hash('hidden: number of survivors of S_0.8 on 25 N(0,1) draws', _k, 'HASH3')
""".replace("HASH3", h3),
    explanation_md=r"""
`np.maximum(np.abs(z) - lam, 0.0)` clips at zero and `np.sign(z)` restores the sign, so values
inside $[-\lambda, \lambda]$ map to exactly $0.0$ and everything else moves towards zero by
exactly $\lambda$. Compare ridge in the same orthonormal setting, $z/(1+\lambda)$, which
scales every coefficient and never produces an exact zero. Writing the operator with
`np.where(z > lam, z - lam, np.where(z < -lam, z + lam, 0.0))` is equivalent; the common slip
is `np.sign(z) * (np.abs(z) - lam)` without the clip, which pushes small coefficients *past*
zero to the wrong sign.
""",
)

# ---------------------------------------------------------------- Ex 4
SOL4 = r"""
def ridge_fit(X, y, lam):
    p = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(p), X.T @ y)

def ridge_df(X, lam):
    d = np.linalg.svd(X, compute_uv=False)
    return float(np.sum(d ** 2 / (d ** 2 + lam)))
"""
run_solution(SOL4)
_X4, _y4, _ = ns["make_design"]()
_df4 = ns["ridge_df"](_X4, 20.0)
safe_to_hash(_df4)
h4 = sha_of(_df4)

ex.add(
    title="Ridge regression in closed form and its degrees of freedom",
    difficulty=2,
    prompt_md=r"""
With `X` standardised and `y` centred (so no intercept is needed), implement

* `ridge_fit(X, y, lam)` — the ridge coefficients $(X^\top X + \lambda I)^{-1}X^\top y$ via
  `np.linalg.solve`;
* `ridge_df(X, lam)` — the effective degrees of freedom
  $\operatorname{df}(\lambda) = \sum_j d_j^2/(d_j^2 + \lambda)$ from the singular values of `X`
  (`np.linalg.svd(X, compute_uv=False)`), as a Python `float`.

The checks use `make_design()` from the setup cell (six correlated standardised features,
60 rows) and compare with `sklearn.linear_model.Ridge(alpha=lam, fit_intercept=False)` and
with the trace of the ridge hat matrix $X(X^\top X + \lambda I)^{-1}X^\top$.
""",
    starter=r"""
def ridge_fit(X, y, lam):
    # YOUR CODE HERE
    return None

def ridge_df(X, lam):
    # YOUR CODE HERE  (singular values -> sum of d^2 / (d^2 + lam))
    return None
""",
    solution=SOL4,
    check=r"""
_X, _y, _bt = make_design()
try:
    b1 = ridge_fit(_X, _y, 1.0); b10 = ridge_fit(_X, _y, 10.0); b0 = ridge_fit(_X, _y, 0.0)
except Exception:
    b1 = b10 = b0 = None
check_close('lambda = 1 matches sklearn Ridge(alpha=1, fit_intercept=False)', b1, Ridge(alpha=1.0, fit_intercept=False).fit(_X, _y).coef_, tol=1e-8)
check_close('lambda = 10 matches sklearn', b10, Ridge(alpha=10.0, fit_intercept=False).fit(_X, _y).coef_, tol=1e-8)
check_close('lambda = 0 recovers OLS', b0, np.linalg.lstsq(_X, _y, rcond=None)[0], tol=1e-8)
try:
    _shrinks = b0 is not None and bool(np.linalg.norm(b10) < np.linalg.norm(b1) < np.linalg.norm(b0))
except Exception:
    _shrinks = False
check('coefficient norm shrinks as lambda grows', _shrinks)
try:
    df0 = ridge_df(_X, 0.0); df10 = ridge_df(_X, 10.0); df20 = ridge_df(_X, 20.0)
except Exception:
    df0 = df10 = df20 = None
check_close('df(0) = p = 6', df0, 6.0, tol=1e-9)
_H10 = _X @ np.linalg.solve(_X.T @ _X + 10.0 * np.eye(6), _X.T)
check_close('df(10) equals the trace of the ridge hat matrix', df10, np.trace(_H10), tol=1e-8)
check_hash('hidden: df(20) on make_design() (3 decimals)', df20 if isinstance(df20, float) else None, 'HASH4')
""".replace("HASH4", h4),
    explanation_md=r"""
Adding $\lambda I$ to $X^\top X$ raises every eigenvalue by $\lambda$, so the system is always
solvable — even for $p > n$ — and the solution is shorter than OLS. The SVD makes the effect
visible: $X^\top X + \lambda I = V(D^2 + \lambda I)V^\top$, so the fitted values are
$\hat y = \sum_j \frac{d_j^2}{d_j^2+\lambda}\langle u_j, y\rangle u_j$ and the trace of the hat
matrix is the sum of the filter factors. With $\lambda = 10$ on this design the direction with
$d_6^2 \approx 0.88$ keeps 8 % of its weight while the other five keep 69–93 %, and the
effective degrees of freedom drop from 6 to about 4.3. The common error is to regularise the
intercept, which is why the data here are centred.
""",
)

# ---------------------------------------------------------------- Ex 5
SOL5 = r"""
def lasso_cd(X, y, lam, n_iter=500):
    n, p = X.shape
    beta = np.zeros(p)
    r = y.copy()
    col_sq = (X ** 2).sum(axis=0)
    for _ in range(n_iter):
        for j in range(p):
            r += X[:, j] * beta[j]
            beta[j] = soft_threshold(X[:, j] @ r, lam) / col_sq[j]
            r -= X[:, j] * beta[j]
    return beta
"""
run_solution(SOL5)
_b5 = ns["lasso_cd"](_X4, _y4, 20.0)
_k5 = int((np.abs(_b5) > 1e-10).sum())
_lasso_sk5 = ns["Lasso"](alpha=20.0 / len(_y4), fit_intercept=False, tol=1e-12, max_iter=200_000).fit(_X4, _y4).coef_
assert np.abs(_b5 - _lasso_sk5).max() < 1e-6, "coordinate descent disagrees with sklearn"
assert np.min(np.abs(_b5[np.abs(_b5) > 1e-10])) > 1e-2, "a lasso coefficient is dangerously close to zero"
h5 = sha_of(_k5)

ex.add(
    title="Lasso by coordinate descent",
    difficulty=2,
    prompt_md=r"""
Implement `lasso_cd(X, y, lam, n_iter=500)` that minimises
$\tfrac12\|y - X\beta\|^2 + \lambda\|\beta\|_1$ by cyclic coordinate descent, starting from
$\beta = 0$: for each coordinate $j$ in turn, form the partial residual
$r^{(j)} = y - \sum_{k\ne j}x_k\beta_k$ and set

$$\beta_j \leftarrow \frac{S_\lambda\big(x_j^\top r^{(j)}\big)}{\|x_j\|^2}$$

using your `soft_threshold` from Exercise 3. Keep a running residual rather than recomputing
$X\beta$ from scratch each time. Return the coefficient vector (no intercept; `X` is
standardised and `y` centred).

Convention reminder: scikit-learn's `Lasso(alpha)` minimises $\frac{1}{2n}\|y - X\beta\|^2 +
\alpha\|\beta\|_1$, so your `lam` corresponds to `alpha = lam / n`.
""",
    starter=r"""
def lasso_cd(X, y, lam, n_iter=500):
    n, p = X.shape
    beta = np.zeros(p)
    # YOUR CODE HERE
    return None
""",
    solution=SOL5,
    check=r"""
_X, _y, _bt = make_design()
_n = len(_y)
# orthonormal design: the answer must be the soft-thresholded OLS coefficients
_Q, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(30, 4)))
_yq = _Q @ np.array([2.0, -0.5, 1.0, 0.1]) + 0.05 * np.random.default_rng(3).normal(size=30)
_ols_q = _Q.T @ _yq
try:
    bq = lasso_cd(_Q, _yq, 0.4)
except Exception:
    bq = None
check_close('orthonormal design: lasso = soft-threshold of OLS', bq, np.sign(_ols_q) * np.maximum(np.abs(_ols_q) - 0.4, 0), tol=1e-8)
try:
    b5 = lasso_cd(_X, _y, 5.0); b20 = lasso_cd(_X, _y, 20.0); b_big = lasso_cd(_X, _y, 1e4)
except Exception:
    b5 = b20 = b_big = None
check_close('lambda = 5 matches sklearn Lasso(alpha=5/n)', b5, Lasso(alpha=5.0 / _n, fit_intercept=False, tol=1e-12, max_iter=200_000).fit(_X, _y).coef_, tol=1e-5)
check_close('lambda = 20 matches sklearn Lasso(alpha=20/n)', b20, Lasso(alpha=20.0 / _n, fit_intercept=False, tol=1e-12, max_iter=200_000).fit(_X, _y).coef_, tol=1e-5)
check('a huge lambda zeroes every coefficient', b_big is not None and np.all(b_big == 0.0))
check('lambda = 20 produces exact zeros (sparsity)', b20 is not None and np.any(b20 == 0.0))
try:
    k20 = int((np.abs(np.asarray(b20, dtype=float)) > 1e-10).sum()) if b20 is not None else None
except Exception:
    k20 = None
check_hash('hidden: number of non-zero coefficients at lambda = 20', k20, 'HASH5')
""".replace("HASH5", h5),
    explanation_md=r"""
Each coordinate update solves the one-dimensional lasso problem exactly: with the other
coefficients fixed, the objective in $\beta_j$ is $\frac12\|r^{(j)} - x_j\beta_j\|^2 +
\lambda|\beta_j|$, whose minimiser is the soft-thresholded least-squares coefficient
$x_j^\top r^{(j)}/\|x_j\|^2$ with threshold $\lambda/\|x_j\|^2$ — equivalently
$S_\lambda(x_j^\top r^{(j)})/\|x_j\|^2$. The objective never increases, and because the
non-smooth part is a sum over coordinates the cycle converges to the global minimum. Keeping a
running residual makes each sweep $O(np)$; recomputing $X\beta$ inside the loop makes it
$O(np^2)$. The exact zeros are not rounding: the operator returns $0.0$ whenever the partial
correlation is below $\lambda$, which is also the KKT condition $|x_j^\top r| \le \lambda$ for
an inactive coefficient.
""",
)

# ---------------------------------------------------------------- Ex 6
SOL6 = r"""
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def logistic_nll(beta, X, y):
    z = X @ beta
    return float(np.sum(np.logaddexp(0.0, z) - y * z))

def logistic_grad(beta, X, y):
    return X.T @ (sigmoid(X @ beta) - y)

def logistic_hessian(beta, X, y):
    p = sigmoid(X @ beta)
    return X.T @ ((p * (1 - p))[:, None] * X)

def newton_step(beta, X, y):
    return beta - np.linalg.solve(logistic_hessian(beta, X, y), logistic_grad(beta, X, y))
"""
run_solution(SOL6)
_x6 = np.array([-2., -1., 0., 1., 2.]); _y6 = np.array([0., 1., 0., 1., 1.])
_X6 = np.column_stack([np.ones(5), _x6])
_b6 = np.zeros(2)
for _ in range(25):
    _b6 = ns["newton_step"](_b6, _X6, _y6)
_boundary6 = float(-_b6[0] / _b6[1])
_nll6 = ns["logistic_nll"](_b6, _X6, _y6)
safe_to_hash(_boundary6); safe_to_hash(_nll6)
h6a = sha_of(_boundary6)
h6b = sha_of(_nll6)

ex.add(
    title="Logistic regression: gradient, Hessian and a Newton step",
    difficulty=2,
    prompt_md=r"""
For the negative log-likelihood of logistic regression,
$\ell(\beta) = \sum_i\big[\log(1 + e^{\beta^\top x_i}) - y_i\,\beta^\top x_i\big]$, implement

* `sigmoid(z)`;
* `logistic_nll(beta, X, y)` — $\ell(\beta)$ as a `float` (use `np.logaddexp(0, z)` for
  $\log(1 + e^z)$ so that large $|z|$ does not overflow);
* `logistic_grad(beta, X, y)` — $\nabla\ell = X^\top(p - y)$ with $p = \sigma(X\beta)$;
* `logistic_hessian(beta, X, y)` — $\nabla^2\ell = X^\top W X$, $W = \operatorname{diag}(p_i(1-p_i))$;
* `newton_step(beta, X, y)` — one Newton update $\beta - (\nabla^2\ell)^{-1}\nabla\ell$.

The checks use the five-point example of the concept guide, $x = (-2,-1,0,1,2)$,
$y = (0,1,0,1,1)$ with an intercept: from $\beta = 0$ the gradient is $(-0.5, -2)$, the Hessian
is $\operatorname{diag}(1.25, 2.5)$ and the first Newton step lands on $(0.4, 0.8)$. Iterating
to convergence gives the MLE $\hat\beta \approx (0.623, 1.090)$.
""",
    starter=r"""
def sigmoid(z):
    # YOUR CODE HERE
    return None

def logistic_nll(beta, X, y):
    # YOUR CODE HERE
    return None

def logistic_grad(beta, X, y):
    # YOUR CODE HERE
    return None

def logistic_hessian(beta, X, y):
    # YOUR CODE HERE
    return None

def newton_step(beta, X, y):
    # YOUR CODE HERE
    return None
""",
    solution=SOL6,
    check=r"""
_x = np.array([-2., -1., 0., 1., 2.]); _y = np.array([0., 1., 0., 1., 1.])
_X = np.column_stack([np.ones(5), _x])
_b0 = np.zeros(2)
try:
    g0 = logistic_grad(_b0, _X, _y); H0 = logistic_hessian(_b0, _X, _y); s1 = newton_step(_b0, _X, _y)
except Exception:
    g0 = H0 = s1 = None
check_close('gradient at beta = 0 is (-0.5, -2.0)', g0, np.array([-0.5, -2.0]), tol=1e-10)
check_close('Hessian at beta = 0 is diag(1.25, 2.5)', H0, np.diag([1.25, 2.5]), tol=1e-10)
check_close('first Newton step gives (0.4, 0.8)', s1, np.array([0.4, 0.8]), tol=1e-10)
# gradient versus finite differences at a random point
_bt = np.array([0.3, -0.7])
try:
    _fd = np.array([(logistic_nll(_bt + 1e-6 * np.eye(2)[k], _X, _y) - logistic_nll(_bt - 1e-6 * np.eye(2)[k], _X, _y)) / 2e-6 for k in range(2)])
    _ga = logistic_grad(_bt, _X, _y)
except Exception:
    _fd, _ga = None, None
check_close('gradient matches finite differences of the NLL', _ga, _fd, tol=1e-5)
try:
    b = np.zeros(2)
    for _ in range(25):
        b = newton_step(b, _X, _y)
    nll_hat = logistic_nll(b, _X, _y)
except Exception:
    b, nll_hat = None, None
check_close('Newton converges to the MLE (0.623, 1.090)', b, np.array([0.6227, 1.0904]), tol=2e-3)
try:
    _below = nll_hat is not None and bool(nll_hat < 5 * np.log(2))
except Exception:
    _below = False
try:
    boundary = float(-b[0] / b[1])
except Exception:
    boundary = None
check('the NLL at the MLE is below the NLL at beta = 0 (5 ln 2 = 3.466)', _below)
check_hash('hidden: decision boundary -beta0/beta1 (3 decimals)', boundary, 'HASH6A')
check_hash('hidden: minimised negative log-likelihood (3 decimals)', nll_hat, 'HASH6B')
""".replace("HASH6A", h6a).replace("HASH6B", h6b),
    explanation_md=r"""
Differentiating $\log(1 + e^{z}) - yz$ with respect to $z$ gives $\sigma(z) - y$, and the chain
rule through $z = X\beta$ supplies the $X^\top$: the gradient is $X^\top(p - y)$, the same
"prediction minus target" form as for least squares. Differentiating once more,
$\sigma'(z) = \sigma(z)(1 - \sigma(z))$, gives the weights $W$. At $\beta = 0$ every
$p_i = \tfrac12$, so $W = \tfrac14 I$ and the Hessian is $\tfrac14 X^\top X$ — which is why the
first Newton step is so easy by hand. Newton converges in about six steps here; the
hidden answers are the decision boundary $x = -\hat\beta_0/\hat\beta_1 \approx -0.57$ (where
$p = \tfrac12$) and the minimised NLL. The classic sign error is to return $X^\top(y - p)$,
the gradient of the *log*-likelihood, and then step in the wrong direction.
""",
)

# ---------------------------------------------------------------- Ex 7
SOL7 = r"""
def bias_variance(degree, n_train=30, n_rep=200, sigma=0.3, seed=0):
    g = np.random.default_rng(seed)
    x_grid = np.linspace(0, 1, 101)
    f_grid = np.sin(2 * np.pi * x_grid)
    preds = np.empty((n_rep, len(x_grid)))
    for r in range(n_rep):
        x = g.uniform(0, 1, n_train)
        y = np.sin(2 * np.pi * x) + sigma * g.normal(size=n_train)
        coef = np.polyfit(x, y, degree)
        preds[r] = np.polyval(coef, x_grid)
    bias2 = float(np.mean((preds.mean(axis=0) - f_grid) ** 2))
    variance = float(np.mean(preds.var(axis=0)))
    return bias2, variance
"""
run_solution(SOL7)
_bv = {d: ns["bias_variance"](d) for d in (1, 3, 9)}
assert 0.15 < _bv[1][0] < 0.26 and _bv[1][1] < 0.06
assert _bv[3][0] < 0.03 and 0.005 < _bv[3][1] < 0.05
assert _bv[9][1] > 1.0

ex.add(
    title="Bias^2 and variance by simulation",
    difficulty=2,
    prompt_md=r"""
Measure the bias–variance decomposition for polynomial regression on
$f(x) = \sin(2\pi x)$, $x \sim \mathcal{U}(0,1)$, $y = f(x) + \varepsilon$,
$\varepsilon \sim \mathcal{N}(0, \sigma^2)$.

Implement `bias_variance(degree, n_train=30, n_rep=200, sigma=0.3, seed=0)` that

1. creates `g = np.random.default_rng(seed)`;
2. repeats `n_rep` times: draw a training set of `n_train` points, fit a polynomial of the given
   degree with `np.polyfit`, and store its predictions on the test grid
   `x_grid = np.linspace(0, 1, 101)`;
3. returns `(bias2, variance)` as Python floats, where `bias2` is the mean over the grid of
   $(\bar{\hat f}(x) - f(x))^2$ ($\bar{\hat f}$ = average prediction over the repetitions) and
   `variance` is the mean over the grid of the variance of the predictions across repetitions.

The checks are range checks (the exact values depend on how you draw the random numbers):
degree 1 should be bias-dominated, degree 9 variance-dominated, with the noise
$\sigma^2 = 0.09$ as the third term.
""",
    starter=r"""
def bias_variance(degree, n_train=30, n_rep=200, sigma=0.3, seed=0):
    g = np.random.default_rng(seed)
    x_grid = np.linspace(0, 1, 101)
    f_grid = np.sin(2 * np.pi * x_grid)
    # YOUR CODE HERE  (loop over n_rep training sets, collect predictions on x_grid)
    return None
""",
    solution=SOL7 + r"""

for d in (1, 3, 9):
    b2, v = bias_variance(d)
    print(f"degree {d}: bias^2 = {b2:.4f}, variance = {v:.4f}, noise = 0.09, total = {b2 + v + 0.09:.4f}")
""",
    check=r"""
try:
    b1, v1 = bias_variance(1); b3, v3 = bias_variance(3); b9, v9 = bias_variance(9)
except Exception:
    b1 = v1 = b3 = v3 = b9 = v9 = None
_floats = all(isinstance(t, float) for t in (b1, v1, b3, v3, b9, v9))   # guards the comparisons below
check('returns two Python floats', isinstance(b1, float) and isinstance(v1, float))
check('degree 1: bias^2 is about 0.2 (a line cannot follow a sine)', _floats and 0.15 < b1 < 0.26)
check('degree 1: variance is small (< 0.06)', _floats and v1 < 0.06)
check('degree 3: bias^2 is small (< 0.03)', _floats and b3 < 0.03)
check('degree 3: variance between 0.005 and 0.05', _floats and 0.005 < v3 < 0.05)
check('degree 9: variance explodes (> 1)', _floats and v9 > 1.0)
check('bias^2 decreases with degree, variance increases', _floats and b1 > b3 and v9 > v3)
""",
    explanation_md=r"""
The decomposition is a statement about the distribution of $\hat f(x)$ over training sets,
so the simulation must hold the test point fixed and vary the training set — which is exactly
what the loop does, with `preds[r]` holding one fitted curve per training set. The column
mean of `preds` estimates $\bar f(x)$, its squared distance to the truth is the bias², and the
column variance is the variance term; adding $\sigma^2 = 0.09$ reproduces the test error. The
straight line has bias² near $0.20$ (the best line through one full period of a sine falls
from about $0.95$ to $-0.95$ and misses both humps). The cubic reduces the bias² to about
$0.005$, and its variance is even slightly smaller than the line's (about $0.017$ against
$0.023$): a straight line forced through a sine depends strongly on which $x$-values happen to
be sampled (concept guide, Section 8). Degree 9 has variance in the units — the fitted curves
swing wildly near the edges of $[0, 1]$ where the training points are sparse. A common error
is to average the squared errors first and then look for the terms; the bias needs the
*average prediction*.
""",
)

# ---------------------------------------------------------------- Ex 8
SOL8 = r"""
def cv_mse_ridge(X, y, lam, folds):
    fold_mse = []
    k = len(folds)
    for f in range(k):
        test = folds[f]
        train = np.concatenate([folds[g] for g in range(k) if g != f])
        beta = np.linalg.solve(X[train].T @ X[train] + lam * np.eye(X.shape[1]), X[train].T @ y[train])
        fold_mse.append(np.mean((y[test] - X[test] @ beta) ** 2))
    return float(np.mean(fold_mse))

Xp, yp = make_poly_diabetes()
folds = np.array_split(np.random.default_rng(0).permutation(len(yp)), 5)
lam_grid = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0])
cv_errors = np.array([cv_mse_ridge(Xp, yp, lam, folds) for lam in lam_grid])
best_lam = float(lam_grid[np.argmin(cv_errors)])
print("CV MSE per lambda:", np.round(cv_errors, 1))
print("best lambda:", best_lam, " CV RMSE: %.2f" % np.sqrt(cv_errors.min()))
"""
run_solution(SOL8)
_cv8 = ns["cv_errors"]
_order8 = np.sort(_cv8)
assert (_order8[1] - _order8[0]) / _order8[0] > 1e-3, "best lambda is a near tie"
assert 0 < int(np.argmin(_cv8)) < len(_cv8) - 1, "CV minimum is not interior"
h8 = sha_of(float(ns["best_lam"]))

ex.add(
    title="k-fold cross-validation to choose lambda",
    difficulty=2,
    prompt_md=r"""
Implement `cv_mse_ridge(X, y, lam, folds)` that returns the $k$-fold cross-validated mean
squared error (a Python `float`) of ridge regression without intercept: for each fold `f`,
fit $(X_{\text{train}}^\top X_{\text{train}} + \lambda I)^{-1}X_{\text{train}}^\top y_{\text{train}}$ on
the other folds, predict the held-out fold, record its MSE, and average the $k$ fold MSEs.

Then, on the 65 standardised degree-2 features of the diabetes data from
`make_poly_diabetes()` (setup cell), with the five folds and the grid given in the starter
cell, compute `cv_errors` (one CV MSE per grid value) and set `best_lam` to the grid value
with the smallest CV error. The data are standardised and centred globally for simplicity;
the mini-project does it properly inside the folds.
""",
    starter=r"""
def cv_mse_ridge(X, y, lam, folds):
    # YOUR CODE HERE
    return None

Xp, yp = make_poly_diabetes()
folds = np.array_split(np.random.default_rng(0).permutation(len(yp)), 5)   # five index arrays
lam_grid = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0])
cv_errors = None   # YOUR CODE HERE  (array with one CV MSE per lambda in lam_grid)
best_lam = None    # YOUR CODE HERE
""",
    solution=SOL8,
    check=r"""
# reference CV error for lambda = 10 computed directly
def _ref_cv(lam):
    out = []
    for f in range(5):
        te = folds[f]; tr = np.concatenate([folds[g] for g in range(5) if g != f])
        b = np.linalg.solve(Xp[tr].T @ Xp[tr] + lam * np.eye(Xp.shape[1]), Xp[tr].T @ yp[tr])
        out.append(np.mean((yp[te] - Xp[te] @ b) ** 2))
    return float(np.mean(out))
try:
    got10 = cv_mse_ridge(Xp, yp, 10.0, folds)
except Exception:
    got10 = None
check_close('cv_mse_ridge at lambda = 10 matches the reference', got10, _ref_cv(10.0), tol=1e-6)
try:
    _shape_ok = cv_errors is not None and np.shape(cv_errors) == lam_grid.shape
except Exception:
    _shape_ok = False
check('cv_errors has one entry per grid value', _shape_ok)
try:
    _cv = np.asarray(cv_errors, dtype=float)
    _u_shape = _shape_ok and 0 < int(np.argmin(_cv)) < len(lam_grid) - 1
    _worse = _shape_ok and bool(_cv[0] > 1.05 * np.min(_cv))
except Exception:
    _u_shape = _worse = False
check('the CV curve is U-shaped (minimum strictly inside the grid)', _u_shape)
check('too little regularisation is worse than the best lambda by > 5%', _worse)
try:
    _best = float(best_lam)
except Exception:
    _best = None
check_hash('hidden: the selected lambda', _best, 'HASH8')
""".replace("HASH8", h8),
    explanation_md=r"""
Each fold plays the role of fresh data once; averaging the five held-out errors estimates the
true risk of "ridge with this $\lambda$" far better than the training error, which decreases
monotonically as $\lambda \to 0$. With 65 features and 442 observations the curve is clearly
U-shaped: at small $\lambda$ the many interaction terms fit noise (and one column, `sex^2`,
duplicates `sex`, so without a penalty the fit is not even unique), at very large $\lambda$ the
model collapses towards predicting the mean. The minimiser is $\lambda = 100$, where the CV
RMSE is about $55.6$ against $61.4$ for near-OLS ($\lambda = 0.01$). Relative to the target's
standard deviation of 77 that is a cross-validated $R^2$ of about $1 - 55.6^2/77^2 \approx 0.48$:
about half the variance of disease progression is predictable from these features. Two
refinements matter in practice: standardising *inside* each training fold
(done in the mini-project), and reporting the error of the chosen $\lambda$ from a *nested*
loop, because the minimum of twelve noisy estimates is optimistic.
""",
)

# ---------------------------------------------------------------- Ex 9 (conceptual)
ex.add_conceptual(
    title="Why standardise before ridge and lasso?",
    difficulty=2,
    prompt_md=r"""
A colleague fits a lasso to predict house prices from *floor area in square metres*,
*distance to the city centre in kilometres* and *number of rooms*, without standardising, and
reports that the lasso "selected" floor area and distance but set the rooms coefficient to
zero — "so the number of rooms does not matter once you know the area". Floor areas run from
40 to 250; distances from 0.5 to 30; rooms from 1 to 7.

1. Explain why the penalty $\lambda\sum_j|\beta_j|$ treats these three coefficients unfairly,
   and in which direction the unfairness goes.
2. Explain what standardising the features changes about the fitted model and about the
   interpretation of the coefficients.
3. After standardising the features as in part 2, the same colleague also standardised the
   *target* and let the penalty act on the intercept too. Does penalising the intercept do any
   harm here, and when would it?
""",
    answer_md=r"""
1. The penalty charges the same $\lambda$ per unit of $|\beta_j|$ whatever the units of $x_j$.
   Write $\beta_j = \gamma_j/s_j$, where $s_j$ is the standard deviation of $x_j$ and $\gamma_j$
   the effect of a one-standard-deviation change: the penalty becomes
   $\sum_j(\lambda/s_j)\,|\gamma_j|$, so a lasso on raw features is a lasso on standardised
   features with a different penalty for each. Floor area has the largest spread ($s \approx 60$
   for areas between 40 and 250), so its effect per standard deviation is penalised least; rooms
   has the smallest ($s \approx 2$), so the same effect costs it about 30 times as much.
   Coordinate descent shows the same thing: a coefficient is set to exactly zero once
   $|x_j^\top r| \le \lambda$, and $x_j^\top r$ scales with the spread of $x_j$. So rooms is the
   first coefficient to be zeroed, whatever its real importance — and because area and rooms
   are strongly correlated, once rooms is out, area absorbs its effect, which makes the
   colleague's conclusion look plausible. The selection reflects units, not importance: measure
   area in hectares ($s \approx 0.006$) and area would be the one dropped.
2. Standardising ($z_j = (x_j - \bar x_j)/s_j$) puts every feature on the scale "one standard
   deviation", so $\lambda$ penalises *effect per standard deviation* equally across features;
   the same penalty then means the same thing for every coefficient. The fitted *predictions*
   of an unpenalised model are unchanged by standardising (OLS is equivariant to rescaling),
   but the penalised fit genuinely changes, and the coefficients become comparable: "one
   standard deviation more area adds this many euros". To report effects in original units,
   divide each standardised coefficient by $s_j$.
3. Standardising the target is harmless in itself (it only rescales $\lambda$). With the
   features standardised as in part 2, the intercept penalty does no visible harm either: with
   centred features and a standardised — hence centred — target, the intercept's best value is
   0, so a penalty pulling it towards 0 never bites. It does harm as soon as something is not centred (raw features,
   one-hot columns, a target with a non-zero mean): the intercept then has to carry
   $\bar y - \bar x^\top\beta$, and shrinking it drags every prediction towards 0 for no
   statistical benefit — there is no variance to trade for it, since the mean is estimated from
   all $n$ points. Leave the intercept unpenalised (`fit_intercept=True`, or centre $X$ and $y$
   yourself).
""",
)

# ---------------------------------------------------------------- Ex 10 (stretch)
SOL10 = r"""
def poisson_newton(X, y, offset, n_iter=25, tol=1e-10):
    beta = np.zeros(X.shape[1])
    for _ in range(n_iter):
        mu = np.exp(offset + X @ beta)
        step = np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (y - mu))
        beta = beta + step
        if np.abs(step).max() < tol:
            break
    return beta

def poisson_deviance(y, mu):
    terms = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0) - (y - mu)
    return float(2.0 * np.sum(terms))
"""
run_solution(SOL10)
_g = np.random.default_rng(20)
_n10 = 500
_X10 = np.column_stack([np.ones(_n10), _g.normal(size=_n10), _g.binomial(1, 0.4, size=_n10).astype(float)])
_t10 = _g.uniform(0.2, 1.0, size=_n10)
_y10 = _g.poisson(_t10 * np.exp(_X10 @ np.array([-0.3, -0.35, 0.5]))).astype(float)
_b10 = ns["poisson_newton"](_X10, _y10, np.log(_t10))
_pr10 = ns["PoissonRegressor"](alpha=0.0, tol=1e-12, max_iter=10_000).fit(_X10[:, 1:], _y10 / _t10, sample_weight=_t10)
assert np.abs(np.r_[_pr10.intercept_, _pr10.coef_] - _b10).max() < 1e-5
_rr10 = float(np.exp(_b10[2]))
_dev10 = ns["poisson_deviance"](_y10, np.exp(np.log(_t10) + _X10 @ _b10))
safe_to_hash(_rr10); safe_to_hash(_dev10)
h10a = sha_of(_rr10)
h10b = sha_of(_dev10)

ex.add(
    title="Poisson regression with an exposure offset",
    difficulty=3,
    prompt_md=r"""
Counts $y_i$ observed over exposures $t_i$ follow $y_i \sim \text{Poisson}(\mu_i)$ with
$\log\mu_i = \log t_i + \beta^\top x_i$. Implement

* `poisson_newton(X, y, offset, n_iter=25, tol=1e-10)` — Newton's method for the maximum
  likelihood estimate, starting from $\beta = 0$, with $\mu = \exp(\text{offset} + X\beta)$,
  score $X^\top(y - \mu)$ and Hessian (of the negative log-likelihood) $X^\top\operatorname{diag}(\mu)X$;
* `poisson_deviance(y, mu)` — $D = 2\sum_i\big[y_i\log(y_i/\mu_i) - (y_i - \mu_i)\big]$ as a
  `float`, with the convention $0\log 0 = 0$.

The checks generate 500 synthetic insurance policies (intercept, a standardised age score and
an urban indicator; exposures between 0.2 and 1 years) and compare with
`PoissonRegressor(alpha=0)` fitted to the *rates* `y / t` with `sample_weight=t`, which is
the scikit-learn way of expressing an offset.
""",
    starter=r"""
def poisson_newton(X, y, offset, n_iter=25, tol=1e-10):
    beta = np.zeros(X.shape[1])
    # YOUR CODE HERE
    return None

def poisson_deviance(y, mu):
    # YOUR CODE HERE  (remember 0 * log 0 = 0)
    return None
""",
    solution=SOL10,
    check=r"""
_g = np.random.default_rng(20)
_n = 500
_X = np.column_stack([np.ones(_n), _g.normal(size=_n), _g.binomial(1, 0.4, size=_n).astype(float)])
_t = _g.uniform(0.2, 1.0, size=_n)
_y = _g.poisson(_t * np.exp(_X @ np.array([-0.3, -0.35, 0.5]))).astype(float)
try:
    b = poisson_newton(_X, _y, np.log(_t))
except Exception:
    b = None
_pr = PoissonRegressor(alpha=0.0, tol=1e-12, max_iter=10_000).fit(_X[:, 1:], _y / _t, sample_weight=_t)
check_close('Newton matches sklearn PoissonRegressor with the offset expressed as rates + weights', b, np.r_[_pr.intercept_, _pr.coef_], tol=1e-5)
try:
    _score0 = b is not None and bool(np.allclose(_X.T @ (_y - np.exp(np.log(_t) + _X @ b)), 0, atol=1e-6))
except Exception:
    _score0 = False
check('score equations hold at the MLE: X^T (y - mu) = 0', _score0)
try:
    dev_toy = poisson_deviance(np.array([2., 0., 3.]), np.array([1.5, 0.5, 2.5]))
    dev_sat = poisson_deviance(np.array([2., 0., 3.]), np.array([2., 1e-9, 3.]))
except Exception:
    dev_toy = dev_sat = None
check_close('deviance of y = (2, 0, 3) against mu = (1.5, 0.5, 2.5) is 1.245', dev_toy, 1.24466, tol=1e-4)
try:
    _sat0 = dev_sat is not None and bool(abs(dev_sat) < 1e-6)
except Exception:
    _sat0 = False
check('a (near-)saturated fit has deviance about 0', _sat0)
try:
    rr_urban = float(np.exp(b[2]))
except Exception:
    rr_urban = None
check_hash('hidden: rate ratio exp(beta_urban) (3 decimals)', rr_urban, 'HASH10A')
try:
    dev_fit = poisson_deviance(_y, np.exp(np.log(_t) + _X @ b))
except Exception:
    dev_fit = None
check_hash('hidden: residual deviance of the fitted model (3 decimals)', dev_fit, 'HASH10B')
""".replace("HASH10A", h10a).replace("HASH10B", h10b),
    explanation_md=r"""
With the canonical log link the Poisson log-likelihood is $\sum_i[y_i\eta_i - e^{\eta_i}]$
(plus a constant) with $\eta_i = \log t_i + \beta^\top x_i$; its gradient is
$X^\top(y - \mu)$ and its Hessian $-X^\top\operatorname{diag}(\mu)X$ — the GLM pattern where
$W_{ii} = \operatorname{Var}(y_i) = \mu_i$. Newton therefore converges in a handful of steps
from $\beta = 0$. The offset enters only through $\mu$ and is never multiplied by a
coefficient; the scikit-learn equivalent models the rate $y_i/t_i$ with weight $t_i$, which
gives the same likelihood up to a constant. The deviance compares the fit to the saturated
model that sets $\mu_i = y_i$; a zero count contributes $2\mu_i$ (its $y\log y$ term is zero by
convention), which is why `np.where` is needed to avoid `0 * log(0)`. For well-specified Poisson
data with counts of this size (about 0.65 per policy here) the deviance is close to $n - p$, and
a much larger value signals overdispersion. At much smaller expected counts, such as real claim
frequencies of 0.05–0.15 per policy, the deviance stays well below $n - p$ even when the variance
is twice the mean; compare the Pearson statistic $\sum_i(y_i - \mu_i)^2/\mu_i$ with $n - p$
instead (concept guide, Section 7).
""",
)

# ---------------------------------------------------------------- Ex 11 (stretch)
SOL11 = r"""
def loo_ridge_mse(X, y, lam):
    H = X @ np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T)
    e = y - H @ y
    return float(np.mean((e / (1.0 - np.diag(H))) ** 2))
"""
run_solution(SOL11)
_grid11 = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
_loo11 = np.array([ns["loo_ridge_mse"](_X4, _y4, l) for l in _grid11])
_sorted11 = np.sort(_loo11)
assert (_sorted11[1] - _sorted11[0]) / _sorted11[0] > 1e-3, "LOO-optimal lambda is a near tie"
_best11 = float(_grid11[np.argmin(_loo11)])
_loo_at_3 = ns["loo_ridge_mse"](_X4, _y4, 3.0)
safe_to_hash(_loo_at_3)
h11a = sha_of(_best11)
h11b = sha_of(_loo_at_3)

ex.add(
    title="The leave-one-out shortcut for ridge",
    difficulty=3,
    prompt_md=r"""
For OLS, ridge and other penalised least-squares fits $\hat y = Hy$ the leave-one-out
cross-validation error is

$$\operatorname{CV}_{\text{LOO}} = \frac1n\sum_{i=1}^{n}\left(\frac{y_i - \hat y_i}{1 - h_{ii}}\right)^2,$$

with no refitting. Implement `loo_ridge_mse(X, y, lam)` for ridge regression without
intercept (`X` standardised, `y` centred), using $H_\lambda = X(X^\top X + \lambda I)^{-1}X^\top$,
and return the LOO mean squared error as a `float`. The checks compare it with the brute-force
version (60 refits) on `make_design()`, then ask for the LOO-optimal $\lambda$ on the grid
`[0.1, 0.3, 1, 3, 10, 30, 100]`.
""",
    starter=r"""
def loo_ridge_mse(X, y, lam):
    # YOUR CODE HERE  (hat matrix, residuals, divide by 1 - h_ii)
    return None
""",
    solution=SOL11 + r"""

X_, y_, _ = make_design()
grid_ = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
loo_ = np.array([loo_ridge_mse(X_, y_, l) for l in grid_])
print("LOO MSE per lambda:", loo_)
print("LOO-optimal lambda:", grid_[np.argmin(loo_)])
""",
    check=r"""
_X, _y, _bt = make_design()
def _loo_brute(X, y, lam):
    errs = []
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        b = np.linalg.solve(X[m].T @ X[m] + lam * np.eye(X.shape[1]), X[m].T @ y[m])
        errs.append((y[i] - X[i] @ b) ** 2)
    return float(np.mean(errs))
try:
    s1 = loo_ridge_mse(_X, _y, 1.0); s30 = loo_ridge_mse(_X, _y, 30.0)
except Exception:
    s1 = s30 = None
check_close('shortcut equals brute force at lambda = 1', s1, _loo_brute(_X, _y, 1.0), tol=1e-8)
check_close('shortcut equals brute force at lambda = 30', s30, _loo_brute(_X, _y, 30.0), tol=1e-8)
check('returns a Python float', isinstance(s1, float))
_grid = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
try:
    _loo = np.array([loo_ridge_mse(_X, _y, l) for l in _grid])
    _best = float(_grid[np.argmin(_loo)])
    _at3 = loo_ridge_mse(_X, _y, 3.0)
except Exception:
    _best = _at3 = None
check_hash('hidden: LOO-optimal lambda on the grid', _best, 'HASH11A')
check_hash('hidden: LOO MSE at lambda = 3 (3 decimals)', _at3, 'HASH11B')
""".replace("HASH11A", h11a).replace("HASH11B", h11b),
    explanation_md=r"""
Deleting observation $i$ and refitting changes the prediction at $x_i$ by exactly
$e_i h_{ii}/(1 - h_{ii})$, so the leave-one-out residual is $e_i/(1 - h_{ii})$ — a consequence
of the Sherman–Morrison formula for a rank-one update of $(X^\top X + \lambda I)^{-1}$. The
shortcut costs one fit instead of $n$, and for ridge the hat matrix is available from the same
solve that gives the coefficients; `RidgeCV` uses this identity, while generalised
cross-validation (GCV) replaces each $h_{ii}$ by the average $\operatorname{tr}(H)/n$. High-leverage points have their residuals
inflated most. A frequent slip is to forget that the
formula requires the *same* $H$ to produce $\hat y$ and the $h_{ii}$: mixing the OLS hat matrix
with ridge residuals breaks the identity.
""",
)

# ---------------------------------------------------------------- Ex 12 (project)
PROJECT_DATA = r"""
# ---- diabetes data: 442 patients, 10 baseline features, target = disease progression after one year ----
from sklearn.datasets import load_diabetes
diab = load_diabetes()
X_all, y_all, feature_names = diab.data, diab.target, list(diab.feature_names)
g = np.random.default_rng(0)
perm = g.permutation(len(y_all))
test_idx, train_idx = perm[:89], perm[89:]                    # ~20% held out, touched once at the end
X_train, y_train = X_all[train_idx], y_all[train_idx]
X_test, y_test = X_all[test_idx], y_all[test_idx]
print(f"train {X_train.shape}, test {X_test.shape}; target mean {y_all.mean():.1f}, sd {y_all.std():.1f}")
"""

ex.add_project(
    title="Mini-project: regularised regression on the diabetes data, done honestly",
    difficulty=3,
    prompt_md=r"""
Build an end-to-end regularised regression on the diabetes data (442 patients, 10 features,
target = a measure of disease progression one year after baseline):

1. **Preprocessing inside the folds.** Write a `fit_predict(X_tr, y_tr, X_te, method, lam)`
   helper that standardises the features and centres the target using *training* statistics
   only, fits OLS / ridge (closed form) / lasso (`sklearn.linear_model.Lasso` or your own
   coordinate descent), and returns predictions for `X_te` on the original target scale.
2. **Nested cross-validation.** For ridge and for lasso, run 5-fold *outer* CV on the training
   set; inside each outer training fold, choose $\lambda$ from a logarithmic grid by 5-fold
   *inner* CV using the **one-standard-error rule** (the largest $\lambda$ whose inner-CV error
   is within one standard error of the minimum), then score the outer test fold. Report the
   outer-CV RMSE of OLS, ridge and lasso.
3. **Final models.** Choose $\lambda$ for ridge and lasso by 5-fold CV (same rule) on the whole
   training set, refit, and compare the three coefficient vectors (standardised scale) in a
   bar chart. Which features does the lasso drop? Relate it to the collinearity of the serum
   measurements: `s1` and `s2` are correlated at 0.90, but how well is `s1` predicted by all
   the other features together?
4. **Honest test error with uncertainty.** Evaluate the final models on the 89 held-out test
   patients and report the test RMSE with a 95 % bootstrap confidence interval (resample the test
   residuals 2,000 times, Module 10).
""",
    rubric_md=r"""
- Standardisation and centring are fitted on the training part of every split — no test or
  validation statistics leak into any fit.
- The nested loop is genuinely nested: the $\lambda$ scored on an outer fold was chosen without
  that fold.
- OLS, ridge and lasso are compared on the same folds, and you state which differences are
  within the fold-to-fold noise (the three RMSEs are within a unit of each other here, while
  the fold-to-fold standard deviation is about 5).
- The lasso sets some coefficients to exactly zero and you explain the pattern via
  collinearity: `s1` is almost a linear combination of `s2`–`s5` ($R^2 \approx 0.98$ against the
  other nine features; VIFs of about 55 and 38 for `s1` and `s2` on this training split), so
  once `s3` and `s5` carry the serum information, dropping `s1` and `s2` raises the training
  RMSE of OLS only from 53.3 to 53.9.
- The test RMSE is reported with a bootstrap confidence interval, and you note that an interval
  from 89 patients is wide (roughly ±6 to ±7 units), so the models cannot be separated on the test set.
- (Bonus) Repeat with all 65 degree-2 polynomial features. Does ridge or lasso gain more from
  regularisation when the design is wider?
""",
    starter=PROJECT_DATA + r"""

# YOUR CODE HERE
# def fit_predict(X_tr, y_tr, X_te, method, lam): ...   (standardise with training stats; method in {"ols", "ridge", "lasso"})
# def cv_fold_mse(X, y, method, lam, folds): ...        (one held-out MSE per fold)
# def choose_lam(X, y, method, grid, folds): ...        (one-standard-error rule)
# nested CV: outer 5 folds; inner 5 folds choose lam from a log grid
# final fits, coefficient bar chart, test RMSE with a bootstrap CI
""",
    solution_sketch_md=r"""
`fit_predict` computes `mu, sd = X_tr.mean(0), X_tr.std(0)` and `ym = y_tr.mean()`, fits on
`(X_tr - mu) / sd` and `y_tr - ym`, and returns `((X_te - mu) / sd) @ beta + ym`. Ridge is
`np.linalg.solve(Z.T @ Z + lam * I, Z.T @ yc)`; for the lasso use
`Lasso(alpha=lam / n, fit_intercept=False)` on the centred data. A `cv_fold_mse` helper over
a list of fold index arrays is reused at both levels: `choose_lam` turns its per-fold MSEs
into a mean and a standard error and applies the one-SE rule; the outer loop calls it on an
inner `np.array_split` of the outer-training indices, then scores the outer test fold with the
chosen $\lambda$. Expect outer-CV RMSEs of about 55 for all three methods — regularisation
helps little on 10 well-chosen features with 353 patients, which is itself a finding (the CV
curve is almost flat up to $\lambda \approx 100$ for ridge and $\lambda \approx 1000$ for the
lasso, which is why the one-SE rule picks large values). The final lasso keeps only `sex`,
`bmi`, `bp`, `s3` and `s5` and drops `age`, `s1`, `s2`, `s4` and `s6`. The pair `s1`, `s2` is
correlated at $0.90$, which on its own would explain a VIF of only about 5; the real reason is
that `s1` is almost a linear combination of `s2`–`s5` ($R^2 = 0.98$ against the other nine
features on the training split, VIFs about 55 and 38 for `s1` and `s2`). Their large,
opposite-signed OLS coefficients mostly re-express information the other serum measures
already carry, so once `s3` and `s5` are in, dropping `s1` and `s2` raises the training RMSE of
OLS only from 53.3 to 53.9 and the lasso can zero both at little cost. The test RMSE is about
54 with bootstrap 95 % intervals 11 to 15 units wide — far wider than the differences between
methods.
""",
    solution_code=PROJECT_DATA + r"""

from sklearn.linear_model import Lasso

def fit_predict(X_tr, y_tr, X_te, method, lam=0.0):
    mu, sd, ym = X_tr.mean(axis=0), X_tr.std(axis=0), y_tr.mean()     # training statistics only
    Z, yc = (X_tr - mu) / sd, y_tr - ym
    if method == "ols":
        beta = np.linalg.lstsq(Z, yc, rcond=None)[0]
    elif method == "ridge":
        beta = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ yc)
    elif method == "lasso":
        beta = Lasso(alpha=lam / len(yc), fit_intercept=False, tol=1e-8, max_iter=50_000).fit(Z, yc).coef_
    return ((X_te - mu) / sd) @ beta + ym, beta

def cv_fold_mse(X, y, method, lam, folds):
    out = []
    for f in range(len(folds)):
        te = folds[f]; tr = np.concatenate([folds[k] for k in range(len(folds)) if k != f])
        pred, _ = fit_predict(X[tr], y[tr], X[te], method, lam)
        out.append(np.mean((y[te] - pred) ** 2))
    return np.array(out)                                               # one MSE per fold

def choose_lam(X, y, method, grid, folds):
    # one-standard-error rule: the largest lambda whose CV MSE is within one SE of the minimum
    fold_mse = np.array([cv_fold_mse(X, y, method, lam, folds) for lam in grid])
    mean, se = fold_mse.mean(axis=1), fold_mse.std(axis=1, ddof=1) / np.sqrt(len(folds))
    i_min = int(np.argmin(mean))
    return float(grid[int(np.max(np.where(mean <= mean[i_min] + se[i_min])[0]))])

grids = {"ridge": np.logspace(-1, 3.5, 19), "lasso": np.logspace(-1, 3.5, 19)}   # wide enough that the choice is interior
outer = np.array_split(g.permutation(len(y_train)), 5)
results = {"ols": [], "ridge": [], "lasso": []}
chosen = {"ridge": [], "lasso": []}
for f in range(5):
    te = outer[f]; tr = np.concatenate([outer[k] for k in range(5) if k != f])
    pred, _ = fit_predict(X_train[tr], y_train[tr], X_train[te], "ols")
    results["ols"].append(np.sqrt(np.mean((y_train[te] - pred) ** 2)))
    inner = np.array_split(g.permutation(len(tr)), 5)                  # inner folds *inside* the outer training set
    for method in ("ridge", "lasso"):
        lam = choose_lam(X_train[tr], y_train[tr], method, grids[method], inner)
        chosen[method].append(lam)
        pred, _ = fit_predict(X_train[tr], y_train[tr], X_train[te], method, lam)
        results[method].append(np.sqrt(np.mean((y_train[te] - pred) ** 2)))
print("nested 5-fold CV RMSE (mean +/- sd over outer folds):")
for method, r in results.items():
    extra = "" if method == "ols" else f"   inner-chosen lambdas: {np.round(chosen[method], 2)}"
    print(f"  {method:6s} {np.mean(r):6.2f} +/- {np.std(r):4.2f}{extra}")

# final models: lambda by 5-fold CV on the whole training set, then refit
folds_final = np.array_split(g.permutation(len(y_train)), 5)
lam_final = {m: choose_lam(X_train, y_train, m, grids[m], folds_final) for m in ("ridge", "lasso")}
print("\nfinal lambdas:", lam_final)
coefs, test_pred = {}, {}
for method in ("ols", "ridge", "lasso"):
    test_pred[method], coefs[method] = fit_predict(X_train, y_train, X_test, method, lam_final.get(method, 0.0))
print("\nstandardised coefficients (feature: OLS / ridge / lasso):")
for j, name in enumerate(feature_names):
    print(f"  {name:4s} {coefs['ols'][j]:8.2f} {coefs['ridge'][j]:8.2f} {coefs['lasso'][j] + 0.0:8.2f}" + ("   <- dropped by lasso" if coefs["lasso"][j] == 0 else ""))
Zs = (X_train - X_train.mean(0)) / X_train.std(0)
print("correlation(s1, s2) on the training set: %.3f" % np.corrcoef(Zs[:, 4], Zs[:, 5])[0, 1])
# how redundant is s1? R^2 of s1 on the other nine features, and the OLS training fit without s1 and s2
A1 = np.column_stack([np.ones(len(Zs)), np.delete(Zs, 4, axis=1)])
r2_s1 = 1 - np.sum((Zs[:, 4] - A1 @ np.linalg.lstsq(A1, Zs[:, 4], rcond=None)[0]) ** 2) / np.sum((Zs[:, 4] - Zs[:, 4].mean()) ** 2)
yc_tr = y_train - y_train.mean()
rmse_all = np.sqrt(np.mean((yc_tr - Zs @ np.linalg.lstsq(Zs, yc_tr, rcond=None)[0]) ** 2))
Z8 = np.delete(Zs, [4, 5], axis=1)
rmse_wo = np.sqrt(np.mean((yc_tr - Z8 @ np.linalg.lstsq(Z8, yc_tr, rcond=None)[0]) ** 2))
print("R^2 of s1 on the other nine features: %.3f (VIF %.0f)" % (r2_s1, 1 / (1 - r2_s1)))
print("training RMSE of OLS: %.2f with all ten features, %.2f without s1 and s2" % (rmse_all, rmse_wo))

w = 0.27
plt.bar(np.arange(10) - w, coefs["ols"], w, label="OLS")
plt.bar(np.arange(10), coefs["ridge"], w, label=f"ridge (lambda = {lam_final['ridge']:.1f})")
plt.bar(np.arange(10) + w, coefs["lasso"], w, label=f"lasso (lambda = {lam_final['lasso']:.1f})")
plt.xticks(range(10), feature_names); plt.axhline(0, color="k", lw=0.6)
plt.title("Diabetes data: standardised coefficients of the three final models")
plt.xlabel("feature"); plt.ylabel("coefficient (per standard deviation)"); plt.legend(); plt.show()

# honest test error with a bootstrap confidence interval
gb = np.random.default_rng(1)
print("\nheld-out test RMSE with 95% bootstrap CI (2,000 resamples of the 89 test residuals):")
for method in ("ols", "ridge", "lasso"):
    resid = y_test - test_pred[method]
    rmse = np.sqrt(np.mean(resid ** 2))
    boot = np.array([np.sqrt(np.mean(gb.choice(resid, size=len(resid), replace=True) ** 2)) for _ in range(2000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  {method:6s} RMSE = {rmse:5.2f}   95% CI [{lo:5.2f}, {hi:5.2f}]")
print("The intervals overlap almost completely: 89 test patients cannot rank these models.")
""",
)

ex.write(MOD / "exercises.ipynb", MOD / "solutions.ipynb")
kinds = [it["kind"] for it in ex.items]
print("exercises:", len(ex.items), "| code:", kinds.count("code"), "| concept:", kinds.count("concept"),
      "| project:", kinds.count("project"))
print("difficulties:", [it["difficulty"] for it in ex.items])
