"""Factor analysis for project 5, written in NumPy.

Adequacy tests (Bartlett and KMO), iterated principal axis extraction,
varimax rotation, regression-method scores and Horn's parallel analysis.
The results are checked against factor_analyzer in test_factor_analysis.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, special, stats

DATA = Path(__file__).parent / 'data'
VARIABLES = ['frequencia_compras', 'valor_medio', 'categoria_mais_comprada', 'tempo_loja', 'uso_app']
MIN_UNIQUENESS = 0.005  # same bound as factor_analyzer


def load():
    return pd.read_csv(DATA / 'purchases.csv')


def factor_analyzer_compat():
    """factor_analyzer 0.5.1 (the latest release) calls check_array with
    force_all_finite, an argument scikit-learn renamed to ensure_all_finite
    and later removed. Without this, FactorAnalyzer.fit breaks on current
    scikit-learn. Renames the argument and returns the module."""
    import factor_analyzer.factor_analyzer as module
    from sklearn.utils import check_array

    def patched_check_array(*args, force_all_finite=True, **kwargs):
        return check_array(*args, ensure_all_finite=force_all_finite, **kwargs)

    module.check_array = patched_check_array
    return module


def correlation(X):
    return np.corrcoef(np.asarray(X, float), rowvar=False)


def bartlett(X):
    """Sphericity test: H0 is that the correlation matrix is the identity.
    Returns the statistic, the degrees of freedom, the p-value and the log10
    of the p-value, which stays readable when the p-value falls below the
    float floor."""
    X = np.asarray(X, float)
    n, p = X.shape
    _, logdet = np.linalg.slogdet(correlation(X))
    chi2 = -(n - 1 - (2 * p + 5) / 6) * logdet
    df = p * (p - 1) / 2
    log_p = log_sf_chi2(chi2, df)
    return chi2, df, np.exp(log_p), log_p / np.log(10)


def log_sf_chi2(x, df):
    """Natural log of a chi-square p-value. scipy returns -inf when the
    p-value drops below ~1e-308; in that case I use the integral form of the
    upper incomplete gamma with u = x/2 + v:
    Γ(s, x/2) = e^(-x/2) ∫ (x/2 + v)^(s-1) e^(-v) dv, from 0 to infinity."""
    log_p = stats.chi2.logsf(x, df)
    if np.isfinite(log_p):
        return log_p
    s, a = df / 2, x / 2
    integral, _ = integrate.quad(lambda v: np.exp((s - 1) * np.log1p(v / a) - v), 0, np.inf)
    return -a + (s - 1) * np.log(a) + np.log(integral) - special.gammaln(s)


def partial_correlation(R):
    inv = np.linalg.inv(R)
    d = np.sqrt(np.diag(inv))
    P = -inv / np.outer(d, d)
    np.fill_diagonal(P, 1)
    return P


def kmo(X):
    """KMO per variable and overall: compares the correlations with the
    partial correlations. Close to 1, what the variables have in common is
    shared by all of them, not by pairs."""
    R = correlation(X)
    P = partial_correlation(R)
    off_diag = ~np.eye(len(R), dtype=bool)
    r2 = np.where(off_diag, R**2, 0)
    p2 = np.where(off_diag, P**2, 0)
    per_variable = r2.sum(0) / (r2.sum(0) + p2.sum(0))
    return per_variable, r2.sum() / (r2.sum() + p2.sum())


def principal_axis(R, n_factors, tol=1e-10, max_iter=100_000):
    """Iterated principal axis factoring. Starts with the squared multiple
    correlations on the diagonal and repeats the decomposition until the
    communalities stop changing. Converges to the same solution as
    factor_analyzer's minres (least squares on the off-diagonal residuals).
    The communality is capped at 1 - MIN_UNIQUENESS: when it hits that
    ceiling, the model is asking for a negative unique variance (Heywood
    case). Returns the loadings and the number of iterations."""
    R = np.asarray(R, float)
    h2 = 1 - 1 / np.diag(np.linalg.inv(R))
    for iteration in range(1, max_iter + 1):
        Rr = R.copy()
        np.fill_diagonal(Rr, h2)
        eigenvalues, eigenvectors = np.linalg.eigh(Rr)
        order = np.argsort(eigenvalues)[::-1][:n_factors]
        L = eigenvectors[:, order] * np.sqrt(np.clip(eigenvalues[order], 0, None))
        new = np.minimum((L**2).sum(1), 1 - MIN_UNIQUENESS)
        if np.abs(new - h2).max() < tol:
            h2 = new
            break
        h2 = new
    L = L * np.sign(L.sum(0))  # the sign is arbitrary: make the sum of the loadings positive
    return L, iteration


def varimax(L, tol=1e-8, max_iter=500):
    """Varimax rotation with Kaiser normalization. Returns the rotated
    loadings and the rotation matrix."""
    L = np.asarray(L, float)
    p, k = L.shape
    if k < 2:
        return L.copy(), np.eye(k)
    h = np.sqrt((L**2).sum(1, keepdims=True))
    A = L / h
    T = np.eye(k)
    criterion = 0
    for _ in range(max_iter):
        B = A @ T
        u, s, vt = np.linalg.svd(A.T @ (B**3 - B * (B**2).sum(0) / p))
        T = u @ vt
        if s.sum() < criterion * (1 + tol):
            break
        criterion = s.sum()
    sign = np.sign(((A @ T) * h).sum(0))
    return (A @ T) * h * sign, T * sign


def explained_variance(L):
    """Sum of squared loadings per factor, the share of the total variance
    (with standardized variables, the total variance is the number of
    variables) and the cumulative share."""
    total = (np.asarray(L) ** 2).sum(0)
    share = total / len(L)
    return total, share, np.cumsum(share)


def scores(X, L):
    """Scores by the regression method (Thurstone): Z R^-1 L."""
    X = np.asarray(X, float)
    Z = (X - X.mean(0)) / X.std(0)
    return Z @ np.linalg.solve(correlation(X), L)


def parallel_analysis(X, n_sim=1000, percentile=95, seed=0):
    """Horn's parallel analysis: eigenvalues of the data's correlation matrix
    against the percentile of the eigenvalues of independent normal data of
    the same size. The factors kept are those whose eigenvalue beats chance."""
    X = np.asarray(X, float)
    n, p = X.shape
    rng = np.random.default_rng(seed)
    simulated = np.array([
        np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, p)), rowvar=False)))[::-1]
        for _ in range(n_sim)
    ])
    observed = np.sort(np.linalg.eigvalsh(correlation(X)))[::-1]
    threshold = np.percentile(simulated, percentile, axis=0)
    n_factors = int(np.argmin(observed > threshold)) if not (observed > threshold).all() else p
    return observed, threshold, n_factors


def eta2(y, groups):
    """Share of the variance of y explained by the groups (R² of a one-way
    ANOVA)."""
    y = pd.Series(np.asarray(y, float))
    g = pd.Series(np.asarray(groups))
    means = y.groupby(g).transform('mean')
    return ((means - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()
