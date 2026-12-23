"""Multivariate tests written with NumPy: Hotelling's T², MANOVA, MANCOVA,
LDA, Box's M and Mardia's normality tests.

All the tests on means come from the same place. I fit two linear models for
all the responses at once, the full one and the reduced one (without the term
I want to test), and compare the residual sum of squares and cross-products
matrices:

    E = residuals of the full model     H = residuals of the reduced model - E

The eigenvalues of E⁻¹H summarize how much the tested term explains in each
direction of the response space, and the four statistics (Wilks, Pillai,
Hotelling-Lawley and Roy) are different functions of those eigenvalues.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def sscp_residual(Y, X):
    """Residual sum of squares and cross-products matrix of Y ~ X."""
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    R = Y - X @ coef
    return R.T @ R


@dataclass
class MultivariateTest:
    eigenvalues: np.ndarray   # of E⁻¹H, in decreasing order
    p: int                    # number of responses
    q: int                    # hypothesis degrees of freedom
    v: int                    # error degrees of freedom

    @property
    def wilks(self):
        return float(np.prod(1 / (1 + self.eigenvalues)))

    @property
    def pillai(self):
        return float(np.sum(self.eigenvalues / (1 + self.eigenvalues)))

    @property
    def hotelling_lawley(self):
        return float(np.sum(self.eigenvalues))

    @property
    def roy(self):
        return float(self.eigenvalues[0])

    def table(self):
        """The four statistics with the F approximation of each, using the
        same formulas as statsmodels (Rao for Wilks; Roy is an upper bound).
        The column labels stay in Portuguese because the notebooks display
        this table."""
        p, q, v = self.p, self.q, self.v
        s = min(p, q)
        m = (abs(p - q) - 1) / 2
        n = (v - p - 1) / 2
        rows = {}

        lam = self.wilks
        r = v - (p - q + 1) / 2
        u = (p * q - 2) / 4
        t = np.sqrt((p**2 * q**2 - 4) / (p**2 + q**2 - 5)) if p**2 + q**2 - 5 > 0 else 1.0
        df1, df2 = p * q, r * t - 2 * u
        F = (1 - lam ** (1 / t)) / lam ** (1 / t) * df2 / df1
        rows['Wilks'] = (lam, F, df1, df2)

        V = self.pillai
        df1, df2 = s * (2 * m + s + 1), s * (2 * n + s + 1)
        F = df2 / df1 * V / (s - V)
        rows['Pillai'] = (V, F, df1, df2)

        U = self.hotelling_lawley
        if n > 0:
            b = (p + 2 * n) * (q + 2 * n) / (2 * (2 * n + 1) * (n - 1))
            df1 = p * q
            df2 = 4 + (p * q + 2) / (b - 1)
            c = (df2 - 2) / (2 * n)
            F = df2 / df1 * U / c
        else:
            df1, df2 = s * (2 * m + s + 1), s * (s * n + 1)
            F = df2 / df1 / s * U
        rows['Hotelling-Lawley'] = (U, F, df1, df2)

        theta = self.roy
        k = max(p, q)
        df1, df2 = k, v - k + q
        rows['Roy'] = (theta, df2 / df1 * theta, df1, df2)

        tab = pd.DataFrame(rows, index=['valor', 'F', 'gl num', 'gl den']).T
        tab['p-valor'] = stats.f.sf(tab['F'], tab['gl num'], tab['gl den'])
        return tab


def linear_test(Y, X_full, X_reduced):
    """Test of the term that is in X_full and not in X_reduced."""
    Y = np.asarray(Y, float)
    E = sscp_residual(Y, X_full)
    H = sscp_residual(Y, X_reduced) - E
    q = np.linalg.matrix_rank(X_full) - np.linalg.matrix_rank(X_reduced)
    v = len(Y) - np.linalg.matrix_rank(X_full)
    eigenvalues = np.linalg.eigvals(np.linalg.solve(E, H)).real
    eigenvalues = np.sort(np.clip(eigenvalues, 0, None))[::-1][: min(Y.shape[1], q)]
    return MultivariateTest(eigenvalues, Y.shape[1], q, v)


def dummies(groups):
    """0/1 columns for every group except the first (which becomes the reference)."""
    g = pd.Categorical(groups)
    return (g.codes[:, None] == np.arange(1, len(g.categories))).astype(float)


def manova(Y, groups, covariates=None):
    """One-way MANOVA. With covariates it becomes MANCOVA: the group effect
    is measured after removing what the covariates explain."""
    Y = np.asarray(Y, float)
    base = np.ones((len(Y), 1))
    if covariates is not None:
        base = np.column_stack([base, np.asarray(covariates, float)])
    return linear_test(Y, np.column_stack([base, dummies(groups)]), base)


def hotelling_t2(x, y):
    """Two-sample Hotelling's T² for independent samples, with pooled
    covariance. Returns T², F, degrees of freedom and p-value."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2, p = len(x), len(y), x.shape[1]
    S = ((n1 - 1) * np.atleast_2d(np.cov(x.T)) + (n2 - 1) * np.atleast_2d(np.cov(y.T))) / (n1 + n2 - 2)
    d = x.mean(0) - y.mean(0)
    t2 = n1 * n2 / (n1 + n2) * d @ np.linalg.solve(S, d)
    df1, df2 = p, n1 + n2 - p - 1
    F = t2 * df2 / ((n1 + n2 - 2) * p)
    return {'T2': t2, 'F': F, 'df': (df1, df2), 'p': stats.f.sf(F, df1, df2)}


def manova_permutation(Y, groups, n_perm=2000, seed=0):
    """Permutation p-value of Pillai's trace, shuffling the labels. It does
    not depend on normality, only on the observations being exchangeable
    under H0."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    obs = manova(Y, groups).pillai
    perm = np.array([manova(Y, rng.permutation(groups)).pillai for _ in range(n_perm)])
    return obs, (1 + np.sum(perm >= obs)) / (n_perm + 1)


def box_m(Y, groups):
    """Box's M for equality of covariance matrices, with the chi-square
    approximation. It is sensitive to non-normality: with fat tails it
    rejects even when the covariances are equal."""
    Y, groups = np.asarray(Y, float), np.asarray(groups)
    labels = pd.unique(groups)
    k, p, N = len(labels), Y.shape[1], len(Y)
    ns = np.array([np.sum(groups == g) for g in labels])
    covs = [np.cov(Y[groups == g].T) for g in labels]
    Sp = sum((n - 1) * S for n, S in zip(ns, covs)) / (N - k)
    M = (N - k) * np.linalg.slogdet(Sp)[1] - sum(
        (n - 1) * np.linalg.slogdet(S)[1] for n, S in zip(ns, covs))
    c = (np.sum(1 / (ns - 1)) - 1 / (N - k)) * (2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (k - 1))
    df = p * (p + 1) * (k - 1) / 2
    chi2 = M * (1 - c)
    return {'M': M, 'chi2': chi2, 'df': df, 'p': stats.chi2.sf(chi2, df)}


def mardia(X):
    """Mardia's (1970) multivariate skewness and kurtosis with their
    p-values. Under normality, the kurtosis b2 stays close to p(p+2)."""
    X = np.asarray(X, float)
    n, p = X.shape
    Z = X - X.mean(0)
    S = Z.T @ Z / n
    D = Z @ np.linalg.solve(S, Z.T)
    b1 = np.sum(D**3) / n**2
    b2 = np.mean(np.diag(D) ** 2)
    df = p * (p + 1) * (p + 2) / 6
    z = (b2 - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    return {'skewness': b1, 'p_skewness': stats.chi2.sf(n * b1 / 6, df),
            'kurtosis': b2, 'expected_kurtosis': p * (p + 2), 'p_kurtosis': 2 * stats.norm.sf(abs(z))}


def lda(X, y):
    """Discriminant directions from the eigenvectors of W⁻¹B, where W is the
    within-group scatter and B the between-group scatter. The eigenvalues are
    the same as those of E⁻¹H in the MANOVA."""
    X, y = np.asarray(X, float), np.asarray(y)
    mean = X.mean(0)
    W = np.zeros((X.shape[1],) * 2)
    B = np.zeros_like(W)
    for g in pd.unique(y):
        Xg = X[y == g]
        Zg = Xg - Xg.mean(0)
        W += Zg.T @ Zg
        d = (Xg.mean(0) - mean)[:, None]
        B += len(Xg) * d @ d.T
    eigenvalues, vectors = np.linalg.eig(np.linalg.solve(W, B))
    order = np.argsort(eigenvalues.real)[::-1][: min(X.shape[1], len(pd.unique(y)) - 1)]
    return eigenvalues.real[order], vectors.real[:, order]
