"""K-means, silhouette, gap statistic and variation decomposition for project 4.

K-means and the silhouette are written in NumPy and checked against
scikit-learn in test_segmentation.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

DATA = Path(__file__).parent / 'data'
FEATURES = ['Idade', 'Gasto_Mensal', 'Tempo_de_Assinatura', 'Taxa_de_Uso', 'Suporte_Tickets']


def load():
    return pd.read_csv(DATA / 'subscribers.csv')


def standardize(X):
    X = np.asarray(X, dtype=float)
    return (X - X.mean(0)) / X.std(0)


def _sq_distances(X, C):
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)


def _kmeanspp(X, k, rng):
    # k-means++: each new center is drawn with probability proportional to the squared distance to the nearest center
    centers = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = _sq_distances(X, np.array(centers)).min(1)
        centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(centers)


def kmeans(X, k, n_init=10, seed=0, max_iter=300):
    """Lloyd with k-means++ initialization. Returns (labels, centers, inertia) of the best of n_init runs."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        C = _kmeanspp(X, k, rng)
        for _ in range(max_iter):
            labels = _sq_distances(X, C).argmin(1)
            new = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(k)])
            if np.allclose(new, C):
                break
            C = new
        labels = _sq_distances(X, C).argmin(1)
        inertia = _sq_distances(X, C)[np.arange(len(X)), labels].sum()
        if best is None or inertia < best[2]:
            best = (labels, C, inertia)
    return best


def silhouette_samples(X, labels):
    """s = (b - a) / max(a, b): a is the mean distance to the point's own cluster, b to the nearest other cluster."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    D = np.sqrt(_sq_distances(X, X))
    clusters = np.unique(labels)
    sums = np.column_stack([D[:, labels == g].sum(1) for g in clusters])
    sizes = np.array([(labels == g).sum() for g in clusters])
    own = np.searchsorted(clusters, labels)
    a = sums[np.arange(len(X)), own] / np.maximum(sizes[own] - 1, 1)
    others = sums / sizes
    others[np.arange(len(X)), own] = np.inf
    b = others.min(1)
    s = (b - a) / np.maximum(a, b)
    s[sizes[own] == 1] = 0.0
    return s


def silhouette(X, labels):
    return silhouette_samples(X, labels).mean()


def gap(X, ks, n_ref=50, seed=0):
    """Gap statistic of Tibshirani, Walther and Hastie (2001).

    Reference: uniform points in a box aligned with the principal components
    of the data. Gap(k) = mean of log W_k in the reference - log W_k in the data.
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt.T
    lo, hi = P.min(0), P.max(0)
    rows = []
    for k in ks:
        log_w = np.log(kmeans(X, k, seed=seed)[2])
        ref = np.array([np.log(kmeans(rng.uniform(lo, hi, P.shape) @ Vt, k, n_init=3, seed=seed + i)[2])
                        for i in range(n_ref)])
        rows.append({'k': k, 'gap': ref.mean() - log_w, 's': ref.std() * np.sqrt(1 + 1 / n_ref)})
    return pd.DataFrame(rows).set_index('k')


def k_by_gap(table):
    """Smallest k with Gap(k) >= Gap(k+1) - s(k+1)."""
    ks = list(table.index)
    for k, k1 in zip(ks, ks[1:]):
        if table.loc[k, 'gap'] >= table.loc[k1, 'gap'] - table.loc[k1, 's']:
            return k
    return ks[-1]


def decomposition(X, labels):
    """T = W + B (total, within-cluster and between-cluster sums of squares and cross products)."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    Xc = X - X.mean(0)
    T = Xc.T @ Xc
    W = np.zeros_like(T)
    for g in np.unique(labels):
        Xg = X[labels == g] - X[labels == g].mean(0)
        W += Xg.T @ Xg
    return T, W, T - W


def within_correlation(X, labels):
    """Within-cluster correlation, from W (what is left after removing each cluster's mean)."""
    _, W, _ = decomposition(X, labels)
    d = np.sqrt(np.diag(W))
    return W / np.outer(d, d)


def r2_between(X, labels):
    """Share of each variable's variance explained by the clusters (diag(B) / diag(T))."""
    T, _, B = decomposition(X, labels)
    return np.diag(B) / np.diag(T)


def sort_labels(labels, key):
    """Renumber the clusters by the mean of `key`, from lowest to highest (k-means numbers them at random)."""
    labels = np.asarray(labels)
    means = pd.Series(np.asarray(key, dtype=float)).groupby(labels).mean().sort_values()
    mapping = {g: i for i, g in enumerate(means.index)}
    return np.array([mapping[r] for r in labels])


def stability(X, k, n_boot=200, seed=0):
    """ARI between the clustering of the data and that of each bootstrap resample, both applied to every point."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    base_labels, _, _ = kmeans(X, k, seed=seed)
    aris = []
    for i in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        _, C, _ = kmeans(X[idx], k, n_init=5, seed=seed + i + 1)
        aris.append(adjusted_rand_score(base_labels, _sq_distances(X, C).argmin(1)))
    return np.array(aris)
