import numpy as np
import pytest
from sklearn import cluster, metrics

import segmentation as sg


@pytest.fixture
def three_clusters():
    # three clouds with no internal correlation, with means lined up on a diagonal
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0, 0], [3, 3, 3], [6, 6, 6]])
    X = np.vstack([rng.normal(c, 1, (40, 3)) for c in centers])
    return X, np.repeat([0, 1, 2], 40)


def test_kmeans_matches_sklearn():
    Z = sg.standardize(sg.load()[sg.FEATURES])
    for k in [2, 3, 4]:
        _, _, inertia = sg.kmeans(Z, k, n_init=20)
        ref = cluster.KMeans(k, n_init=20, random_state=0).fit(Z)
        assert inertia == pytest.approx(ref.inertia_, rel=1e-6)


def test_silhouette_matches_sklearn(three_clusters):
    X, _ = three_clusters
    labels = np.random.default_rng(1).integers(0, 4, len(X))
    labels[0] = 5  # single-point cluster
    assert np.allclose(sg.silhouette_samples(X, labels), metrics.silhouette_samples(X, labels))
    assert sg.silhouette(X, labels) == pytest.approx(metrics.silhouette_score(X, labels))


def test_decomposition_and_within_correlation(three_clusters):
    X, labels = three_clusters
    T, W, B = sg.decomposition(X, labels)
    assert np.allclose(T, W + B)
    assert np.corrcoef(X.T)[0, 1] > 0.8
    assert np.abs(sg.within_correlation(X, labels) - np.eye(3)).max() < 0.25
    assert np.all(sg.r2_between(X, labels) > 0.8)


def test_gap_finds_three_clusters(three_clusters):
    X, _ = three_clusters
    assert sg.k_by_gap(sg.gap(X, range(1, 6), n_ref=20)) == 3


def test_sort_labels():
    labels = np.array([2, 2, 0, 1, 1])
    key = np.array([10, 12, 50, 1, 2])
    assert sg.sort_labels(labels, key).tolist() == [1, 1, 2, 0, 0]


def test_stability_high_with_separated_clusters(three_clusters):
    X, _ = three_clusters
    assert np.median(sg.stability(X, 3, n_boot=30)) > 0.9
