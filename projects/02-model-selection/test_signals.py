import numpy as np
import pytest

import signals as sn


@pytest.fixture
def segments():
    rng = np.random.default_rng(0)
    t = np.arange(178)
    return np.array([a * np.sin(t / f + phase) + rng.normal(0, 3, 178)
                     for a, f, phase in zip(rng.uniform(10, 300, 50), rng.uniform(2, 10, 50), rng.uniform(0, 6, 50))])


def test_features_do_not_depend_on_level_or_sign(segments):
    base = sn.features(segments)
    assert np.allclose(sn.features(-segments), base)
    assert np.allclose(sn.features(segments + 500), base)


def test_features_known_values():
    x = np.array([[0.0, 2, 0, 2, 0]])
    a = sn.features(x)[0]
    assert np.exp(a[1]) == pytest.approx(2)        # range
    assert np.exp(a[2]) == pytest.approx(2)        # line length
    assert np.exp(a[3]) == pytest.approx(4)        # curvature
    assert a[4] == pytest.approx(1)                # crosses the mean at every step


def test_pipeline_takes_raw_segment(segments):
    assert sn.Features().fit_transform(segments).shape == (50, 5)


def test_split_keeps_prevalence():
    X, y = sn.load()
    X_tr, X_va, X_te, y_tr, y_va, y_te = sn.split(X, y)
    assert len(y_tr) + len(y_va) + len(y_te) == len(y)
    for part in (y_tr, y_va, y_te):
        assert part.mean() == pytest.approx(0.2, abs=0.002)
    assert not set(X_tr.index) & set(X_te.index)


def test_undersampling_balances():
    y = np.array([1] * 20 + [0] * 80)
    i = sn.undersample(y)
    assert len(i) == 40 and y[i].mean() == 0.5 and len(set(i)) == 40


def test_bootstrap_of_identical_models_is_zero():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = rng.random(300)
    diff, (lo, hi) = sn.bootstrap_auc_difference(y, p, p, n=200)
    assert diff == 0 and lo == 0 and hi == 0
