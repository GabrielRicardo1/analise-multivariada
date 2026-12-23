import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

import sensors as sn


def test_course_data_matches_the_material():
    X, y, new = sn.course_data()
    assert X.shape == (1000, 8)
    assert X.iloc[0, 0] == pytest.approx(0.496714, abs=1e-6)
    assert new[0, :3] == pytest.approx([0.92528189, 0.16865137, 0.67635705])
    assert set(np.unique(y)) == {0, 1}


def test_secom_and_summary():
    X, y, date = sn.load_secom()
    assert X.shape == (1567, 590)
    assert y.sum() == 104
    assert date.is_monotonic_increasing
    r = sn.column_summary(X)
    assert r['constantes'] == 116 and r['mais da metade vazia'] == 28


def test_preprocessing_drops_constant_and_standardizes():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({'a': rng.normal(5, 100, 200), 'b': 3.0, 'c': rng.normal(size=200)})
    X.loc[::7, 'c'] = np.nan
    Z = sn.preprocessing().fit_transform(X)
    assert Z.shape == (200, 2)
    assert not np.isnan(Z).any()
    assert Z.std(axis=0) == pytest.approx([1, 1])


def test_parallel_analysis_counts_factors():
    rng = np.random.default_rng(1)
    n, p = 500, 30
    noise = rng.normal(size=(n, p))
    assert sn.components_above_chance(sn.eigenvalues(noise), sn.parallel_analysis(noise)) == 0
    factors = rng.normal(size=(n, 2))
    loadings = np.zeros((2, p))
    loadings[0, :15], loadings[1, 15:] = 1, 1
    with_factors = factors @ loadings + rng.normal(0, 0.7, (n, p))
    assert sn.components_above_chance(sn.eigenvalues(with_factors), sn.parallel_analysis(with_factors)) == 2


def test_eigenvalues_match_sklearn():
    Z = np.random.default_rng(2).normal(size=(300, 6)) @ np.random.default_rng(3).normal(size=(6, 6))
    assert sn.eigenvalues(Z) == pytest.approx(PCA().fit(Z).explained_variance_)


def test_t2_and_q():
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(1000, 5))
    pca = PCA(5).fit(Z)
    t2, q = sn.t2_and_q(pca, Z)
    assert q == pytest.approx(np.zeros(1000), abs=1e-20)      # with every component nothing is left over
    assert t2.mean() == pytest.approx(5 * 999 / 1000, rel=1e-6)  # mean T² on the fitted data = k * (n-1)/n
    pca2 = PCA(2).fit(Z)
    t2b, qb = sn.t2_and_q(pca2, Z)
    assert (qb > 0).all()


def test_time_split():
    tr, te = sn.time_split(10)
    assert list(tr) == list(range(7)) and list(te) == [7, 8, 9]
