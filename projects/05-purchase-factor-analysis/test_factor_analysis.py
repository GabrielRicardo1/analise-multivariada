import numpy as np
import pytest
from scipy import stats

import factor_analysis as fa

fa_module = fa.factor_analyzer_compat()
from factor_analyzer import FactorAnalyzer  # noqa: E402
from factor_analyzer.rotator import Rotator  # noqa: E402


@pytest.fixture(scope='module')
def X():
    return fa.load()[fa.VARIABLES]


def test_bartlett_and_kmo_match_factor_analyzer(X):
    chi2, df, _, _ = fa.bartlett(X)
    chi2_ref, _ = fa_module.calculate_bartlett_sphericity(X)
    assert chi2 == pytest.approx(chi2_ref) and df == 10
    per_var, total = fa.kmo(X)
    per_var_ref, total_ref = fa_module.calculate_kmo(X)
    assert np.allclose(per_var, per_var_ref) and total == pytest.approx(total_ref)


def test_log_p_value_beyond_the_float_floor():
    # where scipy still copes, both computations agree
    for x, df in [(60, 10), (300, 10), (500, 7)]:
        assert fa.log_sf_chi2(x, df) == pytest.approx(stats.chi2.logsf(x, df), rel=1e-8)
    # with even df the tail has a closed form: e^(-x/2) * sum of (x/2)^j / j!, j < df/2
    x, s = 2052.93, 5
    a = x / 2
    exact = -a + np.log(sum(a**j / np.prod(range(1, j + 1)) for j in range(s)))
    assert fa.log_sf_chi2(x, 2 * s) == pytest.approx(exact, rel=1e-10)


@pytest.mark.parametrize('k', [1, 2])
def test_extraction_and_varimax_match_minres(X, k):
    L, _ = fa.principal_axis(fa.correlation(X), k)
    L, _ = fa.varimax(L)
    ref = FactorAnalyzer(n_factors=k, rotation='varimax' if k > 1 else None).fit(X)
    assert np.allclose(np.abs(L), np.abs(ref.loadings_), atol=1e-5)
    assert np.allclose(np.abs(fa.scores(X, L)), np.abs(ref.transform(X)), atol=1e-4)


def test_varimax_matches_rotator():
    L = np.random.default_rng(1).normal(size=(8, 3))
    mine, T = fa.varimax(L)
    ref = Rotator('varimax').fit_transform(L)
    # same solution up to column order and sign
    C = np.abs(np.corrcoef(mine.T, ref.T)[:3, 3:])
    assert np.allclose(np.sort(C.max(1)), 1, atol=1e-6)
    assert np.allclose(T @ T.T, np.eye(3))


def test_explained_variance():
    L = np.array([[0.8, 0.0], [0.6, 0.0], [0.0, 0.5], [0.0, 0.5]])
    total, share, cumulative = fa.explained_variance(L)
    assert np.allclose(total, [1.0, 0.5]) and np.allclose(share, [0.25, 0.125]) and cumulative[-1] == pytest.approx(0.375)


def test_parallel_analysis_finds_no_factor_in_noise():
    noise = np.random.default_rng(3).normal(size=(500, 5))
    _, _, k = fa.parallel_analysis(noise, n_sim=200)
    assert k == 0
    _, total = fa.kmo(noise)
    assert total < 0.6


def test_planted_single_factor_is_recovered():
    rng = np.random.default_rng(4)
    f = rng.normal(size=(2000, 1))
    loadings = np.array([[0.9, 0.8, 0.7, 0.6, 0.5]])
    X = f @ loadings + rng.normal(size=(2000, 5)) * np.sqrt(1 - loadings**2)
    _, _, k = fa.parallel_analysis(X, n_sim=200)
    assert k == 1
    L, _ = fa.principal_axis(fa.correlation(X), 1)
    assert np.allclose(L.ravel(), loadings.ravel(), atol=0.05)


def test_eta2():
    y = np.array([1.0, 1, 3, 3])
    assert fa.eta2(y, [0, 0, 1, 1]) == pytest.approx(1)
    assert fa.eta2(y, [0, 1, 0, 1]) == pytest.approx(0)
