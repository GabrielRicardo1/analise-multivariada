import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import multitarget as ma


def test_generate_course_data_matches_the_material():
    X, Y, _ = ma.generate_course_data()
    # first row of the course's df_dsa.head()
    assert X.iloc[0].tolist() == pytest.approx([5.618102, 1.740532, 89.255853], abs=1e-6)
    assert Y.iloc[0].tolist() == pytest.approx([66.385407, 23.102492, 33.626470], abs=1e-6)


def test_multivariate_ols_is_one_regression_per_target():
    X, Y, _ = ma.generate_course_data()
    B, E, S = ma.multivariate_ols(X, Y)
    for j, target in enumerate(ma.TARGETS):
        m = LinearRegression().fit(X, Y[target])
        assert B[0, j] == pytest.approx(m.intercept_)
        assert np.allclose(B[1:, j], m.coef_)
    assert np.allclose(S, S.T)
    assert np.allclose(E.mean(0), 0, atol=1e-9)


def test_conditional_mean_matches_regression():
    rng = np.random.default_rng(0)
    cov = np.array([[4.0, 1.6, 0.3], [1.6, 1.0, 0.2], [0.3, 0.2, 2.0]])
    Z = rng.multivariate_normal([1, 2, 3], cov, 200_000)
    m, c = ma.conditional_mean([1, 2, 3], cov, [1, 2], Z[:, 1:])
    reg = LinearRegression().fit(Z[:, 1:], Z[:, 0])
    assert np.abs(m[:, 0] - reg.predict(Z[:, 1:])).mean() < 0.01
    assert c[0, 0] == pytest.approx(np.var(Z[:, 0] - reg.predict(Z[:, 1:])), rel=0.02)
    single, _ = ma.conditional_mean([1, 2, 3], cov, [1, 2], [2.5, 3.0])
    assert single.shape == (1,)


def test_lags_are_aligned():
    M = np.arange(10)[:, None] * [1, 10]
    L = ma.lags(M, 2)
    assert L.shape == (8, 4)
    assert L[0].tolist() == [1, 10, 0, 0]   # predicting M[2]: uses M[1] and M[0]
    assert ma.last_row(M, 2).tolist() == [[9, 90, 8, 80]]


def test_changes():
    df = pd.DataFrame({'ipca': [0.5, 0.3], 'ibc_br': [100.0, 101.0], 'dolar': [5.0, 4.5], 'selic': [10.0, 10.5]},
                      index=pd.date_range('2020-01-01', periods=2, freq='MS'))
    v = ma.changes(df).iloc[0]
    assert v.atividade == pytest.approx(100 * np.log(1.01))
    assert v.cambio == pytest.approx(100 * np.log(0.9))
    assert v.selic == pytest.approx(0.5)


def test_expanding_window_does_not_use_the_future():
    D = pd.DataFrame({'a': np.arange(20.0)}, index=pd.date_range('2020-01-01', periods=20, freq='MS'))
    forecasts = ma.expanding_window(D, ['a'], lambda tr, t: [tr.a.iloc[-1]], '2020-11-01')
    assert len(forecasts) == 10
    assert np.allclose(forecasts.a.values, D.a.values[9:19])


def test_diebold_mariano():
    rng = np.random.default_rng(1)
    e_good = rng.normal(0, 1, 500)
    e_bad = rng.normal(0, 1.5, 500)
    stat, p = ma.diebold_mariano(e_bad, e_good)
    assert stat > 0 and p < 0.001
    stat2, p2 = ma.diebold_mariano(e_good, e_bad)
    assert stat2 == pytest.approx(-stat) and p2 == pytest.approx(p)
