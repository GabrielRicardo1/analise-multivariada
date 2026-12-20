import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import multialvo as ma


def test_gerar_curso_reproduz_a_base_do_material():
    X, Y, _ = ma.gerar_curso()
    # primeira linha do df_dsa.head() do curso
    assert X.iloc[0].tolist() == pytest.approx([5.618102, 1.740532, 89.255853], abs=1e-6)
    assert Y.iloc[0].tolist() == pytest.approx([66.385407, 23.102492, 33.626470], abs=1e-6)


def test_ols_multivariado_e_uma_regressao_por_alvo():
    X, Y, _ = ma.gerar_curso()
    B, E, S = ma.ols_multivariado(X, Y)
    for j, alvo in enumerate(ma.ALVOS):
        m = LinearRegression().fit(X, Y[alvo])
        assert B[0, j] == pytest.approx(m.intercept_)
        assert np.allclose(B[1:, j], m.coef_)
    assert np.allclose(S, S.T)
    assert np.allclose(E.mean(0), 0, atol=1e-9)


def test_previsao_condicional_bate_com_regressao():
    rng = np.random.default_rng(0)
    cov = np.array([[4.0, 1.6, 0.3], [1.6, 1.0, 0.2], [0.3, 0.2, 2.0]])
    Z = rng.multivariate_normal([1, 2, 3], cov, 200_000)
    m, c = ma.previsao_condicional([1, 2, 3], cov, [1, 2], Z[:, 1:])
    reg = LinearRegression().fit(Z[:, 1:], Z[:, 0])
    assert np.abs(m[:, 0] - reg.predict(Z[:, 1:])).mean() < 0.01
    assert c[0, 0] == pytest.approx(np.var(Z[:, 0] - reg.predict(Z[:, 1:])), rel=0.02)
    um, _ = ma.previsao_condicional([1, 2, 3], cov, [1, 2], [2.5, 3.0])
    assert um.shape == (1,)


def test_defasagens_alinhadas():
    M = np.arange(10)[:, None] * [1, 10]
    L = ma.defasagens(M, 2)
    assert L.shape == (8, 4)
    assert L[0].tolist() == [1, 10, 0, 0]   # prevendo M[2]: usa M[1] e M[0]
    assert ma.ultima_linha(M, 2).tolist() == [[9, 90, 8, 80]]


def test_variacoes():
    df = pd.DataFrame({'ipca': [0.5, 0.3], 'ibc_br': [100.0, 101.0], 'dolar': [5.0, 4.5], 'selic': [10.0, 10.5]},
                      index=pd.date_range('2020-01-01', periods=2, freq='MS'))
    v = ma.variacoes(df).iloc[0]
    assert v.atividade == pytest.approx(100 * np.log(1.01))
    assert v.cambio == pytest.approx(100 * np.log(0.9))
    assert v.selic == pytest.approx(0.5)


def test_janela_expansiva_nao_usa_o_futuro():
    D = pd.DataFrame({'a': np.arange(20.0)}, index=pd.date_range('2020-01-01', periods=20, freq='MS'))
    prev = ma.janela_expansiva(D, ['a'], lambda tr, t: [tr.a.iloc[-1]], '2020-11-01')
    assert len(prev) == 10
    assert np.allclose(prev.a.values, D.a.values[9:19])


def test_diebold_mariano():
    rng = np.random.default_rng(1)
    e_bom = rng.normal(0, 1, 500)
    e_ruim = rng.normal(0, 1.5, 500)
    estat, p = ma.diebold_mariano(e_ruim, e_bom)
    assert estat > 0 and p < 0.001
    estat2, p2 = ma.diebold_mariano(e_bom, e_ruim)
    assert estat2 == pytest.approx(-estat) and p2 == pytest.approx(p)
