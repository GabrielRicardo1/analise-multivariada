import numpy as np
import pytest
from scipy import stats

import fatorial as fa

modulo_fa = fa.factor_analyzer_compativel()
from factor_analyzer import FactorAnalyzer  # noqa: E402
from factor_analyzer.rotator import Rotator  # noqa: E402


@pytest.fixture(scope='module')
def X():
    return fa.carregar()[fa.VARIAVEIS]


def test_bartlett_e_kmo_batem_com_factor_analyzer(X):
    qui2, gl, _, _ = fa.bartlett(X)
    qui2_ref, _ = modulo_fa.calculate_bartlett_sphericity(X)
    assert qui2 == pytest.approx(qui2_ref) and gl == 10
    por_var, total = fa.kmo(X)
    por_var_ref, total_ref = modulo_fa.calculate_kmo(X)
    assert np.allclose(por_var, por_var_ref) and total == pytest.approx(total_ref)


def test_log_do_p_valor_alem_do_piso_do_float():
    # onde o scipy ainda dá conta, as duas contas coincidem
    for x, gl in [(60, 10), (300, 10), (500, 7)]:
        assert fa.log_sf_qui2(x, gl) == pytest.approx(stats.chi2.logsf(x, gl), rel=1e-8)
    # com gl par a cauda tem forma fechada: e^(-x/2) * soma de (x/2)^j / j!, j < gl/2
    x, s = 2052.93, 5
    a = x / 2
    exato = -a + np.log(sum(a**j / np.prod(range(1, j + 1)) for j in range(s)))
    assert fa.log_sf_qui2(x, 2 * s) == pytest.approx(exato, rel=1e-10)


@pytest.mark.parametrize('k', [1, 2])
def test_extracao_e_varimax_batem_com_minres(X, k):
    L, _ = fa.eixos_principais(fa.correlacao(X), k)
    L, _ = fa.varimax(L)
    ref = FactorAnalyzer(n_factors=k, rotation='varimax' if k > 1 else None).fit(X)
    assert np.allclose(np.abs(L), np.abs(ref.loadings_), atol=1e-5)
    assert np.allclose(np.abs(fa.escores(X, L)), np.abs(ref.transform(X)), atol=1e-4)


def test_varimax_bate_com_rotator():
    L = np.random.default_rng(1).normal(size=(8, 3))
    meu, T = fa.varimax(L)
    ref = Rotator('varimax').fit_transform(L)
    # mesma solução a menos da ordem e do sinal das colunas
    C = np.abs(np.corrcoef(meu.T, ref.T)[:3, 3:])
    assert np.allclose(np.sort(C.max(1)), 1, atol=1e-6)
    assert np.allclose(T @ T.T, np.eye(3))


def test_variancia_explicada():
    L = np.array([[0.8, 0.0], [0.6, 0.0], [0.0, 0.5], [0.0, 0.5]])
    soma, prop, acum = fa.variancia_explicada(L)
    assert np.allclose(soma, [1.0, 0.5]) and np.allclose(prop, [0.25, 0.125]) and acum[-1] == pytest.approx(0.375)


def test_paralela_em_ruido_nao_acha_fator():
    ruido = np.random.default_rng(3).normal(size=(500, 5))
    _, _, k = fa.analise_paralela(ruido, n_sim=200)
    assert k == 0
    _, total = fa.kmo(ruido)
    assert total < 0.6


def test_um_fator_plantado_e_recuperado():
    rng = np.random.default_rng(4)
    f = rng.normal(size=(2000, 1))
    cargas = np.array([[0.9, 0.8, 0.7, 0.6, 0.5]])
    X = f @ cargas + rng.normal(size=(2000, 5)) * np.sqrt(1 - cargas**2)
    _, _, k = fa.analise_paralela(X, n_sim=200)
    assert k == 1
    L, _ = fa.eixos_principais(fa.correlacao(X), 1)
    assert np.allclose(L.ravel(), cargas.ravel(), atol=0.05)


def test_eta2():
    y = np.array([1.0, 1, 3, 3])
    assert fa.eta2(y, [0, 0, 1, 1]) == pytest.approx(1)
    assert fa.eta2(y, [0, 1, 0, 1]) == pytest.approx(0)
