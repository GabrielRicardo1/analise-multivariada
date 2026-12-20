import numpy as np
import pytest

import sinais as sn


@pytest.fixture
def trechos():
    rng = np.random.default_rng(0)
    t = np.arange(178)
    return np.array([a * np.sin(t / f + fase) + rng.normal(0, 3, 178)
                     for a, f, fase in zip(rng.uniform(10, 300, 50), rng.uniform(2, 10, 50), rng.uniform(0, 6, 50))])


def test_atributos_nao_dependem_de_nivel_nem_de_sinal(trechos):
    base = sn.atributos(trechos)
    assert np.allclose(sn.atributos(-trechos), base)
    assert np.allclose(sn.atributos(trechos + 500), base)


def test_atributos_valores_conhecidos():
    x = np.array([[0.0, 2, 0, 2, 0]])
    a = sn.atributos(x)[0]
    assert np.exp(a[1]) == pytest.approx(2)        # amplitude
    assert np.exp(a[2]) == pytest.approx(2)        # comprimento de linha
    assert np.exp(a[3]) == pytest.approx(4)        # curvatura
    assert a[4] == pytest.approx(1)                # cruza a média em todo passo


def test_pipeline_recebe_trecho_bruto(trechos):
    assert sn.Atributos().fit_transform(trechos).shape == (50, 5)


def test_divisao_mantem_prevalencia():
    X, y = sn.carregar()
    X_tr, X_va, X_te, y_tr, y_va, y_te = sn.dividir(X, y)
    assert len(y_tr) + len(y_va) + len(y_te) == len(y)
    for parte in (y_tr, y_va, y_te):
        assert parte.mean() == pytest.approx(0.2, abs=0.002)
    assert not set(X_tr.index) & set(X_te.index)


def test_subamostragem_balanceia():
    y = np.array([1] * 20 + [0] * 80)
    i = sn.subamostrar(y)
    assert len(i) == 40 and y[i].mean() == 0.5 and len(set(i)) == 40


def test_bootstrap_de_modelos_iguais_e_zero():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = rng.random(300)
    dif, (lo, hi) = sn.bootstrap_diferenca_auc(y, p, p, n=200)
    assert dif == 0 and lo == 0 and hi == 0
