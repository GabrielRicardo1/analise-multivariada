import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

import sensores as sn


def test_dados_do_curso_iguais_ao_material():
    X, y, novos = sn.dados_do_curso()
    assert X.shape == (1000, 8)
    assert X.iloc[0, 0] == pytest.approx(0.496714, abs=1e-6)
    assert novos[0, :3] == pytest.approx([0.92528189, 0.16865137, 0.67635705])
    assert set(np.unique(y)) == {0, 1}


def test_secom_e_resumo():
    X, y, data = sn.carregar_secom()
    assert X.shape == (1567, 590)
    assert y.sum() == 104
    assert data.is_monotonic_increasing
    r = sn.resumo_colunas(X)
    assert r['constantes'] == 116 and r['mais da metade vazia'] == 28


def test_preprocessamento_tira_constante_e_padroniza():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({'a': rng.normal(5, 100, 200), 'b': 3.0, 'c': rng.normal(size=200)})
    X.loc[::7, 'c'] = np.nan
    Z = sn.preprocessamento().fit_transform(X)
    assert Z.shape == (200, 2)
    assert not np.isnan(Z).any()
    assert Z.std(axis=0) == pytest.approx([1, 1])


def test_analise_paralela_conta_fatores():
    rng = np.random.default_rng(1)
    n, p = 500, 30
    ruido = rng.normal(size=(n, p))
    assert sn.componentes_acima_do_acaso(sn.autovalores(ruido), sn.analise_paralela(ruido)) == 0
    fatores = rng.normal(size=(n, 2))
    cargas = np.zeros((2, p))
    cargas[0, :15], cargas[1, 15:] = 1, 1
    com_fatores = fatores @ cargas + rng.normal(0, 0.7, (n, p))
    assert sn.componentes_acima_do_acaso(sn.autovalores(com_fatores), sn.analise_paralela(com_fatores)) == 2


def test_autovalores_batem_com_sklearn():
    Z = np.random.default_rng(2).normal(size=(300, 6)) @ np.random.default_rng(3).normal(size=(6, 6))
    assert sn.autovalores(Z) == pytest.approx(PCA().fit(Z).explained_variance_)


def test_t2_e_q():
    rng = np.random.default_rng(4)
    Z = rng.normal(size=(1000, 5))
    pca = PCA(5).fit(Z)
    t2, q = sn.t2_e_q(pca, Z)
    assert q == pytest.approx(np.zeros(1000), abs=1e-20)      # com todos os componentes nada sobra
    assert t2.mean() == pytest.approx(5 * 999 / 1000, rel=1e-6)  # média do T² no ajuste = k * (n-1)/n
    pca2 = PCA(2).fit(Z)
    t2b, qb = sn.t2_e_q(pca2, Z)
    assert (qb > 0).all()


def test_divisao_temporal():
    tr, te = sn.divisao_temporal(10)
    assert list(tr) == list(range(7)) and list(te) == [7, 8, 9]
