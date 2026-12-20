import numpy as np
import pytest
from sklearn import cluster, metrics

import segmentacao as sg


@pytest.fixture
def tres_grupos():
    # três nuvens sem correlação interna, com médias alinhadas numa diagonal
    rng = np.random.default_rng(0)
    centros = np.array([[0, 0, 0], [3, 3, 3], [6, 6, 6]])
    X = np.vstack([rng.normal(c, 1, (40, 3)) for c in centros])
    return X, np.repeat([0, 1, 2], 40)


def test_kmeans_bate_com_sklearn():
    Z = sg.padronizar(sg.carregar()[sg.ATRIBUTOS])
    for k in [2, 3, 4]:
        _, _, inercia = sg.kmeans(Z, k, n_init=20)
        ref = cluster.KMeans(k, n_init=20, random_state=0).fit(Z)
        assert inercia == pytest.approx(ref.inertia_, rel=1e-6)


def test_silhueta_bate_com_sklearn(tres_grupos):
    X, _ = tres_grupos
    rot = np.random.default_rng(1).integers(0, 4, len(X))
    rot[0] = 5  # grupo com um ponto só
    assert np.allclose(sg.silhueta_amostras(X, rot), metrics.silhouette_samples(X, rot))
    assert sg.silhueta(X, rot) == pytest.approx(metrics.silhouette_score(X, rot))


def test_decomposicao_e_correlacao_intra(tres_grupos):
    X, rot = tres_grupos
    T, W, B = sg.decomposicao(X, rot)
    assert np.allclose(T, W + B)
    assert np.corrcoef(X.T)[0, 1] > 0.8
    assert np.abs(sg.correlacao_intra(X, rot) - np.eye(3)).max() < 0.25
    assert np.all(sg.r2_entre(X, rot) > 0.8)


def test_gap_acha_tres_grupos(tres_grupos):
    X, _ = tres_grupos
    assert sg.k_pelo_gap(sg.gap(X, range(1, 6), n_ref=20)) == 3


def test_ordenar_rotulos():
    rot = np.array([2, 2, 0, 1, 1])
    chave = np.array([10, 12, 50, 1, 2])
    assert sg.ordenar_rotulos(rot, chave).tolist() == [1, 1, 2, 0, 0]


def test_estabilidade_alta_com_grupos_separados(tres_grupos):
    X, _ = tres_grupos
    assert np.median(sg.estabilidade(X, 3, n_boot=30)) > 0.9
