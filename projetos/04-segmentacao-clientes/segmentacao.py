"""K-means, silhueta, estatística gap e decomposição da variação do projeto 4.

O k-means e a silhueta estão escritos com NumPy e conferidos contra o
scikit-learn em test_segmentacao.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

DADOS = Path(__file__).parent / 'dados'
ATRIBUTOS = ['Idade', 'Gasto_Mensal', 'Tempo_de_Assinatura', 'Taxa_de_Uso', 'Suporte_Tickets']


def carregar():
    return pd.read_csv(DADOS / 'assinantes.csv')


def padronizar(X):
    X = np.asarray(X, dtype=float)
    return (X - X.mean(0)) / X.std(0)


def _distancias2(X, C):
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)


def _kmeanspp(X, k, rng):
    # k-means++: cada novo centro é sorteado com prob. proporcional à distância² ao centro mais próximo
    centros = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = _distancias2(X, np.array(centros)).min(1)
        centros.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(centros)


def kmeans(X, k, n_init=10, seed=0, max_iter=300):
    """Lloyd com início k-means++. Devolve (rótulos, centros, inércia) da melhor das n_init rodadas."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    melhor = None
    for _ in range(n_init):
        C = _kmeanspp(X, k, rng)
        for _ in range(max_iter):
            rot = _distancias2(X, C).argmin(1)
            novo = np.array([X[rot == j].mean(0) if np.any(rot == j) else C[j] for j in range(k)])
            if np.allclose(novo, C):
                break
            C = novo
        rot = _distancias2(X, C).argmin(1)
        inercia = _distancias2(X, C)[np.arange(len(X)), rot].sum()
        if melhor is None or inercia < melhor[2]:
            melhor = (rot, C, inercia)
    return melhor


def silhueta_amostras(X, rotulos):
    """s = (b - a) / max(a, b): a é a distância média ao próprio grupo, b ao grupo vizinho mais próximo."""
    X = np.asarray(X, dtype=float)
    rotulos = np.asarray(rotulos)
    D = np.sqrt(_distancias2(X, X))
    grupos = np.unique(rotulos)
    medias = np.column_stack([D[:, rotulos == g].sum(1) for g in grupos])
    tamanhos = np.array([(rotulos == g).sum() for g in grupos])
    proprio = np.searchsorted(grupos, rotulos)
    a = medias[np.arange(len(X)), proprio] / np.maximum(tamanhos[proprio] - 1, 1)
    outros = medias / tamanhos
    outros[np.arange(len(X)), proprio] = np.inf
    b = outros.min(1)
    s = (b - a) / np.maximum(a, b)
    s[tamanhos[proprio] == 1] = 0.0
    return s


def silhueta(X, rotulos):
    return silhueta_amostras(X, rotulos).mean()


def gap(X, ks, n_ref=50, seed=0):
    """Estatística gap de Tibshirani, Walther e Hastie (2001).

    Referência: pontos uniformes numa caixa alinhada aos componentes principais
    dos dados. Gap(k) = média de log W_k na referência - log W_k nos dados.
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt.T
    lo, hi = P.min(0), P.max(0)
    linhas = []
    for k in ks:
        log_w = np.log(kmeans(X, k, seed=seed)[2])
        ref = np.array([np.log(kmeans(rng.uniform(lo, hi, P.shape) @ Vt, k, n_init=3, seed=seed + i)[2])
                        for i in range(n_ref)])
        linhas.append({'k': k, 'gap': ref.mean() - log_w, 's': ref.std() * np.sqrt(1 + 1 / n_ref)})
    return pd.DataFrame(linhas).set_index('k')


def k_pelo_gap(tabela):
    """Menor k com Gap(k) >= Gap(k+1) - s(k+1)."""
    ks = list(tabela.index)
    for k, k1 in zip(ks, ks[1:]):
        if tabela.loc[k, 'gap'] >= tabela.loc[k1, 'gap'] - tabela.loc[k1, 's']:
            return k
    return ks[-1]


def decomposicao(X, rotulos):
    """T = W + B (somas de quadrados e produtos cruzados total, dentro e entre grupos)."""
    X = np.asarray(X, dtype=float)
    rotulos = np.asarray(rotulos)
    Xc = X - X.mean(0)
    T = Xc.T @ Xc
    W = np.zeros_like(T)
    for g in np.unique(rotulos):
        Xg = X[rotulos == g] - X[rotulos == g].mean(0)
        W += Xg.T @ Xg
    return T, W, T - W


def correlacao_intra(X, rotulos):
    """Correlação dentro dos grupos, a partir de W (o que sobra depois de tirar as médias de cada grupo)."""
    _, W, _ = decomposicao(X, rotulos)
    d = np.sqrt(np.diag(W))
    return W / np.outer(d, d)


def r2_entre(X, rotulos):
    """Fração da variância de cada variável explicada pelos grupos (diag(B) / diag(T))."""
    T, _, B = decomposicao(X, rotulos)
    return np.diag(B) / np.diag(T)


def ordenar_rotulos(rotulos, chave):
    """Renumera os grupos pela média de `chave`, do menor para o maior (o k-means numera ao acaso)."""
    rotulos = np.asarray(rotulos)
    medias = pd.Series(np.asarray(chave, dtype=float)).groupby(rotulos).mean().sort_values()
    mapa = {g: i for i, g in enumerate(medias.index)}
    return np.array([mapa[r] for r in rotulos])


def estabilidade(X, k, n_boot=200, seed=0):
    """ARI entre o agrupamento dos dados e o de cada reamostragem bootstrap, ambos aplicados a todos os pontos."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    base_rot, _, _ = kmeans(X, k, seed=seed)
    aris = []
    for i in range(n_boot):
        idx = rng.integers(0, len(X), len(X))
        _, C, _ = kmeans(X[idx], k, n_init=5, seed=seed + i + 1)
        aris.append(adjusted_rand_score(base_rot, _distancias2(X, C).argmin(1)))
    return np.array(aris)
