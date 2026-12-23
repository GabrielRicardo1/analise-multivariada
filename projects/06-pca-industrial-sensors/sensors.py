"""Dados e peças de PCA do projeto 6.

Duas bases: a do curso, gerada com np.random (8 "sensores" independentes e um
alvo sorteado), e a SECOM, 1.567 lotes de uma fábrica de semicondutores com
590 sensores e o resultado do teste de linha (passa ou falha).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DADOS = Path(__file__).parent / 'dados'


def dados_do_curso(seed=42):
    """Refaz a base do material na mesma ordem de sorteio: 1000 x 8 normais,
    o alvo com randint e uma linha de "sensores novos" para o deploy."""
    np.random.seed(seed)
    X = pd.DataFrame(np.random.randn(1000, 8), columns=[f'Atributo_{i}' for i in range(1, 9)])
    y = np.random.randint(0, 2, 1000)
    novos = np.random.randn(1, 8)
    return X, y, novos


def carregar_secom():
    """Sensores, alvo (1 = falha) e data/hora do teste de cada lote."""
    df = pd.read_csv(DADOS / 'secom.csv.gz', parse_dates=['data'])
    return df.drop(columns=['data', 'falha']), df['falha'].to_numpy(), df['data']


def resumo_colunas(X, limite_ausentes=0.5):
    """Quantos sensores são constantes, quantos têm mais de `limite_ausentes`
    vazios e a faixa de desvio-padrão dos que sobram."""
    constantes = X.nunique() <= 1
    vazios = X.isna().mean() > limite_ausentes
    sobra = X.loc[:, ~constantes & ~vazios]
    return {'sensores': X.shape[1], 'constantes': int(constantes.sum()), 'mais da metade vazia': int(vazios.sum()),
            'sobram': sobra.shape[1], 'menor desvio': float(sobra.std().min()), 'maior desvio': float(sobra.std().max())}


def sem_colunas_vazias(X, limite_ausentes=0.5):
    return X.loc[:, X.isna().mean() <= limite_ausentes]


def preprocessamento():
    """Mediana nos ausentes, tira os sensores constantes (padronizar uma coluna
    constante divide por zero) e padroniza. Tudo aprendido no treino."""
    return make_pipeline(SimpleImputer(strategy='median'), VarianceThreshold(1e-12), StandardScaler())


def autovalores(Z):
    """Autovalores da matriz de covariância, do maior para o menor."""
    return np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]


def analise_paralela(Z, n=20, q=95, seed=0):
    """Autovalores que o acaso daria: embaralha cada coluna de forma
    independente (some a correlação, fica a distribuição de cada sensor) e
    devolve o percentil q de cada posição em n repetições. Componente real é
    o que fica acima disso."""
    rng = np.random.default_rng(seed)
    Z = np.asarray(Z, float)
    nulos = [autovalores(np.column_stack([rng.permutation(c) for c in Z.T])) for _ in range(n)]
    return np.percentile(nulos, q, axis=0)


def componentes_acima_do_acaso(autoval, nulo):
    """Quantos componentes, a partir do primeiro, ficam acima do nulo. Para no
    primeiro que não fica: lá no fim da lista um autovalor pequeno pode passar
    do nulo por acaso, e isso não é componente."""
    abaixo = np.flatnonzero(np.asarray(autoval) <= np.asarray(nulo))
    return int(abaixo[0]) if len(abaixo) else len(autoval)


def t2_e_q(pca, Z):
    """As duas estatísticas de monitoramento com PCA. T² de Hotelling mede o
    quanto o lote se afasta dentro do plano dos componentes (escores divididos
    pela variância de cada um); Q, ou SPE, mede o que sobra fora do plano
    (erro de reconstrução)."""
    Z = np.asarray(Z, float)
    escores = pca.transform(Z)
    t2 = (escores ** 2 / pca.explained_variance_).sum(axis=1)
    q = ((Z - pca.inverse_transform(escores)) ** 2).sum(axis=1)
    return t2, q


def divisao_temporal(n, fracao_treino=0.7):
    """Índices de treino (os primeiros lotes) e de teste (os últimos)."""
    corte = int(n * fracao_treino)
    return np.arange(corte), np.arange(corte, n)
