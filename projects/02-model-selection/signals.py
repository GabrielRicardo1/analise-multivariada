"""Dados, divisão e atributos do projeto 2.

Cada linha da base são 178 medidas seguidas de um sinal. Os atributos daqui
resumem o tamanho da oscilação de cada trecho, que é onde está a diferença
entre as classes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

DADOS = Path(__file__).parent / 'dados'
NOMES_ATRIBUTOS = ['log_desvio', 'log_amplitude', 'log_comprimento_linha', 'log_curvatura', 'cruzamentos_media']


def carregar():
    df = pd.read_csv(DADOS / 'sinais.csv.gz')
    y = df.pop('LABEL_TARGET').astype(int)
    return df, y


def atributos(X):
    """Cinco números por trecho:
    - desvio-padrão e amplitude (máximo - mínimo), em log;
    - comprimento de linha: média de |x[t+1] - x[t]|, quanto o sinal anda por passo;
    - curvatura: média de |segunda diferença|, quanto ele muda de direção;
    - fração dos passos em que o sinal cruza a própria média.
    Nenhum depende do nível nem do sinal (trocar x por -x ou somar uma
    constante não muda nada)."""
    X = np.asarray(X, float)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(d1, axis=1)
    centrado = X - X.mean(1, keepdims=True)
    eps = 1e-9
    return np.column_stack([
        np.log(X.std(1) + eps),
        np.log(np.ptp(X, axis=1) + eps),
        np.log(np.abs(d1).mean(1) + eps),
        np.log(np.abs(d2).mean(1) + eps),
        (centrado[:, :-1] * centrado[:, 1:] < 0).mean(1),
    ])


class Atributos(BaseEstimator, TransformerMixin):
    """Os atributos acima como etapa de pipeline, para o modelo salvo receber
    o trecho bruto."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return atributos(X)

    def get_feature_names_out(self, input_features=None):
        return np.array(NOMES_ATRIBUTOS)


def dividir(X, y, seed=0):
    """Treino, validação e teste em 70/15/15, estratificado pela classe e com
    semente fixa."""
    X_tr, X_resto, y_tr, y_resto = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_resto, y_resto, test_size=0.5, stratify=y_resto, random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def subamostrar(y, seed=0):
    """Índices com todos os positivos e o mesmo número de negativos sorteados
    (o undersampling do curso)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = rng.choice(np.flatnonzero(y == 0), len(pos), replace=False)
    return rng.permutation(np.concatenate([pos, neg]))


def bootstrap_diferenca_auc(y, p_a, p_b, n=2000, seed=0):
    """Intervalo de 95% para AUC(a) - AUC(b) nas mesmas observações,
    reamostrando as linhas."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng = np.random.default_rng(seed)
    difs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        difs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    difs = np.array(difs)
    return roc_auc_score(y, p_a) - roc_auc_score(y, p_b), np.percentile(difs, [2.5, 97.5])
