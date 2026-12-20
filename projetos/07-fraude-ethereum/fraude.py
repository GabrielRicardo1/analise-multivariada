"""Dados, grupos e pipeline do projeto 7 (fraude em contas Ethereum).

A base é a Ethereum Fraud Detection do Kaggle: uma linha por endereço, com
contagens e valores das transações em ether e em tokens ERC20, e FLAG = 1
para endereços marcados como fraude.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

DADOS = Path(__file__).parent / 'dados'
IDENTIFICADORES = ['unnamed: 0', 'index', 'address']
TOKENS = ['erc20 most sent token type', 'erc20_most_rec_token_type']
ALVO = 'flag'


def normalizar_colunas(df):
    """Os nomes vêm com espaço no começo e maiúsculas misturadas, e o arquivo
    de dados novos usa outra grafia. Minúsculas e sem espaço nas pontas."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def carregar():
    return normalizar_colunas(pd.read_csv(DADOS / 'transacoes_ethereum.csv.gz'))


def carregar_nova_conta():
    return normalizar_colunas(pd.read_csv(DADOS / 'nova_conta.csv'))


def atributos(df):
    """Colunas numéricas que variam, sem identificadores, alvo e os dois
    tipos de token (texto)."""
    fora = set(IDENTIFICADORES + TOKENS + [ALVO])
    return [c for c in df.columns if c not in fora and df[c].nunique() > 1]


def colunas_erc20(colunas):
    return [c for c in colunas if c.startswith('erc20') or c == 'total erc20 tnxs']


def origem_erc20(df):
    """'ausente' quando o bloco ERC20 está vazio, 'zero' quando a conta tem
    zero transações de token e 'com tokens' no resto."""
    total = df['total erc20 tnxs']
    return pd.Series(np.select([total.isna(), total.eq(0)], ['ausente', 'zero'], 'com tokens'), index=df.index)


def conta_vazia(df):
    return df['sent tnx'].eq(0) & df['received tnx'].eq(0)


def grupos(df, colunas):
    """Rótulo de grupo para a validação: linhas com atributos idênticos ficam
    juntas, e o mesmo endereço repetido também. Junta as duas relações com
    union-find."""
    n = len(df)
    pai = np.arange(n)

    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    chaves = [pd.util.hash_pandas_object(df[colunas], index=False).to_numpy(), df['address'].to_numpy()]
    for chave in chaves:
        primeiro = {}
        for i, k in enumerate(chave):
            if k in primeiro:
                a, b = raiz(i), raiz(primeiro[k])
                pai[a] = b
            else:
                primeiro[k] = i
    return np.array([raiz(i) for i in range(n)])


class SelecionaColunas(BaseEstimator, TransformerMixin):
    def __init__(self, colunas=None):
        self.colunas = colunas

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return normalizar_colunas(X)[list(self.colunas)]


class ERC20AusenteComoZero(BaseEstimator, TransformerMixin):
    """Na base, o bloco ERC20 vazio só aparece em fraudes e o zero só em
    contas legítimas: é a forma como cada classe foi coletada, não o
    comportamento da conta. Trocar o vazio por zero tira esse atalho do
    modelo."""

    def fit(self, X, y=None):
        self.colunas_ = colunas_erc20(X.columns)
        return self

    def transform(self, X):
        X = X.copy()
        X[self.colunas_] = X[self.colunas_].fillna(0)
        return X


def montar_modelo(colunas, neutralizar_erc20=True, **params):
    passos = [('colunas', SelecionaColunas(colunas))]
    if neutralizar_erc20:
        passos.append(('erc20', ERC20AusenteComoZero()))
    padrao = dict(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.9,
                  colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric='aucpr')
    passos.append(('xgb', XGBClassifier(**{**padrao, **params})))
    return Pipeline(passos)


def limiar_por_recall(y, prob, recall_minimo):
    """Maior limiar que ainda atinge o recall pedido: o de maior precisão
    entre os que pegam pelo menos essa fração das fraudes."""
    precisao, recall, limiares = precision_recall_curve(y, prob)
    ok = recall[:-1] >= recall_minimo
    return limiares[ok].max()
