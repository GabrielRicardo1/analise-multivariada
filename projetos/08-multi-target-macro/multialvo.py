"""Dados e funções do projeto 8: regressão com vários alvos.

Parte 1: a base simulada do curso, gerada com a mesma semente e na mesma
ordem de sorteios, para saber os coeficientes e o ruído verdadeiros.
Parte 2: séries mensais do Banco Central (SGS) e previsão um passo à frente
com janela expansiva.
"""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DADOS = Path(__file__).parent / 'dados'
ATRIBUTOS = ['taxa_juros', 'taxa_cambio', 'producao_industrial']
ALVOS = ['pib', 'inflacao', 'taxa_desemprego']

# coeficientes e desvio do ruído usados pelo curso para gerar os alvos
B_VERDADEIRO = pd.DataFrame([[2, 0.5, -0.1], [3, 2, 0.3], [0.5, 0.2, 0.4]], index=ATRIBUTOS, columns=ALVOS)
SIGMA_VERDADEIRO = pd.Series([5.0, 2.0, 1.0], index=ALVOS)

SERIES_SGS = {433: 'ipca', 24364: 'ibc_br', 3698: 'dolar', 4189: 'selic'}


def gerar_curso(n=1000, seed=42):
    np.random.seed(seed)
    juros = np.random.uniform(0, 15, n)
    cambio = np.random.uniform(1, 5, n)
    producao = np.random.uniform(50, 200, n)
    X = pd.DataFrame({'taxa_juros': juros, 'taxa_cambio': cambio, 'producao_industrial': producao})
    ruido = pd.DataFrame({a: np.random.normal(0, s, n) for a, s in SIGMA_VERDADEIRO.items()})
    Y = X.to_numpy() @ B_VERDADEIRO.to_numpy() + ruido.to_numpy()
    return X, pd.DataFrame(Y, columns=ALVOS), ruido


def ols_multivariado(X, Y):
    """B = (X'X)^-1 X'Y com intercepto na primeira linha. Devolve (B, resíduos, covariância dos resíduos)."""
    X1 = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    Y = np.asarray(Y, float)
    B = np.linalg.solve(X1.T @ X1, X1.T @ Y)
    E = Y - X1 @ B
    S = E.T @ E / (len(Y) - X1.shape[1])
    return B, E, S


def previsao_condicional(media, cov, observados, valores):
    """Média condicional de uma normal multivariada: mu_1 + S_12 S_22^-1 (x_2 - mu_2).

    `observados` são os índices das variáveis conhecidas; devolve a média das outras
    e a covariância condicional S_11 - S_12 S_22^-1 S_21.
    """
    media = np.asarray(media, float)
    cov = np.asarray(cov, float)
    obs = np.asarray(observados)
    resto = np.setdiff1d(np.arange(len(media)), obs)
    S12 = cov[np.ix_(resto, obs)]
    S22 = cov[np.ix_(obs, obs)]
    valores = np.asarray(valores, float)
    V = np.atleast_2d(valores)  # uma linha por observação
    m = media[resto] + (V - media[obs]) @ np.linalg.solve(S22, S12.T)
    c = cov[np.ix_(resto, resto)] - S12 @ np.linalg.solve(S22, S12.T)
    return (m[0] if valores.ndim == 1 else m), c


def baixar_bcb(inicio='01/01/2003', fim='31/10/2026'):
    """Séries mensais do SGS do Banco Central, em nível."""
    colunas = {}
    for codigo, nome in SERIES_SGS.items():
        url = (f'https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados?formato=json'
               f'&dataInicial={inicio}&dataFinal={fim}')
        with urllib.request.urlopen(url, timeout=60) as r:
            d = pd.DataFrame(json.load(r))
        colunas[nome] = pd.Series(d.valor.astype(float).values, index=pd.to_datetime(d.data, dayfirst=True))
    df = pd.DataFrame(colunas)
    df.index.name = 'data'
    return df


def carregar_bcb():
    return pd.read_csv(DADOS / 'bcb_mensal.csv', index_col='data', parse_dates=True)


def variacoes(df):
    """IPCA já vem em % ao mês; IBC-Br e dólar viram variação % (log); Selic vira variação em p.p."""
    return pd.DataFrame({
        'ipca': df.ipca,
        'atividade': 100 * np.log(df.ibc_br).diff(),
        'cambio': 100 * np.log(df.dolar).diff(),
        'selic': df.selic.diff(),
    }).dropna()


def defasagens(M, p):
    """Linha t tem [M[t-1], ..., M[t-p]]; serve para prever M[p:]."""
    M = np.asarray(M, float)
    return np.hstack([M[p - l - 1:len(M) - l - 1] for l in range(p)])


def ultima_linha(M, p):
    M = np.asarray(M, float)
    return np.hstack([M[-l - 1] for l in range(p)])[None]


def janela_expansiva(D, alvos, modelo, inicio):
    """Para cada mês t a partir de `inicio`, ajusta com D[:t] e prevê t.

    `modelo(treino, t)` devolve um vetor com a previsão de cada alvo.
    """
    t0 = D.index.get_loc(pd.Timestamp(inicio))
    prev = [np.asarray(modelo(D.iloc[:t], t), float) for t in range(t0, len(D))]
    return pd.DataFrame(prev, index=D.index[t0:], columns=alvos)


def diebold_mariano(e1, e2, h=1):
    """Teste de Diebold e Mariano (1995) com perda quadrática.

    d = e1² - e2²; estatística positiva quer dizer que o modelo 2 erra menos.
    Variância de longo prazo com h - 1 autocovariâncias.
    """
    d = np.asarray(e1, float) ** 2 - np.asarray(e2, float) ** 2
    n = len(d)
    dc = d - d.mean()
    v = dc @ dc / n
    for k in range(1, h):
        v += 2 * (dc[k:] @ dc[:-k]) / n
    estat = d.mean() / np.sqrt(v / n)
    return estat, 2 * stats.norm.sf(abs(estat))
