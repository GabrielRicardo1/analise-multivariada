"""Testes multivariados escritos com NumPy: Hotelling T², MANOVA, MANCOVA,
LDA, M de Box e os testes de normalidade de Mardia.

Todos os testes de médias saem do mesmo lugar. Ajusto dois modelos lineares
para as várias respostas de uma vez, o completo e o reduzido (sem o termo que
quero testar), e comparo as matrizes de somas de quadrados e produtos cruzados
dos resíduos:

    E = resíduos do completo     H = resíduos do reduzido - E

Os autovalores de E⁻¹H resumem quanto o termo testado explica em cada direção
do espaço das respostas, e as quatro estatísticas (Wilks, Pillai,
Hotelling-Lawley e Roy) são funções diferentes desses autovalores.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def sscp_residual(Y, X):
    """Matriz de somas de quadrados e produtos cruzados dos resíduos de Y ~ X."""
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    R = Y - X @ coef
    return R.T @ R


@dataclass
class TesteMultivariado:
    autovalores: np.ndarray   # de E⁻¹H, em ordem decrescente
    p: int                    # número de respostas
    q: int                    # graus de liberdade da hipótese
    v: int                    # graus de liberdade do erro

    @property
    def wilks(self):
        return float(np.prod(1 / (1 + self.autovalores)))

    @property
    def pillai(self):
        return float(np.sum(self.autovalores / (1 + self.autovalores)))

    @property
    def hotelling_lawley(self):
        return float(np.sum(self.autovalores))

    @property
    def roy(self):
        return float(self.autovalores[0])

    def tabela(self):
        """As quatro estatísticas com a aproximação F de cada uma, nas mesmas
        fórmulas do statsmodels (Rao para Wilks; Roy é um limite superior)."""
        p, q, v = self.p, self.q, self.v
        s = min(p, q)
        m = (abs(p - q) - 1) / 2
        n = (v - p - 1) / 2
        linhas = {}

        lam = self.wilks
        r = v - (p - q + 1) / 2
        u = (p * q - 2) / 4
        t = np.sqrt((p**2 * q**2 - 4) / (p**2 + q**2 - 5)) if p**2 + q**2 - 5 > 0 else 1.0
        df1, df2 = p * q, r * t - 2 * u
        F = (1 - lam ** (1 / t)) / lam ** (1 / t) * df2 / df1
        linhas['Wilks'] = (lam, F, df1, df2)

        V = self.pillai
        df1, df2 = s * (2 * m + s + 1), s * (2 * n + s + 1)
        F = df2 / df1 * V / (s - V)
        linhas['Pillai'] = (V, F, df1, df2)

        U = self.hotelling_lawley
        if n > 0:
            b = (p + 2 * n) * (q + 2 * n) / (2 * (2 * n + 1) * (n - 1))
            df1 = p * q
            df2 = 4 + (p * q + 2) / (b - 1)
            c = (df2 - 2) / (2 * n)
            F = df2 / df1 * U / c
        else:
            df1, df2 = s * (2 * m + s + 1), s * (s * n + 1)
            F = df2 / df1 / s * U
        linhas['Hotelling-Lawley'] = (U, F, df1, df2)

        theta = self.roy
        k = max(p, q)
        df1, df2 = k, v - k + q
        linhas['Roy'] = (theta, df2 / df1 * theta, df1, df2)

        tab = pd.DataFrame(linhas, index=['valor', 'F', 'gl num', 'gl den']).T
        tab['p-valor'] = stats.f.sf(tab['F'], tab['gl num'], tab['gl den'])
        return tab


def teste_linear(Y, X_completo, X_reduzido):
    """Teste do termo que está em X_completo e não está em X_reduzido."""
    Y = np.asarray(Y, float)
    E = sscp_residual(Y, X_completo)
    H = sscp_residual(Y, X_reduzido) - E
    q = np.linalg.matrix_rank(X_completo) - np.linalg.matrix_rank(X_reduzido)
    v = len(Y) - np.linalg.matrix_rank(X_completo)
    autovalores = np.linalg.eigvals(np.linalg.solve(E, H)).real
    autovalores = np.sort(np.clip(autovalores, 0, None))[::-1][: min(Y.shape[1], q)]
    return TesteMultivariado(autovalores, Y.shape[1], q, v)


def dummies(grupos):
    """Colunas 0/1 para cada grupo menos o primeiro (que vira a referência)."""
    g = pd.Categorical(grupos)
    return (g.codes[:, None] == np.arange(1, len(g.categories))).astype(float)


def manova(Y, grupos, covariaveis=None):
    """MANOVA de um fator. Com covariáveis, vira MANCOVA: o efeito dos
    grupos é medido depois de descontar o que as covariáveis explicam."""
    Y = np.asarray(Y, float)
    base = np.ones((len(Y), 1))
    if covariaveis is not None:
        base = np.column_stack([base, np.asarray(covariaveis, float)])
    return teste_linear(Y, np.column_stack([base, dummies(grupos)]), base)


def hotelling_t2(x, y):
    """T² de Hotelling para duas amostras independentes, com covariância
    agrupada. Devolve T², F, graus de liberdade e p-valor."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2, p = len(x), len(y), x.shape[1]
    S = ((n1 - 1) * np.atleast_2d(np.cov(x.T)) + (n2 - 1) * np.atleast_2d(np.cov(y.T))) / (n1 + n2 - 2)
    d = x.mean(0) - y.mean(0)
    t2 = n1 * n2 / (n1 + n2) * d @ np.linalg.solve(S, d)
    df1, df2 = p, n1 + n2 - p - 1
    F = t2 * df2 / ((n1 + n2 - 2) * p)
    return {'T2': t2, 'F': F, 'gl': (df1, df2), 'p': stats.f.sf(F, df1, df2)}


def manova_permutacao(Y, grupos, n_perm=2000, seed=0):
    """p-valor do traço de Pillai por permutação dos rótulos. Não depende de
    normalidade, só de as observações serem trocáveis sob H0."""
    rng = np.random.default_rng(seed)
    grupos = np.asarray(grupos)
    obs = manova(Y, grupos).pillai
    perm = np.array([manova(Y, rng.permutation(grupos)).pillai for _ in range(n_perm)])
    return obs, (1 + np.sum(perm >= obs)) / (n_perm + 1)


def box_m(Y, grupos):
    """M de Box para igualdade das matrizes de covariância, com a
    aproximação qui-quadrado. É sensível à falta de normalidade: com caudas
    gordas rejeita mesmo com covariâncias iguais."""
    Y, grupos = np.asarray(Y, float), np.asarray(grupos)
    rotulos = pd.unique(grupos)
    k, p, N = len(rotulos), Y.shape[1], len(Y)
    ns = np.array([np.sum(grupos == g) for g in rotulos])
    covs = [np.cov(Y[grupos == g].T) for g in rotulos]
    Sp = sum((n - 1) * S for n, S in zip(ns, covs)) / (N - k)
    M = (N - k) * np.linalg.slogdet(Sp)[1] - sum(
        (n - 1) * np.linalg.slogdet(S)[1] for n, S in zip(ns, covs))
    c = (np.sum(1 / (ns - 1)) - 1 / (N - k)) * (2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (k - 1))
    gl = p * (p + 1) * (k - 1) / 2
    qui2 = M * (1 - c)
    return {'M': M, 'qui2': qui2, 'gl': gl, 'p': stats.chi2.sf(qui2, gl)}


def mardia(X):
    """Assimetria e curtose multivariadas de Mardia (1970) e seus p-valores.
    Sob normalidade, a curtose b2 fica perto de p(p+2)."""
    X = np.asarray(X, float)
    n, p = X.shape
    Z = X - X.mean(0)
    S = Z.T @ Z / n
    D = Z @ np.linalg.solve(S, Z.T)
    b1 = np.sum(D**3) / n**2
    b2 = np.mean(np.diag(D) ** 2)
    gl = p * (p + 1) * (p + 2) / 6
    z = (b2 - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    return {'assimetria': b1, 'p_assimetria': stats.chi2.sf(n * b1 / 6, gl),
            'curtose': b2, 'curtose_esperada': p * (p + 2), 'p_curtose': 2 * stats.norm.sf(abs(z))}


def lda(X, y):
    """Direções discriminantes pelos autovetores de W⁻¹B, onde W é a
    dispersão dentro dos grupos e B a dispersão entre eles. Os autovalores são
    os mesmos de E⁻¹H na MANOVA."""
    X, y = np.asarray(X, float), np.asarray(y)
    media = X.mean(0)
    W = np.zeros((X.shape[1],) * 2)
    B = np.zeros_like(W)
    for g in pd.unique(y):
        Xg = X[y == g]
        Zg = Xg - Xg.mean(0)
        W += Zg.T @ Zg
        d = (Xg.mean(0) - media)[:, None]
        B += len(Xg) * d @ d.T
    autovalores, vetores = np.linalg.eig(np.linalg.solve(W, B))
    ordem = np.argsort(autovalores.real)[::-1][: min(X.shape[1], len(pd.unique(y)) - 1)]
    return autovalores.real[ordem], vetores.real[:, ordem]
