"""Análise fatorial do projeto 5, escrita com NumPy.

Testes de adequação (Bartlett e KMO), extração por eixos principais iterada,
rotação varimax, escores pelo método da regressão e análise paralela de Horn.
Os resultados são conferidos contra o factor_analyzer em test_fatorial.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, special, stats

DADOS = Path(__file__).parent / 'dados'
VARIAVEIS = ['frequencia_compras', 'valor_medio', 'categoria_mais_comprada', 'tempo_loja', 'uso_app']
UNICIDADE_MINIMA = 0.005  # mesmo limite do factor_analyzer


def carregar():
    return pd.read_csv(DADOS / 'compras.csv')


def factor_analyzer_compativel():
    """O factor_analyzer 0.5.1 (a última versão) chama check_array com
    force_all_finite, argumento que o scikit-learn trocou por
    ensure_all_finite e depois removeu. Sem isso, FactorAnalyzer.fit quebra
    no scikit-learn atual. Troca o nome do argumento e devolve o módulo."""
    import factor_analyzer.factor_analyzer as modulo
    from sklearn.utils import check_array

    def check_array_novo(*args, force_all_finite=True, **kwargs):
        return check_array(*args, ensure_all_finite=force_all_finite, **kwargs)

    modulo.check_array = check_array_novo
    return modulo


def correlacao(X):
    return np.corrcoef(np.asarray(X, float), rowvar=False)


def bartlett(X):
    """Teste de esfericidade: H0 é a matriz de correlação ser a identidade.
    Devolve a estatística, os graus de liberdade, o p-valor e o log10 do
    p-valor, que continua legível quando o p-valor passa do piso do float."""
    X = np.asarray(X, float)
    n, p = X.shape
    _, logdet = np.linalg.slogdet(correlacao(X))
    qui2 = -(n - 1 - (2 * p + 5) / 6) * logdet
    gl = p * (p - 1) / 2
    log_p = log_sf_qui2(qui2, gl)
    return qui2, gl, np.exp(log_p), log_p / np.log(10)


def log_sf_qui2(x, gl):
    """Log natural do p-valor de um qui-quadrado. O scipy devolve -inf quando
    o p-valor fica abaixo de ~1e-308; aí uso a forma integral da gama
    incompleta superior com u = x/2 + v:
    Γ(s, x/2) = e^(-x/2) ∫ (x/2 + v)^(s-1) e^(-v) dv, de 0 a infinito."""
    log_p = stats.chi2.logsf(x, gl)
    if np.isfinite(log_p):
        return log_p
    s, a = gl / 2, x / 2
    integral, _ = integrate.quad(lambda v: np.exp((s - 1) * np.log1p(v / a) - v), 0, np.inf)
    return -a + (s - 1) * np.log(a) + np.log(integral) - special.gammaln(s)


def correlacao_parcial(R):
    inv = np.linalg.inv(R)
    d = np.sqrt(np.diag(inv))
    P = -inv / np.outer(d, d)
    np.fill_diagonal(P, 1)
    return P


def kmo(X):
    """KMO por variável e global: compara as correlações com as correlações
    parciais. Perto de 1, o que as variáveis têm em comum é compartilhado por
    todas, e não por pares."""
    R = correlacao(X)
    P = correlacao_parcial(R)
    fora = ~np.eye(len(R), dtype=bool)
    r2 = np.where(fora, R**2, 0)
    p2 = np.where(fora, P**2, 0)
    por_variavel = r2.sum(0) / (r2.sum(0) + p2.sum(0))
    return por_variavel, r2.sum() / (r2.sum() + p2.sum())


def eixos_principais(R, n_fatores, tol=1e-10, max_iter=100_000):
    """Fatoração por eixos principais iterada. Começa com as correlações
    múltiplas ao quadrado na diagonal e repete a decomposição até as
    comunalidades pararem de mudar. Converge para a mesma solução do minres
    do factor_analyzer (mínimos quadrados nos resíduos fora da diagonal).
    A comunalidade fica limitada a 1 - UNICIDADE_MINIMA: quando ela encosta
    nesse teto, o modelo pede uma variância única negativa (caso Heywood).
    Devolve as cargas e o número de iterações."""
    R = np.asarray(R, float)
    h2 = 1 - 1 / np.diag(np.linalg.inv(R))
    for iteracao in range(1, max_iter + 1):
        Rr = R.copy()
        np.fill_diagonal(Rr, h2)
        autovalores, autovetores = np.linalg.eigh(Rr)
        ordem = np.argsort(autovalores)[::-1][:n_fatores]
        L = autovetores[:, ordem] * np.sqrt(np.clip(autovalores[ordem], 0, None))
        novo = np.minimum((L**2).sum(1), 1 - UNICIDADE_MINIMA)
        if np.abs(novo - h2).max() < tol:
            h2 = novo
            break
        h2 = novo
    L = L * np.sign(L.sum(0))  # sinal é arbitrário: deixa a soma das cargas positiva
    return L, iteracao


def varimax(L, tol=1e-8, max_iter=500):
    """Rotação varimax com normalização de Kaiser. Devolve as cargas rodadas
    e a matriz de rotação."""
    L = np.asarray(L, float)
    p, k = L.shape
    if k < 2:
        return L.copy(), np.eye(k)
    h = np.sqrt((L**2).sum(1, keepdims=True))
    A = L / h
    T = np.eye(k)
    criterio = 0
    for _ in range(max_iter):
        B = A @ T
        u, s, vt = np.linalg.svd(A.T @ (B**3 - B * (B**2).sum(0) / p))
        T = u @ vt
        if s.sum() < criterio * (1 + tol):
            break
        criterio = s.sum()
    sinal = np.sign(((A @ T) * h).sum(0))
    return (A @ T) * h * sinal, T * sinal


def variancia_explicada(L):
    """Soma das cargas ao quadrado por fator, a proporção da variância total
    (com variáveis padronizadas, a variância total é o número de variáveis) e
    a acumulada."""
    soma = (np.asarray(L) ** 2).sum(0)
    proporcao = soma / len(L)
    return soma, proporcao, np.cumsum(proporcao)


def escores(X, L):
    """Escores pelo método da regressão (Thurstone): Z R^-1 L."""
    X = np.asarray(X, float)
    Z = (X - X.mean(0)) / X.std(0)
    return Z @ np.linalg.solve(correlacao(X), L)


def analise_paralela(X, n_sim=1000, percentil=95, seed=0):
    """Análise paralela de Horn: autovalores da correlação dos dados contra o
    percentil dos autovalores de dados normais independentes do mesmo tamanho.
    Ficam os fatores cujo autovalor passa do acaso."""
    X = np.asarray(X, float)
    n, p = X.shape
    rng = np.random.default_rng(seed)
    simulados = np.array([
        np.sort(np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((n, p)), rowvar=False)))[::-1]
        for _ in range(n_sim)
    ])
    reais = np.sort(np.linalg.eigvalsh(correlacao(X)))[::-1]
    limite = np.percentile(simulados, percentil, axis=0)
    n_fatores = int(np.argmin(reais > limite)) if not (reais > limite).all() else p
    return reais, limite, n_fatores


def eta2(y, grupos):
    """Fração da variância de y explicada pelos grupos (R² de uma ANOVA de um
    fator)."""
    y = pd.Series(np.asarray(y, float))
    g = pd.Series(np.asarray(grupos))
    medias = y.groupby(g).transform('mean')
    return ((medias - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()
