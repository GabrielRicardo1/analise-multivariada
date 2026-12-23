"""Data and functions for project 8: regression with several targets.

Part 1: the course's simulated dataset, generated with the same seed and the
same order of draws, so the true coefficients and noise are known.
Part 2: monthly Banco Central series (SGS) and one-step-ahead forecasts with
an expanding window.
"""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA = Path(__file__).parent / 'data'
FEATURES = ['taxa_juros', 'taxa_cambio', 'producao_industrial']
TARGETS = ['pib', 'inflacao', 'taxa_desemprego']

# coefficients and noise standard deviations the course used to generate the targets
TRUE_B = pd.DataFrame([[2, 0.5, -0.1], [3, 2, 0.3], [0.5, 0.2, 0.4]], index=FEATURES, columns=TARGETS)
TRUE_SIGMA = pd.Series([5.0, 2.0, 1.0], index=TARGETS)

SGS_SERIES = {433: 'ipca', 24364: 'ibc_br', 3698: 'dolar', 4189: 'selic'}


def generate_course_data(n=1000, seed=42):
    np.random.seed(seed)
    rates = np.random.uniform(0, 15, n)
    fx = np.random.uniform(1, 5, n)
    production = np.random.uniform(50, 200, n)
    X = pd.DataFrame({'taxa_juros': rates, 'taxa_cambio': fx, 'producao_industrial': production})
    noise = pd.DataFrame({a: np.random.normal(0, s, n) for a, s in TRUE_SIGMA.items()})
    Y = X.to_numpy() @ TRUE_B.to_numpy() + noise.to_numpy()
    return X, pd.DataFrame(Y, columns=TARGETS), noise


def multivariate_ols(X, Y):
    """B = (X'X)^-1 X'Y with the intercept in the first row. Returns (B, residuals, residual covariance)."""
    X1 = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    Y = np.asarray(Y, float)
    B = np.linalg.solve(X1.T @ X1, X1.T @ Y)
    E = Y - X1 @ B
    S = E.T @ E / (len(Y) - X1.shape[1])
    return B, E, S


def conditional_mean(mean, cov, observed, values):
    """Conditional mean of a multivariate normal: mu_1 + S_12 S_22^-1 (x_2 - mu_2).

    `observed` holds the indices of the known variables; returns the mean of the
    others and the conditional covariance S_11 - S_12 S_22^-1 S_21.
    """
    mean = np.asarray(mean, float)
    cov = np.asarray(cov, float)
    obs = np.asarray(observed)
    rest = np.setdiff1d(np.arange(len(mean)), obs)
    S12 = cov[np.ix_(rest, obs)]
    S22 = cov[np.ix_(obs, obs)]
    values = np.asarray(values, float)
    V = np.atleast_2d(values)  # one row per observation
    m = mean[rest] + (V - mean[obs]) @ np.linalg.solve(S22, S12.T)
    c = cov[np.ix_(rest, rest)] - S12 @ np.linalg.solve(S22, S12.T)
    return (m[0] if values.ndim == 1 else m), c


def download_bcb(start='01/01/2003', end='31/10/2026'):
    """Monthly series from the Banco Central SGS, in levels."""
    columns = {}
    for code, name in SGS_SERIES.items():
        url = (f'https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?formato=json'
               f'&dataInicial={start}&dataFinal={end}')
        with urllib.request.urlopen(url, timeout=60) as r:
            d = pd.DataFrame(json.load(r))
        columns[name] = pd.Series(d.valor.astype(float).values, index=pd.to_datetime(d.data, dayfirst=True))
    df = pd.DataFrame(columns)
    df.index.name = 'data'
    return df


def load_bcb():
    return pd.read_csv(DATA / 'bcb_monthly.csv', index_col='data', parse_dates=True)


def changes(df):
    """IPCA already comes in % per month; IBC-Br and the dollar become % changes (log); Selic becomes a change in p.p."""
    return pd.DataFrame({
        'ipca': df.ipca,
        'atividade': 100 * np.log(df.ibc_br).diff(),
        'cambio': 100 * np.log(df.dolar).diff(),
        'selic': df.selic.diff(),
    }).dropna()


def lags(M, p):
    """Row t holds [M[t-1], ..., M[t-p]]; used to predict M[p:]."""
    M = np.asarray(M, float)
    return np.hstack([M[p - l - 1:len(M) - l - 1] for l in range(p)])


def last_row(M, p):
    M = np.asarray(M, float)
    return np.hstack([M[-l - 1] for l in range(p)])[None]


def expanding_window(D, targets, model, start):
    """For each month t from `start` on, fits on D[:t] and predicts t.

    `model(train, t)` returns a vector with the forecast for each target.
    """
    t0 = D.index.get_loc(pd.Timestamp(start))
    forecasts = [np.asarray(model(D.iloc[:t], t), float) for t in range(t0, len(D))]
    return pd.DataFrame(forecasts, index=D.index[t0:], columns=targets)


def diebold_mariano(e1, e2, h=1):
    """Diebold and Mariano (1995) test with squared loss.

    d = e1² - e2²; a positive statistic means model 2 has the smaller error.
    Long-run variance with h - 1 autocovariances.
    """
    d = np.asarray(e1, float) ** 2 - np.asarray(e2, float) ** 2
    n = len(d)
    dc = d - d.mean()
    v = dc @ dc / n
    for k in range(1, h):
        v += 2 * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / np.sqrt(v / n)
    return stat, 2 * stats.norm.sf(abs(stat))
