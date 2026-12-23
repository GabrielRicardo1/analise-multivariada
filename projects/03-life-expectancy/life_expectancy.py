"""Dados, limpeza e peças de modelo do projeto 3.

A base é a de expectativa de vida da OMS (193 países, 2000 a 2015) que o curso
de matemática e estatística já tinha usado no projeto 6. Aqui ficam a leitura
com os nomes do curso, a limpeza do material (para comparar) e a minha.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import FunctionTransformer

DADOS = Path(__file__).parent / 'dados'

# nome no arquivo (com os espaços originais) -> nome usado no curso
COLUNAS = {
    'Country': 'country', 'Life expectancy ': 'life_expectancy', 'Year': 'year', 'Status': 'status',
    'Adult Mortality': 'adult_mortality', 'infant deaths': 'inf_death', 'Alcohol': 'alcohol',
    'Hepatitis B': 'hepatitisB', 'Measles ': 'measles', ' BMI ': 'bmi', 'Polio': 'polio',
    'Diphtheria ': 'diphtheria', ' HIV/AIDS': 'hiv', 'GDP': 'gdp', 'Total expenditure': 'total_expenditure',
    ' thinness  1-19 years': 'thinness_till19', ' thinness 5-9 years': 'thinness_till9',
    'Schooling': 'school', ' Population': 'population',
}

# as seis variáveis que o curso leva para o modelo, na ordem do novos_dados.csv
VARIAVEIS_CURSO = ['hiv', 'adult_mortality', 'school', 'thinness_till19', 'lifestyle', 'diphtheria']

# colunas onde um dígito perdido aparece (ver fora_da_escala)
COLUNAS_ESCALA = ['adult_mortality', 'bmi', 'diphtheria', 'polio', 'hepatitisB',
                  'thinness_till19', 'thinness_till9', 'school']

DICIONARIO = {
    'country': 'País.',
    'life_expectancy': 'Expectativa de vida ao nascer, em anos. Variável alvo.',
    'year': 'Ano, de 2000 a 2015.',
    'status': "'Developed' ou 'Developing', classificação da própria base.",
    'adult_mortality': 'Probabilidade de morrer entre 15 e 60 anos, por mil adultos (ambos os sexos).',
    'inf_death': 'Mortes de menores de 1 ano. Contagem absoluta, não taxa: chega a 1.800.',
    'alcohol': 'Litros de álcool puro per capita (15 anos ou mais) por ano. Em 2014 há 87 países com 0,01, que é preenchimento, e 2015 está quase todo vazio.',
    'hepatitisB': 'Cobertura da vacina de hepatite B (3 doses) em crianças de 1 ano, em %.',
    'measles': 'Casos de sarampo notificados. Contagem absoluta, chega a 212.183.',
    'bmi': 'Chamado de IMC médio, mas 1.528 linhas passam de 40, o que não existe como média de uma população. Os valores se comportam como % de adultos com sobrepeso.',
    'polio': 'Cobertura da vacina de pólio (3 doses) em crianças de 1 ano, em %.',
    'diphtheria': 'Cobertura da DTP3 (difteria, tétano e coqueluche) em crianças de 1 ano, em %.',
    'hiv': 'Mortes por HIV/AIDS por mil nascidos vivos (0 a 4 anos). O piso é 0,1.',
    'gdp': 'PIB per capita em dólares, com erros de escala (ver projeto 6 de matemática e estatística).',
    'total_expenditure': 'Gasto do governo com saúde, em % do gasto total do governo.',
    'thinness_till19': 'Prevalência de magreza entre 10 e 19 anos, em %.',
    'thinness_till9': 'Prevalência de magreza entre 5 e 9 anos, em %.',
    'school': 'Anos de escolaridade (vai até 20,7). Há 28 zeros, que são ausência de dado.',
    'population': 'População, com erros de escala em 45% das linhas (projeto 6).',
    'lifestyle': 'Criada no curso: bmi vezes alcohol.',
}


def carregar_bruto():
    return pd.read_csv(DADOS / 'expectativa_vida.csv')


def carregar():
    """A base com as 19 colunas que o curso usa, já renomeadas."""
    bruto = carregar_bruto()
    return bruto[list(COLUNAS)].rename(columns=COLUNAS)


def filtro_iqr(df, colunas, k=1.5):
    """True nas linhas sem valor fora de [Q1 - k*IQR, Q3 + k*IQR] em nenhuma
    das colunas. Ausente não conta como outlier, como no material."""
    q1, q3 = df[colunas].quantile(0.25), df[colunas].quantile(0.75)
    iqr = q3 - q1
    fora = (df[colunas] < q1 - k * iqr) | (df[colunas] > q3 + k * iqr)
    return ~fora.any(axis=1)


def preparar_curso(df):
    """A limpeza do material, passo a passo: corta outliers pelo IQR em seis
    colunas, preenche ausentes com a mediana (da base inteira), descarta o
    que sobrou com ausente e cria o lifestyle."""
    colunas = ['population', 'hepatitisB', 'gdp', 'total_expenditure', 'alcohol', 'school']
    d = df[filtro_iqr(df, colunas)].copy()
    for c in colunas:
        d[c] = d[c].fillna(d[c].median())
    d = d.dropna()
    d['lifestyle'] = d['bmi'] * d['alcohol']
    return d


def fora_da_escala(df, coluna, grupo='country', fator=5):
    """True nos valores mais de `fator` vezes acima ou abaixo da mediana do
    próprio país. É o mesmo critério do projeto 6: pega o dígito perdido (a
    mortalidade adulta do Brasil vai de 172 para 17 e volta para 163)."""
    razao = df[coluna] / df.groupby(grupo)[coluna].transform('median')
    return (razao > fator) | (razao < 1 / fator)


def limpar(df):
    """Troca por ausente o que é erro de registro, sem apagar linha:
    valores fora da escala do país, o álcool de 0,01 e a escolaridade zero.
    Linhas sem o alvo saem. Devolve a base limpa e quantos valores mudaram
    por coluna."""
    d = df.dropna(subset=['life_expectancy']).reset_index(drop=True).copy()
    trocas = {}
    for c in COLUNAS_ESCALA:
        m = fora_da_escala(d, c)
        trocas[c] = int(m.sum())
        d.loc[m, c] = np.nan
    m = d['alcohol'] <= 0.01
    trocas['alcohol'] = int(m.sum())
    d.loc[m, 'alcohol'] = np.nan
    m = d['school'] == 0
    trocas['school'] += int(m.sum())
    d.loc[m, 'school'] = np.nan
    d['lifestyle'] = d['bmi'] * d['alcohol']
    return d, pd.Series(trocas, name='valores trocados por ausente')


def dividir_por_pais(df, teste=0.2, seed=0, grupo='country'):
    """Índices de treino e teste com cada país inteiro de um lado só."""
    gss = GroupShuffleSplit(n_splits=1, test_size=teste, random_state=seed)
    tr, te = next(gss.split(df, groups=df[grupo]))
    return df.index[tr], df.index[te]


def metricas(y, p):
    return {'rmse': float(np.sqrt(mean_squared_error(y, p))),
            'mae': float(mean_absolute_error(y, p)),
            'r2': float(r2_score(y, p))}


def vif(df):
    """1 / (1 - R²) da regressão de cada coluna em todas as outras."""
    X = np.c_[np.ones(len(df)), df.to_numpy(float)]
    saida = {}
    for j, c in enumerate(df.columns, start=1):
        outras = np.delete(X, j, axis=1)
        coef = np.linalg.lstsq(outras, X[:, j], rcond=None)[0]
        resid = X[:, j] - outras @ coef
        saida[c] = 1 / (resid.var() / X[:, j].var())
    return pd.Series(saida)


def log_hiv():
    """Etapa de pipeline que troca hiv por log(hiv) e deixa o resto igual.
    Recebe as colunas do novos_dados.csv do jeito que vêm."""
    return ColumnTransformer([('log', FunctionTransformer(np.log, feature_names_out='one-to-one'), ['hiv'])],
                             remainder='passthrough', verbose_feature_names_out=False)


class SelecaoPorCorrelacao(BaseEstimator, TransformerMixin):
    """O primeiro filtro do curso como etapa de pipeline: fica com as colunas
    cuja correlação com o alvo é pelo menos `limiar` em módulo. Calculada só
    com o que chega no fit, ou seja, só com o treino de cada dobra."""

    def __init__(self, limiar=0.3):
        self.limiar = limiar

    def fit(self, X, y):
        X = pd.DataFrame(X)
        r = X.apply(lambda col: pd.Series(col).corr(pd.Series(np.asarray(y), index=X.index)))
        self.colunas_ = list(r.index[r.abs() >= self.limiar])
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.colunas_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.colunas_, dtype=object)


def fora_do_dominio(novos, treino, q=(0.01, 0.99)):
    """Para cada valor novo, onde ele cai na distribuição do treino (percentil)
    e se fica fora da faixa entre os quantis q."""
    linhas = []
    for c in novos.columns:
        ref = treino[c].dropna()
        lo, hi = ref.quantile(q[0]), ref.quantile(q[1])
        for i, v in novos[c].items():
            linhas.append({'linha': i, 'variavel': c, 'valor': v,
                           'percentil': float((ref < v).mean() * 100),
                           'faixa_treino': f'{lo:.3g} a {hi:.3g}', 'fora': bool(v < lo or v > hi)})
    return pd.DataFrame(linhas)
