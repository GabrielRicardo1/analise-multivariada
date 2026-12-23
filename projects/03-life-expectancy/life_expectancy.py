"""Data, cleaning and model pieces for project 3.

The data is the WHO life expectancy dataset (193 countries, 2000 to 2015)
that the mathematics and statistics course had already used in project 6.
This module holds the loading with the course's column names, the course
material's cleaning (for comparison) and mine.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import FunctionTransformer

DATA = Path(__file__).parent / 'data'

# name in the file (with the original spaces) -> name used in the course
COLUMNS = {
    'Country': 'country', 'Life expectancy ': 'life_expectancy', 'Year': 'year', 'Status': 'status',
    'Adult Mortality': 'adult_mortality', 'infant deaths': 'inf_death', 'Alcohol': 'alcohol',
    'Hepatitis B': 'hepatitisB', 'Measles ': 'measles', ' BMI ': 'bmi', 'Polio': 'polio',
    'Diphtheria ': 'diphtheria', ' HIV/AIDS': 'hiv', 'GDP': 'gdp', 'Total expenditure': 'total_expenditure',
    ' thinness  1-19 years': 'thinness_till19', ' thinness 5-9 years': 'thinness_till9',
    'Schooling': 'school', ' Population': 'population',
}

# the six variables the course takes to the model, in the order of new_data.csv
COURSE_FEATURES = ['hiv', 'adult_mortality', 'school', 'thinness_till19', 'lifestyle', 'diphtheria']

# columns where a dropped digit shows up (see off_scale)
SCALE_COLUMNS = ['adult_mortality', 'bmi', 'diphtheria', 'polio', 'hepatitisB',
                 'thinness_till19', 'thinness_till9', 'school']

# descriptions stay in Portuguese: the notebook displays them as a table
DATA_DICTIONARY = {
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


def load_raw():
    return pd.read_csv(DATA / 'life_expectancy.csv')


def load():
    """The data with the 19 columns the course uses, already renamed."""
    raw = load_raw()
    return raw[list(COLUMNS)].rename(columns=COLUMNS)


def iqr_filter(df, columns, k=1.5):
    """True for rows with no value outside [Q1 - k*IQR, Q3 + k*IQR] in any of
    the columns. A missing value does not count as an outlier, as in the
    course material."""
    q1, q3 = df[columns].quantile(0.25), df[columns].quantile(0.75)
    iqr = q3 - q1
    outside = (df[columns] < q1 - k * iqr) | (df[columns] > q3 + k * iqr)
    return ~outside.any(axis=1)


def prepare_like_course(df):
    """The course material's cleaning, step by step: cuts outliers by IQR in
    six columns, fills missing values with the median (of the whole data),
    drops whatever is still missing and creates lifestyle."""
    columns = ['population', 'hepatitisB', 'gdp', 'total_expenditure', 'alcohol', 'school']
    d = df[iqr_filter(df, columns)].copy()
    for c in columns:
        d[c] = d[c].fillna(d[c].median())
    d = d.dropna()
    d['lifestyle'] = d['bmi'] * d['alcohol']
    return d


def off_scale(df, column, group='country', factor=5):
    """True for values more than `factor` times above or below the country's
    own median. Same criterion as in project 6: it catches the dropped digit
    (Brazil's adult mortality goes from 172 to 17 and back to 163)."""
    ratio = df[column] / df.groupby(group)[column].transform('median')
    return (ratio > factor) | (ratio < 1 / factor)


def clean(df):
    """Replaces recording errors with missing values, without deleting rows:
    values off the country's scale, the alcohol of 0.01 and zero schooling.
    Rows without the target are dropped. Returns the clean data and how many
    values changed per column."""
    d = df.dropna(subset=['life_expectancy']).reset_index(drop=True).copy()
    replaced = {}
    for c in SCALE_COLUMNS:
        m = off_scale(d, c)
        replaced[c] = int(m.sum())
        d.loc[m, c] = np.nan
    m = d['alcohol'] <= 0.01
    replaced['alcohol'] = int(m.sum())
    d.loc[m, 'alcohol'] = np.nan
    m = d['school'] == 0
    replaced['school'] += int(m.sum())
    d.loc[m, 'school'] = np.nan
    d['lifestyle'] = d['bmi'] * d['alcohol']
    # the Series name stays in Portuguese because the notebook displays it
    return d, pd.Series(replaced, name='valores trocados por ausente')


def split_by_country(df, test=0.2, seed=0, group='country'):
    """Train and test indices with each country entirely on one side."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test, random_state=seed)
    tr, te = next(gss.split(df, groups=df[group]))
    return df.index[tr], df.index[te]


def metrics(y, p):
    return {'rmse': float(np.sqrt(mean_squared_error(y, p))),
            'mae': float(mean_absolute_error(y, p)),
            'r2': float(r2_score(y, p))}


def vif(df):
    """1 / (1 - R²) of the regression of each column on all the others."""
    X = np.c_[np.ones(len(df)), df.to_numpy(float)]
    out = {}
    for j, c in enumerate(df.columns, start=1):
        others = np.delete(X, j, axis=1)
        coef = np.linalg.lstsq(others, X[:, j], rcond=None)[0]
        resid = X[:, j] - others @ coef
        out[c] = 1 / (resid.var() / X[:, j].var())
    return pd.Series(out)


def log_hiv():
    """Pipeline step that replaces hiv with log(hiv) and leaves the rest as is.
    Takes the columns of new_data.csv the way they come."""
    return ColumnTransformer([('log', FunctionTransformer(np.log, feature_names_out='one-to-one'), ['hiv'])],
                             remainder='passthrough', verbose_feature_names_out=False)


class CorrelationSelector(BaseEstimator, TransformerMixin):
    """The course's first filter as a pipeline step: keeps the columns whose
    correlation with the target is at least `threshold` in absolute value.
    Computed only with what reaches fit, that is, only with the training part
    of each fold."""

    def __init__(self, threshold=0.3):
        self.threshold = threshold

    def fit(self, X, y):
        X = pd.DataFrame(X)
        r = X.apply(lambda col: pd.Series(col).corr(pd.Series(np.asarray(y), index=X.index)))
        self.columns_ = list(r.index[r.abs() >= self.threshold])
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.columns_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_, dtype=object)


def out_of_domain(new, train, q=(0.01, 0.99)):
    """For each new value, where it falls in the training distribution
    (percentile) and whether it lies outside the range between the q
    quantiles. The column labels stay in Portuguese because the notebook
    displays the table."""
    rows = []
    for c in new.columns:
        ref = train[c].dropna()
        lo, hi = ref.quantile(q[0]), ref.quantile(q[1])
        for i, v in new[c].items():
            rows.append({'linha': i, 'variavel': c, 'valor': v,
                         'percentil': float((ref < v).mean() * 100),
                         'faixa_treino': f'{lo:.3g} a {hi:.3g}', 'fora': bool(v < lo or v > hi)})
    return pd.DataFrame(rows)
