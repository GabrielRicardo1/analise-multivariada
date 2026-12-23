"""Loading, cleaning and features for the project 1 customer base.

The data is the marketing campaign base of a food retailer (2,237 customers,
signed up from July 2012 to June 2014), translated in the course.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / 'data'
SPENDING = ['Gasto_Vinhos', 'Gasto_Frutas', 'Gasto_Carnes', 'Gasto_Peixes', 'Gasto_Doces', 'Gasto_Outros']
CHANNELS = ['Num_Compras_Web', 'Num_Compras_Catalogo', 'Num_Compras_Loja']
CAMPAIGNS = [f'Aceitou_Campanha_{i}' for i in range(1, 7)]
EDUCATION = ['Ensino Fundamental', 'Ensino Médio', 'Graduação', 'Mestrado', 'PhD']


def load_raw():
    df = pd.read_csv(DATA / 'customers.csv')
    df.columns = df.columns.str.strip()
    return df


def parse_income(text):
    """'$55,375.00 ' -> 55375.0; blanks stay blank."""
    return pd.to_numeric(text.str.replace(r'[$,\s]', '', regex=True), errors='raise')


def fix_dates(text):
    """The signup column mixes two formats. Most dates are month/day/year
    ('10/17/13'). The other 916 look like ISO ('2010-12-13'), but they are the
    same month/day/year read as year/month/day: '2010-12-13' is October 12,
    2013. Read that way, they fall in the same range as the rest."""
    text = text.str.strip()
    iso = text.str.match(r'^\d{4}-\d{2}-\d{2}$')
    dates = pd.Series(pd.NaT, index=text.index, dtype='datetime64[ns]')
    dates[~iso] = pd.to_datetime(text[~iso], format='%m/%d/%y')
    parts = text[iso].str.split('-', expand=True).astype(int)
    dates[iso] = pd.to_datetime(dict(year=2000 + parts[2], month=parts[0] - 2000, day=parts[1]))
    return dates


def iqr_bounds(series, k=1.5):
    q1, q3 = series.quantile([0.25, 0.75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def outside_bounds(series, k=1.5):
    """Flags outliers without flagging missing values. The course filter,
    `(x >= low) & (x <= high)`, gives False for NaN and drops the missing
    values along with the outliers."""
    low, high = iqr_bounds(series, k)
    return series.notna() & ((series < low) | (series > high))


def clean(df):
    df = df.copy()
    df['Renda'] = parse_income(df['Renda'])
    df['Data_Cadastro_Cliente'] = fix_dates(df['Data_Cadastro_Cliente'])
    df['Educacao'] = pd.Categorical(df['Educacao'], categories=EDUCATION, ordered=True)
    return df


def add_features(df):
    """Age and tenure measured at the date of the last signup (June 2014),
    not in the year the notebook runs."""
    df = df.copy()
    reference = df['Data_Cadastro_Cliente'].max()
    df['Idade'] = reference.year - df['Ano_Nascimento']
    df['Dias_Como_Cliente'] = (reference - df['Data_Cadastro_Cliente']).dt.days
    df['Gasto_Total'] = df[SPENDING].sum(axis=1)
    df['Total_Compras'] = df[CHANNELS].sum(axis=1)
    df['Filhos'] = df['Criancas_Em_Casa'] + df['Adolescentes_Em_Casa']
    df['Campanhas_Aceitas'] = df[CAMPAIGNS].sum(axis=1)
    df['Aceitou'] = (df['Campanhas_Aceitas'] > 0).astype(int)
    return df


def duplicates(df):
    """Repeated customers with different IDs: everything equal except the ID."""
    return df.drop(columns='ID').duplicated(keep='first')
