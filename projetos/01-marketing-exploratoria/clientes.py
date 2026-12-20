"""Leitura, limpeza e atributos da base de clientes do projeto 1.

A base é a de campanhas de marketing de um varejo de alimentos (2.237
clientes, cadastrados de julho de 2012 a junho de 2014), traduzida no curso.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DADOS = Path(__file__).parent / 'dados'
GASTOS = ['Gasto_Vinhos', 'Gasto_Frutas', 'Gasto_Carnes', 'Gasto_Peixes', 'Gasto_Doces', 'Gasto_Outros']
CANAIS = ['Num_Compras_Web', 'Num_Compras_Catalogo', 'Num_Compras_Loja']
CAMPANHAS = [f'Aceitou_Campanha_{i}' for i in range(1, 7)]
ESCOLARIDADE = ['Ensino Fundamental', 'Ensino Médio', 'Graduação', 'Mestrado', 'PhD']


def carregar_bruto():
    df = pd.read_csv(DADOS / 'clientes.csv')
    df.columns = df.columns.str.strip()
    return df


def converter_renda(texto):
    """'$55,375.00 ' -> 55375.0; vazio continua vazio."""
    return pd.to_numeric(texto.str.replace(r'[$,\s]', '', regex=True), errors='raise')


def corrigir_datas(texto):
    """A coluna de cadastro mistura dois formatos. A maioria está em
    mês/dia/ano ('10/17/13'). As outras 916 parecem ISO ('2010-12-13'), mas
    são o mesmo mês/dia/ano lido como ano/mês/dia: '2010-12-13' é 12 de
    outubro de 2013. Lidas assim, caem no mesmo intervalo das demais."""
    texto = texto.str.strip()
    iso = texto.str.match(r'^\d{4}-\d{2}-\d{2}$')
    datas = pd.Series(pd.NaT, index=texto.index, dtype='datetime64[ns]')
    datas[~iso] = pd.to_datetime(texto[~iso], format='%m/%d/%y')
    partes = texto[iso].str.split('-', expand=True).astype(int)
    datas[iso] = pd.to_datetime(dict(year=2000 + partes[2], month=partes[0] - 2000, day=partes[1]))
    return datas


def limites_iqr(serie, k=1.5):
    q1, q3 = serie.quantile([0.25, 0.75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def fora_dos_limites(serie, k=1.5):
    """Marca outliers sem marcar os ausentes. O filtro do curso,
    `(x >= inf) & (x <= sup)`, dá False para NaN e descarta os ausentes junto."""
    inf, sup = limites_iqr(serie, k)
    return serie.notna() & ((serie < inf) | (serie > sup))


def limpar(df):
    df = df.copy()
    df['Renda'] = converter_renda(df['Renda'])
    df['Data_Cadastro_Cliente'] = corrigir_datas(df['Data_Cadastro_Cliente'])
    df['Educacao'] = pd.Categorical(df['Educacao'], categories=ESCOLARIDADE, ordered=True)
    return df


def criar_atributos(df):
    """Idade e tempo de casa medidos na data do último cadastro (junho de
    2014), e não no ano em que o notebook roda."""
    df = df.copy()
    referencia = df['Data_Cadastro_Cliente'].max()
    df['Idade'] = referencia.year - df['Ano_Nascimento']
    df['Dias_Como_Cliente'] = (referencia - df['Data_Cadastro_Cliente']).dt.days
    df['Gasto_Total'] = df[GASTOS].sum(axis=1)
    df['Total_Compras'] = df[CANAIS].sum(axis=1)
    df['Filhos'] = df['Criancas_Em_Casa'] + df['Adolescentes_Em_Casa']
    df['Campanhas_Aceitas'] = df[CAMPANHAS].sum(axis=1)
    df['Aceitou'] = (df['Campanhas_Aceitas'] > 0).astype(int)
    return df


def duplicados(df):
    """Clientes repetidos com IDs diferentes: tudo igual menos o ID."""
    return df.drop(columns='ID').duplicated(keep='first')
