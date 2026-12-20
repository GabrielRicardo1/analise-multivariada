import numpy as np
import pandas as pd
import pytest

import clientes as cl


def test_renda():
    s = pd.Series(['$55,375.00 ', '$1,730.00', np.nan])
    r = cl.converter_renda(s)
    assert r.iloc[0] == 55375.0 and r.iloc[1] == 1730.0 and np.isnan(r.iloc[2])


def test_datas_iso_sao_mes_dia_ano():
    s = pd.Series(['10/17/13', '2010-12-13', '2006-01-14'])
    d = cl.corrigir_datas(s)
    assert list(d.dt.strftime('%Y-%m-%d')) == ['2013-10-17', '2013-10-12', '2014-06-01']


def test_datas_da_base_ficam_no_mesmo_intervalo():
    d = cl.corrigir_datas(cl.carregar_bruto()['Data_Cadastro_Cliente'])
    assert d.notna().all()
    assert d.min() == pd.Timestamp('2012-07-30') and d.max() == pd.Timestamp('2014-06-29')


def test_outlier_nao_descarta_ausentes():
    s = pd.Series([10.0, 11, 12, 13, 14, np.nan, 1000])
    marca = cl.fora_dos_limites(s)
    assert marca.tolist() == [False] * 6 + [True]
    inf, sup = cl.limites_iqr(s)
    filtro_do_curso = (s >= inf) & (s <= sup)
    assert filtro_do_curso.sum() == 5  # o NaN some junto com o outlier


def test_atributos():
    df = cl.criar_atributos(cl.limpar(cl.carregar_bruto()))
    assert df['Dias_Como_Cliente'].between(0, 700).all()
    assert (df['Gasto_Total'] == df[cl.GASTOS].sum(axis=1)).all()
    assert df['Aceitou'].mean() == pytest.approx((df[cl.CAMPANHAS].sum(axis=1) > 0).mean())
    assert df['Idade'].min() >= 18
