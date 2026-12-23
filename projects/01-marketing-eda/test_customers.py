import numpy as np
import pandas as pd
import pytest

import customers as cl


def test_income():
    s = pd.Series(['$55,375.00 ', '$1,730.00', np.nan])
    r = cl.parse_income(s)
    assert r.iloc[0] == 55375.0 and r.iloc[1] == 1730.0 and np.isnan(r.iloc[2])


def test_iso_dates_are_month_day_year():
    s = pd.Series(['10/17/13', '2010-12-13', '2006-01-14'])
    d = cl.fix_dates(s)
    assert list(d.dt.strftime('%Y-%m-%d')) == ['2013-10-17', '2013-10-12', '2014-06-01']


def test_dataset_dates_fall_in_the_same_range():
    d = cl.fix_dates(cl.load_raw()['Data_Cadastro_Cliente'])
    assert d.notna().all()
    assert d.min() == pd.Timestamp('2012-07-30') and d.max() == pd.Timestamp('2014-06-29')


def test_outlier_flag_keeps_missing_values():
    s = pd.Series([10.0, 11, 12, 13, 14, np.nan, 1000])
    flag = cl.outside_bounds(s)
    assert flag.tolist() == [False] * 6 + [True]
    low, high = cl.iqr_bounds(s)
    course_filter = (s >= low) & (s <= high)
    assert course_filter.sum() == 5  # the NaN goes away together with the outlier


def test_features():
    df = cl.add_features(cl.clean(cl.load_raw()))
    assert df['Dias_Como_Cliente'].between(0, 700).all()
    assert (df['Gasto_Total'] == df[cl.SPENDING].sum(axis=1)).all()
    assert df['Aceitou'].mean() == pytest.approx((df[cl.CAMPAIGNS].sum(axis=1) > 0).mean())
    assert df['Idade'].min() >= 18
