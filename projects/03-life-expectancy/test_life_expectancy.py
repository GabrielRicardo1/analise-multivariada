import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

import life_expectancy as ex


@pytest.fixture(scope='module')
def base():
    return ex.load()


def test_load_uses_course_names(base):
    assert base.shape == (2938, 19)
    assert set(ex.COURSE_FEATURES) - {'lifestyle'} <= set(base.columns)


def test_course_cleaning_reproduces_the_material(base):
    # numbers from the course notebook: 2044 rows after the IQR filter, 2023 at the end
    assert ex.iqr_filter(base, ['population', 'hepatitisB', 'gdp', 'total_expenditure', 'alcohol', 'school']).sum() == 2044
    d = ex.prepare_like_course(base)
    assert len(d) == 2023
    X, y = d[ex.COURSE_FEATURES].values, d['life_expectancy'].values
    xt, xs, yt, ys = train_test_split(X, y, test_size=0.2, random_state=0)
    m = make_pipeline(StandardScaler(), LinearRegression()).fit(xt, yt)
    assert ex.metrics(ys, m.predict(xs))['r2'] == pytest.approx(0.7895, abs=1e-4)


def test_off_scale_catches_dropped_digit(base):
    br = base['country'] == 'Brazil'
    flagged = pd.Series(ex.off_scale(base, 'adult_mortality')[br].to_numpy(), index=base.loc[br, 'year'])
    assert flagged[2004] and flagged.sum() == 1
    bmi = pd.Series(ex.off_scale(base, 'bmi')[br].to_numpy(), index=base.loc[br, 'year'])
    assert bmi[2008] and bmi.sum() == 1


def test_clean_keeps_every_row_with_target(base):
    d, replaced = ex.clean(base)
    assert len(d) == base['life_expectancy'].notna().sum()
    assert not (d['alcohol'] <= 0.01).any()
    assert not (d['school'] == 0).any()
    br = d[(d['country'] == 'Brazil') & (d['year'] == 2004)]
    assert br['adult_mortality'].isna().all()
    assert replaced['alcohol'] > 0


def test_split_by_country_without_overlap(base):
    d, _ = ex.clean(base)
    tr, te = ex.split_by_country(d)
    assert not set(d.loc[tr, 'country']) & set(d.loc[te, 'country'])
    assert len(tr) + len(te) == len(d)


def test_vif_matches_statsmodels():
    rng = np.random.default_rng(1)
    a = rng.normal(size=300)
    df = pd.DataFrame({'a': a, 'b': a + rng.normal(0, 0.5, 300), 'c': rng.normal(size=300)})
    X = sm.add_constant(df).to_numpy()
    expected = [variance_inflation_factor(X, j) for j in range(1, 4)]
    assert np.allclose(ex.vif(df).to_numpy(), expected)


def test_log_hiv_only_changes_hiv():
    df = pd.DataFrame({c: [1.0, 2.0] for c in ex.COURSE_FEATURES})
    df['hiv'] = [0.1, np.e]
    out = ex.log_hiv().fit_transform(df)
    names = list(ex.log_hiv().fit(df).get_feature_names_out())
    assert out[:, names.index('hiv')] == pytest.approx([np.log(0.1), 1.0])
    assert out[:, names.index('school')] == pytest.approx([1.0, 2.0])


def test_correlation_selector():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({'strong': rng.normal(size=500), 'noise': rng.normal(size=500)})
    y = 2 * X['strong'] + rng.normal(0, 0.5, 500)
    sel = ex.CorrelationSelector(0.3).fit(X, y)
    assert sel.columns_ == ['strong']
    assert list(sel.transform(X).columns) == ['strong']


def test_out_of_domain():
    train = pd.DataFrame({'x': np.arange(1, 101, dtype=float)})
    r = ex.out_of_domain(pd.DataFrame({'x': [50.0, 0.5]}), train)
    assert list(r['fora']) == [False, True]
    assert r['percentil'].iloc[0] == pytest.approx(49)
