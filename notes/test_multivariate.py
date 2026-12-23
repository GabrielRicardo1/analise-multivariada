import numpy as np
import pandas as pd
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats import multivariate as sm_multi

import multivariate as mv
from multivariate import (box_m, hotelling_t2, lda, manova, manova_permutation,
                          mardia)

SM_NAMES = {'Wilks': "Wilks' lambda", 'Pillai': "Pillai's trace",
            'Hotelling-Lawley': 'Hotelling-Lawley trace', 'Roy': "Roy's greatest root"}


@pytest.fixture
def course_data():
    """The same synthetic data as the MANOVA lesson."""
    np.random.seed(0)
    group = np.repeat(['A', 'B', 'C'], 20)
    dv1 = np.random.normal(0, 1, 60) + (group == 'B') * 1 + (group == 'C') * 2
    dv2 = np.random.normal(0, 1, 60) + (group == 'B') * 1.5 + (group == 'C') * -1
    x = np.random.default_rng(1).normal(size=60)
    return pd.DataFrame({'Grupo': group, 'DV1': dv1 + 0.5 * x, 'DV2': dv2, 'x': x})


def compare(mine, sm_table):
    tab = mine.table()
    for name, sm_name in SM_NAMES.items():
        row = sm_table.loc[sm_name]
        assert tab.loc[name, 'valor'] == pytest.approx(row['Value'], rel=1e-8)
        assert tab.loc[name, 'F'] == pytest.approx(row['F Value'], rel=1e-8)
        assert tab.loc[name, 'gl den'] == pytest.approx(row['Den DF'], rel=1e-8)
        assert tab.loc[name, 'p-valor'] == pytest.approx(row['Pr > F'], rel=1e-6)


def test_manova_matches_statsmodels(course_data):
    sm = MANOVA.from_formula('DV1 + DV2 ~ Grupo', data=course_data).mv_test()
    compare(manova(course_data[['DV1', 'DV2']], course_data['Grupo']),
            sm.results['Grupo']['stat'])


def test_mancova_matches_statsmodels(course_data):
    sm = MANOVA.from_formula('DV1 + DV2 ~ Grupo + x', data=course_data).mv_test()
    mine = manova(course_data[['DV1', 'DV2']], course_data['Grupo'], covariates=course_data['x'])
    compare(mine, sm.results['Grupo']['stat'])


def test_intercept_is_the_reference_group_mean(course_data):
    """The intercept test in the statsmodels output tests whether the mean
    of group A (the reference) is zero."""
    Y = course_data[['DV1', 'DV2']].to_numpy()
    d = pd.get_dummies(course_data['Grupo'], drop_first=True).to_numpy(float)
    mine = mv.linear_test(Y, np.column_stack([np.ones(60), d]), d)
    sm = MANOVA.from_formula('DV1 + DV2 ~ Grupo', data=course_data).mv_test()
    compare(mine, sm.results['Intercept']['stat'])


def test_hotelling_matches_statsmodels_and_manova():
    rng = np.random.default_rng(3)
    x = rng.multivariate_normal([0, 0, 0], np.eye(3), 30)
    y = rng.multivariate_normal([0.3, 0, -0.2], np.eye(3), 40)
    mine = hotelling_t2(x, y)
    sm = sm_multi.test_mvmean_2indep(x, y)
    assert mine['F'] == pytest.approx(sm.statistic)
    assert mine['p'] == pytest.approx(sm.pvalue)
    # with two groups, T² = (n1 + n2 - 2) x Hotelling-Lawley trace
    m = manova(np.vstack([x, y]), [0] * 30 + [1] * 40)
    assert mine['T2'] == pytest.approx(68 * m.hotelling_lawley)
    assert mine['p'] == pytest.approx(m.table().loc['Wilks', 'p-valor'])


def test_hotelling_with_one_variable_is_t_squared():
    from scipy import stats
    rng = np.random.default_rng(4)
    x, y = rng.normal(0, 1, (25, 1)), rng.normal(0.5, 1, (35, 1))
    t = stats.ttest_ind(x[:, 0], y[:, 0])
    assert hotelling_t2(x, y)['T2'] == pytest.approx(t.statistic**2)
    assert hotelling_t2(x, y)['p'] == pytest.approx(t.pvalue)


def test_lda_same_eigenvalues_as_manova(course_data):
    X, y = course_data[['DV1', 'DV2']], course_data['Grupo']
    eigenvalues, vectors = lda(X, y)
    assert eigenvalues == pytest.approx(manova(X, y).eigenvalues)
    sk = LinearDiscriminantAnalysis().fit(X, y)
    assert eigenvalues / eigenvalues.sum() == pytest.approx(sk.explained_variance_ratio_)
    # same directions, up to sign and scale
    mine = (X.to_numpy() - X.to_numpy().mean(0)) @ vectors
    for j in range(2):
        r = np.corrcoef(mine[:, j], sk.transform(X)[:, j])[0, 1]
        assert abs(r) == pytest.approx(1)


def test_box_m():
    rng = np.random.default_rng(5)
    g = np.repeat([0, 1, 2], 300)
    equal = rng.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 900)
    assert box_m(equal, g)['p'] > 0.01
    different = equal * np.where(g == 2, 3, 1)[:, None]
    assert box_m(different, g)['p'] < 1e-10


def test_mardia():
    rng = np.random.default_rng(6)
    normal = rng.multivariate_normal([0, 0, 0], np.eye(3), 2000)
    r = mardia(normal)
    assert r['p_skewness'] > 0.01 and r['p_kurtosis'] > 0.01
    assert r['kurtosis'] == pytest.approx(15, abs=0.5)
    fat_tails = rng.standard_t(3, size=(2000, 3))
    assert mardia(fat_tails)['p_kurtosis'] < 1e-6


def test_permutation_without_effect_does_not_reject():
    rng = np.random.default_rng(7)
    Y = rng.normal(size=(60, 2))
    _, p = manova_permutation(Y, np.repeat([0, 1, 2], 20), n_perm=300)
    assert p > 0.05
