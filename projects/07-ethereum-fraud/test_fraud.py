import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import recall_score, roc_auc_score

import fraud as fr


@pytest.fixture(scope='module')
def df():
    return fr.load()


def test_normalized_columns_and_compatible_new_account(df):
    cols = fr.features(df)
    assert len(cols) == 38
    assert all(c == c.strip().lower() for c in df.columns)
    assert set(fr.load_new_account().columns) == set(cols)


def test_erc20_origin_separates_the_classes(df):
    table = pd.crosstab(fr.erc20_origin(df), df['flag'])
    assert table.loc['ausente', 0] == 0 and table.loc['ausente', 1] == 829
    assert table.loc['zero', 1] == 0 and table.loc['zero', 0] == 4399


def test_groups_merge_copies_and_addresses():
    d = pd.DataFrame({
        'address': ['a', 'b', 'c', 'a', 'd'],
        'x': [1.0, 2.0, 1.0, 9.0, 3.0],
    })
    g = fr.groups(d, ['x'])
    # a and c are copies (x = 1); a repeats in row 3: all three in the same group
    assert g[0] == g[2] == g[3]
    assert len({g[0], g[1], g[4]}) == 3


def test_groups_of_the_dataset(df):
    g = fr.groups(df, fr.features(df))
    assert len(np.unique(g)) < len(df)
    # no repeated address ends up in two groups
    assert pd.Series(g).groupby(df['address'].to_numpy()).nunique().max() == 1


def test_missing_erc20_becomes_zero():
    X = pd.DataFrame({'sent tnx': [1, np.nan], 'total erc20 tnxs': [np.nan, 2.0], 'erc20 max val rec': [np.nan, 1.0]})
    t = fr.ERC20MissingAsZero().fit(X).transform(X)
    assert t['total erc20 tnxs'].tolist() == [0, 2] and t['erc20 max val rec'].tolist() == [0, 1]
    assert np.isnan(t['sent tnx'].iloc[1])  # outside the ERC20 block a missing value stays missing


def test_auc_of_hard_predictions_is_mean_of_sensitivity_and_specificity():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    pred = np.where(rng.random(300) < 0.8, y, 1 - y)
    mean = (recall_score(y, pred) + recall_score(y, pred, pos_label=0)) / 2
    assert roc_auc_score(y, pred) == pytest.approx(mean)


def test_threshold_for_recall():
    y = np.array([0, 0, 1, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    assert fr.threshold_for_recall(y, p, 2 / 3) == pytest.approx(0.8)
    assert fr.threshold_for_recall(y, p, 1.0) == pytest.approx(0.3)


def test_pipeline_fits_and_predicts(df):
    sample = df.sample(600, random_state=0)
    cols = fr.features(df)
    m = fr.build_model(cols, n_estimators=20).fit(sample, sample['flag'])
    p = m.predict_proba(fr.load_new_account())[:, 1]
    assert p.shape == (1,) and 0 <= p[0] <= 1
