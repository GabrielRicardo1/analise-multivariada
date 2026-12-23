import os

import numpy as np
import pandas as pd
import pytest

import humidity as um

# these train Keras networks: they run only with SLOW_TESTS=1
slow = pytest.mark.skipif(os.environ.get('SLOW_TESTS') != '1', reason='trains a network; use SLOW_TESTS=1')


def test_dataset():
    df = um.load()
    assert df.shape == (124, 12) and df.isna().sum().sum() == 0
    assert df['data'].min() == pd.Timestamp('2012-12-01') and df['data'].max() == pd.Timestamp('2023-03-01')
    assert (df['data'].diff().dropna().dt.days.between(28, 31)).all()  # one record per month, no gaps


def test_climatology():
    dates = pd.date_range('2020-01-01', periods=24, freq='MS')
    y = np.r_[np.arange(12), np.arange(12) + 2.0]
    forecast = um.climatology(dates, y, pd.to_datetime(['2022-03-01', '2022-12-01']))
    assert forecast.tolist() == [3.0, 12.0]


def test_windows():
    w = um.windows(124)
    assert len(w) == 5
    assert all(len(te) == 12 and tr.max() + 1 == te.min() for tr, te in w)
    assert w[-1][1].max() == 123


@pytest.fixture(scope='module')
def problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = 70 + 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(scale=0.3, size=120)
    return X, y


@slow
def test_network_with_standardized_target_learns(problem):
    X, y = problem
    network = um.Network(epochs=200, patience=30).fit(X[:100], y[:100])
    error = np.abs(network.predict(X[100:]) - y[100:]).mean()
    assert error < np.abs(y[100:] - y[:100].mean()).mean() / 2


@slow
def test_lesson_network_does_worse_than_the_mean():
    # the lesson's split and training: unstandardized target, 100 epochs, patience 10
    from sklearn.model_selection import train_test_split
    df = um.load()
    X_tr, X_te, y_tr, y_te = train_test_split(df[um.FEATURES], df[um.TARGET], test_size=0.2, random_state=42)
    network = um.Network(standardize_target=False, epochs=100, patience=10).fit(X_tr, y_tr)
    network_error = np.abs(network.predict(X_te) - y_te).mean()
    mean_error = np.abs(y_te - y_tr.mean()).mean()
    assert network_error > 2 * mean_error
