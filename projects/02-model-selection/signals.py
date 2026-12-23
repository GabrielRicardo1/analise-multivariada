"""Data, split and features for project 2.

Each row of the data is 178 consecutive measurements of a signal. The
features here summarize the size of the oscillation in each segment, which is
where the difference between the classes lies.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

DATA = Path(__file__).parent / 'data'
# the names stay in Portuguese because they label the notebook outputs
FEATURE_NAMES = ['log_desvio', 'log_amplitude', 'log_comprimento_linha', 'log_curvatura', 'cruzamentos_media']


def load():
    df = pd.read_csv(DATA / 'signals.csv.gz')
    y = df.pop('LABEL_TARGET').astype(int)
    return df, y


def features(X):
    """Five numbers per segment:
    - standard deviation and range (maximum - minimum), in logs;
    - line length: mean of |x[t+1] - x[t]|, how far the signal moves per step;
    - curvature: mean of |second difference|, how much it changes direction;
    - fraction of steps in which the signal crosses its own mean.
    None of them depends on the level or the sign (replacing x with -x or
    adding a constant changes nothing)."""
    X = np.asarray(X, float)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(d1, axis=1)
    centered = X - X.mean(1, keepdims=True)
    eps = 1e-9
    return np.column_stack([
        np.log(X.std(1) + eps),
        np.log(np.ptp(X, axis=1) + eps),
        np.log(np.abs(d1).mean(1) + eps),
        np.log(np.abs(d2).mean(1) + eps),
        (centered[:, :-1] * centered[:, 1:] < 0).mean(1),
    ])


class Features(BaseEstimator, TransformerMixin):
    """The features above as a pipeline step, so the saved model receives the
    raw segment."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return features(X)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES)


def split(X, y, seed=0):
    """Train, validation and test in 70/15/15, stratified by class and with a
    fixed seed."""
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def undersample(y, seed=0):
    """Indices with every positive and the same number of randomly drawn
    negatives (the course's undersampling)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = rng.choice(np.flatnonzero(y == 0), len(pos), replace=False)
    return rng.permutation(np.concatenate([pos, neg]))


def bootstrap_auc_difference(y, p_a, p_b, n=2000, seed=0):
    """95% interval for AUC(a) - AUC(b) on the same observations,
    resampling the rows."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    diffs = np.array(diffs)
    return roc_auc_score(y, p_a) - roc_auc_score(y, p_b), np.percentile(diffs, [2.5, 97.5])
