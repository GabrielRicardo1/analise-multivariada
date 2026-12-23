"""Data, groups and pipeline for project 7 (fraud in Ethereum accounts).

The dataset is Kaggle's Ethereum Fraud Detection: one row per address, with
counts and values of the transactions in ether and in ERC20 tokens, and
FLAG = 1 for addresses flagged as fraud.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

DATA = Path(__file__).parent / 'data'
IDENTIFIERS = ['unnamed: 0', 'index', 'address']
TOKENS = ['erc20 most sent token type', 'erc20_most_rec_token_type']
TARGET = 'flag'


def normalize_columns(df):
    """The names come with a leading space and mixed case, and the new-data
    file uses a different spelling. Lowercase, with no surrounding spaces."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def load():
    return normalize_columns(pd.read_csv(DATA / 'ethereum_transactions.csv.gz'))


def load_new_account():
    return normalize_columns(pd.read_csv(DATA / 'new_account.csv'))


def features(df):
    """Numeric columns that vary, excluding identifiers, the target and the
    two token types (text)."""
    excluded = set(IDENTIFIERS + TOKENS + [TARGET])
    return [c for c in df.columns if c not in excluded and df[c].nunique() > 1]


def erc20_columns(columns):
    return [c for c in columns if c.startswith('erc20') or c == 'total erc20 tnxs']


def erc20_origin(df):
    """'ausente' (missing) when the ERC20 block is empty, 'zero' when the
    account has zero token transactions and 'com tokens' (with tokens)
    otherwise. The labels stay in Portuguese because the notebook displays
    them."""
    total = df['total erc20 tnxs']
    return pd.Series(np.select([total.isna(), total.eq(0)], ['ausente', 'zero'], 'com tokens'), index=df.index)


def empty_account(df):
    return df['sent tnx'].eq(0) & df['received tnx'].eq(0)


def groups(df, columns):
    """Group label for validation: rows with identical features stay
    together, and so does the same address when it repeats. Merges the two
    relations with union-find."""
    n = len(df)
    parent = np.arange(n)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    keys = [pd.util.hash_pandas_object(df[columns], index=False).to_numpy(), df['address'].to_numpy()]
    for key in keys:
        first = {}
        for i, k in enumerate(key):
            if k in first:
                a, b = root(i), root(first[k])
                parent[a] = b
            else:
                first[k] = i
    return np.array([root(i) for i in range(n)])


class SelectColumns(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return normalize_columns(X)[list(self.columns)]


class ERC20MissingAsZero(BaseEstimator, TransformerMixin):
    """In this dataset, the empty ERC20 block shows up only in frauds and the
    zero only in legitimate accounts: it reflects how each class was
    collected, not how the account behaves. Replacing the empty block with
    zero takes this shortcut away from the model."""

    def fit(self, X, y=None):
        self.columns_ = erc20_columns(X.columns)
        return self

    def transform(self, X):
        X = X.copy()
        X[self.columns_] = X[self.columns_].fillna(0)
        return X


def build_model(columns, neutralize_erc20=True, **params):
    steps = [('columns', SelectColumns(columns))]
    if neutralize_erc20:
        steps.append(('erc20', ERC20MissingAsZero()))
    defaults = dict(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.9,
                    colsample_bytree=0.8, random_state=42, n_jobs=4, eval_metric='aucpr')
    steps.append(('xgb', XGBClassifier(**{**defaults, **params})))
    return Pipeline(steps)


def threshold_for_recall(y, prob, min_recall):
    """Highest threshold that still reaches the requested recall: the one
    with the best precision among those that catch at least that share of
    the frauds."""
    precision, recall, thresholds = precision_recall_curve(y, prob)
    ok = recall[:-1] >= min_recall
    return thresholds[ok].max()
