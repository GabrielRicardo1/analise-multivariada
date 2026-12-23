"""Data and PCA building blocks for project 6.

Two datasets: the course one, generated with np.random (8 independent
"sensors" and a randomly drawn target), and SECOM, 1,567 lots from a
semiconductor plant with 590 sensors and the line test result (pass or fail).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / 'data'


def course_data(seed=42):
    """Rebuilds the course dataset in the same draw order: 1000 x 8 normals,
    the target with randint and one row of "new sensors" for the deployment."""
    np.random.seed(seed)
    X = pd.DataFrame(np.random.randn(1000, 8), columns=[f'Atributo_{i}' for i in range(1, 9)])
    y = np.random.randint(0, 2, 1000)
    new = np.random.randn(1, 8)
    return X, y, new


def load_secom():
    """Sensors, target (1 = fail) and the test date/time of each lot."""
    df = pd.read_csv(DATA / 'secom.csv.gz', parse_dates=['data'])
    return df.drop(columns=['data', 'falha']), df['falha'].to_numpy(), df['data']


def column_summary(X, max_missing=0.5):
    """How many sensors are constant, how many have more than `max_missing`
    of their values empty, and the standard deviation range of the rest.
    The keys stay in Portuguese because the notebook displays this dict."""
    constant = X.nunique() <= 1
    empty = X.isna().mean() > max_missing
    rest = X.loc[:, ~constant & ~empty]
    return {'sensores': X.shape[1], 'constantes': int(constant.sum()), 'mais da metade vazia': int(empty.sum()),
            'sobram': rest.shape[1], 'menor desvio': float(rest.std().min()), 'maior desvio': float(rest.std().max())}


def drop_empty_columns(X, max_missing=0.5):
    return X.loc[:, X.isna().mean() <= max_missing]


def preprocessing():
    """Median for missing values, drops the constant sensors (standardizing a
    constant column divides by zero) and standardizes. Everything is learned
    on the training data."""
    return make_pipeline(SimpleImputer(strategy='median'), VarianceThreshold(1e-12), StandardScaler())


def eigenvalues(Z):
    """Eigenvalues of the covariance matrix, from largest to smallest."""
    return np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]


def parallel_analysis(Z, n=20, q=95, seed=0):
    """Eigenvalues that chance alone would produce: shuffles each column
    independently (the correlation disappears, each sensor's distribution
    stays) and returns the q-th percentile of each position over n repetitions.
    A real component is one that stays above that."""
    rng = np.random.default_rng(seed)
    Z = np.asarray(Z, float)
    null = [eigenvalues(np.column_stack([rng.permutation(c) for c in Z.T])) for _ in range(n)]
    return np.percentile(null, q, axis=0)


def components_above_chance(eigvals, null):
    """How many components, starting from the first, stay above the null.
    Stops at the first one that does not: at the end of the list a small
    eigenvalue can beat the null by chance, and that is not a component."""
    below = np.flatnonzero(np.asarray(eigvals) <= np.asarray(null))
    return int(below[0]) if len(below) else len(eigvals)


def t2_and_q(pca, Z):
    """The two PCA monitoring statistics. Hotelling's T² measures how far the
    lot moves within the plane of the components (scores divided by the
    variance of each one); Q, or SPE, measures what is left outside the plane
    (reconstruction error)."""
    Z = np.asarray(Z, float)
    scores = pca.transform(Z)
    t2 = (scores ** 2 / pca.explained_variance_).sum(axis=1)
    q = ((Z - pca.inverse_transform(scores)) ** 2).sum(axis=1)
    return t2, q


def time_split(n, train_fraction=0.7):
    """Training indices (the first lots) and test indices (the last ones)."""
    cut = int(n * train_fraction)
    return np.arange(cut), np.arange(cut, n)
