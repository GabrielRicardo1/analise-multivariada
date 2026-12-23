"""Data, models and time-based evaluation for project 9.

The dataset has 124 months (Dec/2012 to Mar/2023) with ten crop measurements
and the humidity, which is the target. The network is the one from the lesson
(64-32-16 with dropout), with one difference: the target is standardized.
"""

import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / 'data'
FEATURES = ['indice_vegetacao', 'capacidade_solo', 'concentracao_co2', 'nivel_nutrientes',
            'indice_fertilizantes', 'profundidade_raiz', 'radiacao_solar', 'precipitacao',
            'estagio_crescimento', 'historico_rendimento']
TARGET = 'umidade'


def load():
    return pd.read_csv(DATA / 'monthly_humidity.csv', parse_dates=['data'])


def build_network(n_inputs, seed=0):
    """The lesson's architecture."""
    import keras
    keras.utils.set_random_seed(seed)
    network = keras.Sequential([
        keras.Input((n_inputs,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1),
    ])
    network.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return network


class Network(BaseEstimator, RegressorMixin):
    """The lesson's network with the scikit-learn interface, so it goes
    through the same evaluation as the other models. With
    standardize_target=False and 100 epochs it is the lesson's training; with
    True, the target is standardized in fit and brought back to the original
    scale in predict."""

    def __init__(self, standardize_target=True, epochs=500, patience=30, seed=0):
        self.standardize_target = standardize_target
        self.epochs = epochs
        self.patience = patience
        self.seed = seed

    def fit(self, X, y):
        import keras
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.x_scaler_ = StandardScaler().fit(X)
        if self.standardize_target:
            self.y_mean_, self.y_std_ = y.mean(), y.std()
        else:
            self.y_mean_, self.y_std_ = 0.0, 1.0
        self.network_ = build_network(X.shape[1], self.seed)
        stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=self.patience, restore_best_weights=True)
        self.history_ = self.network_.fit(
            self.x_scaler_.transform(X), (y - self.y_mean_) / self.y_std_,
            validation_split=0.2, epochs=self.epochs, batch_size=32, callbacks=[stop], verbose=0,
        ).history
        return self

    def predict(self, X):
        z = self.network_.predict(self.x_scaler_.transform(np.asarray(X, float)), verbose=0).ravel()
        return z * self.y_std_ + self.y_mean_


class TrainMean(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def climatology(train_dates, y_train, test_dates):
    """Mean of each calendar month in the training data."""
    months = pd.Series(np.asarray(y_train, float)).groupby(pd.DatetimeIndex(train_dates).month).mean()
    return months.reindex(pd.DatetimeIndex(test_dates).month).to_numpy()


def _network_error(X, y, tr, te, params):
    network = Network(**params).fit(X[tr], y[tr])
    return float(np.abs(network.predict(X[te]) - y[te]).mean())


def network_errors(X, y, windows_, configs, seeds, n_jobs=4):
    """MAE of each network in each window and seed. Each fit runs in its own
    process: with 3 batches per epoch, the time is almost all Keras fixed
    cost, and training in sequence is slow.
    Returns {(name, window, seed): mae}."""
    from joblib import Parallel, delayed
    X, y = np.asarray(X, float), np.asarray(y, float)
    tasks = [(name, j, s, {**params, 'seed': s})
             for name, params in configs.items()
             for j in range(len(windows_))
             for s in seeds]
    errors = Parallel(n_jobs=n_jobs)(
        delayed(_network_error)(X, y, *windows_[j], params) for _, j, _, params in tasks)
    return {(name, j, s): e for (name, j, s, _), e in zip(tasks, errors)}


def windows(n, n_windows=5, size=12):
    """Rolling origins: trains on everything up to the origin and tests on the
    next 12 months."""
    return list(TimeSeriesSplit(n_splits=n_windows, test_size=size).split(np.arange(n)))
