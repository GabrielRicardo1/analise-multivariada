"""Dados, modelos e avaliação no tempo do projeto 9.

A base tem 124 meses (dez/2012 a mar/2023) com dez medidas da lavoura e a
umidade, que é o alvo. A rede é a da aula (64-32-16 com dropout), com uma
diferença: o alvo entra padronizado.
"""

import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

DADOS = Path(__file__).parent / 'dados'
ATRIBUTOS = ['indice_vegetacao', 'capacidade_solo', 'concentracao_co2', 'nivel_nutrientes',
             'indice_fertilizantes', 'profundidade_raiz', 'radiacao_solar', 'precipitacao',
             'estagio_crescimento', 'historico_rendimento']
ALVO = 'umidade'


def carregar():
    return pd.read_csv(DADOS / 'umidade_mensal.csv', parse_dates=['data'])


def criar_rede(n_entradas, seed=0):
    """A arquitetura da aula."""
    import keras
    keras.utils.set_random_seed(seed)
    rede = keras.Sequential([
        keras.Input((n_entradas,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1),
    ])
    rede.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return rede


class Rede(BaseEstimator, RegressorMixin):
    """A rede da aula com a interface do scikit-learn, para entrar na mesma
    avaliação dos outros modelos. Com padronizar_alvo=False e 100 épocas é o
    treino da aula; com True, o alvo é padronizado no fit e volta à escala
    original no predict."""

    def __init__(self, padronizar_alvo=True, epocas=500, paciencia=30, seed=0):
        self.padronizar_alvo = padronizar_alvo
        self.epocas = epocas
        self.paciencia = paciencia
        self.seed = seed

    def fit(self, X, y):
        import keras
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.escala_x_ = StandardScaler().fit(X)
        if self.padronizar_alvo:
            self.media_y_, self.desvio_y_ = y.mean(), y.std()
        else:
            self.media_y_, self.desvio_y_ = 0.0, 1.0
        self.rede_ = criar_rede(X.shape[1], self.seed)
        parada = keras.callbacks.EarlyStopping(monitor='val_loss', patience=self.paciencia, restore_best_weights=True)
        self.historico_ = self.rede_.fit(
            self.escala_x_.transform(X), (y - self.media_y_) / self.desvio_y_,
            validation_split=0.2, epochs=self.epocas, batch_size=32, callbacks=[parada], verbose=0,
        ).history
        return self

    def predict(self, X):
        z = self.rede_.predict(self.escala_x_.transform(np.asarray(X, float)), verbose=0).ravel()
        return z * self.desvio_y_ + self.media_y_


class MediaDoTreino(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        self.media_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.media_)


def climatologia(datas_treino, y_treino, datas_teste):
    """Média de cada mês do ano no treino."""
    meses = pd.Series(np.asarray(y_treino, float)).groupby(pd.DatetimeIndex(datas_treino).month).mean()
    return meses.reindex(pd.DatetimeIndex(datas_teste).month).to_numpy()


def _erro_da_rede(X, y, tr, te, params):
    rede = Rede(**params).fit(X[tr], y[tr])
    return float(np.abs(rede.predict(X[te]) - y[te]).mean())


def erros_das_redes(X, y, janelas_, configuracoes, sementes, n_jobs=4):
    """MAE de cada rede em cada janela e semente. Cada treino vai para um
    processo separado: com 3 lotes por época, o tempo é quase todo custo
    fixo do Keras, e treinar em sequência fica lento.
    Devolve {(nome, janela, semente): mae}."""
    from joblib import Parallel, delayed
    X, y = np.asarray(X, float), np.asarray(y, float)
    tarefas = [(nome, j, s, {**params, 'seed': s})
               for nome, params in configuracoes.items()
               for j in range(len(janelas_))
               for s in sementes]
    erros = Parallel(n_jobs=n_jobs)(
        delayed(_erro_da_rede)(X, y, *janelas_[j], params) for _, j, _, params in tarefas)
    return {(nome, j, s): e for (nome, j, s, _), e in zip(tarefas, erros)}


def janelas(n, n_janelas=5, tamanho=12):
    """Origens móveis: treina com tudo até a origem e testa nos 12 meses
    seguintes."""
    return list(TimeSeriesSplit(n_splits=n_janelas, test_size=tamanho).split(np.arange(n)))
