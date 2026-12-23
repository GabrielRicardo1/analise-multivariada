import os

import numpy as np
import pandas as pd
import pytest

import umidade as um

# treinam redes Keras: rodam só com TESTES_LENTOS=1
lento = pytest.mark.skipif(os.environ.get('TESTES_LENTOS') != '1', reason='treina rede; use TESTES_LENTOS=1')


def test_base():
    df = um.carregar()
    assert df.shape == (124, 12) and df.isna().sum().sum() == 0
    assert df['data'].min() == pd.Timestamp('2012-12-01') and df['data'].max() == pd.Timestamp('2023-03-01')
    assert (df['data'].diff().dropna().dt.days.between(28, 31)).all()  # um registro por mês, sem buracos


def test_climatologia():
    datas = pd.date_range('2020-01-01', periods=24, freq='MS')
    y = np.r_[np.arange(12), np.arange(12) + 2.0]
    prev = um.climatologia(datas, y, pd.to_datetime(['2022-03-01', '2022-12-01']))
    assert prev.tolist() == [3.0, 12.0]


def test_janelas():
    j = um.janelas(124)
    assert len(j) == 5
    assert all(len(te) == 12 and tr.max() + 1 == te.min() for tr, te in j)
    assert j[-1][1].max() == 123


@pytest.fixture(scope='module')
def problema():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = 70 + 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(scale=0.3, size=120)
    return X, y


@lento
def test_rede_com_alvo_padronizado_aprende(problema):
    X, y = problema
    rede = um.Rede(epocas=200, paciencia=30).fit(X[:100], y[:100])
    erro = np.abs(rede.predict(X[100:]) - y[100:]).mean()
    assert erro < np.abs(y[100:] - y[:100].mean()).mean() / 2


@lento
def test_rede_da_aula_erra_mais_que_a_media():
    # divisão e treino da aula: alvo sem padronizar, 100 épocas, paciência 10
    from sklearn.model_selection import train_test_split
    df = um.carregar()
    X_tr, X_te, y_tr, y_te = train_test_split(df[um.ATRIBUTOS], df[um.ALVO], test_size=0.2, random_state=42)
    rede = um.Rede(padronizar_alvo=False, epocas=100, paciencia=10).fit(X_tr, y_tr)
    erro_rede = np.abs(rede.predict(X_te) - y_te).mean()
    erro_media = np.abs(y_te - y_tr.mean()).mean()
    assert erro_rede > 2 * erro_media
