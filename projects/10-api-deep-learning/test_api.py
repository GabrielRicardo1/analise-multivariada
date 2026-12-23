import os

import numpy as np
import pytest

import api
from client import record

FEATURES = list(record)
slow = pytest.mark.skipif(os.environ.get('SLOW_TESTS') != '1', reason='trains a network; use SLOW_TESTS=1')


class LinearModel:
    """Stands in for the network in the route tests: a linear formula with a
    different weight per feature, so the column order matters."""
    features = FEATURES
    info = {'meses_de_treino': 124, 'treinado_em': 'teste'}
    weights = np.linspace(0.01, 0.1, len(FEATURES))

    def predict(self, matrix):
        return np.asarray(matrix, float) @ self.weights


@pytest.fixture(scope='module')
def http():
    return api.create_app(model=LinearModel()).test_client()


def test_health(http):
    r = http.get('/saude')
    assert r.status_code == 200
    body = r.get_json()
    assert body['status'] == 'ok' and body['atributos'] == FEATURES and body['meses_de_treino'] == 124


def test_prediction_matches_the_model(http):
    r = http.post('/prever', json=[record, record])
    assert r.status_code == 200
    expected = round(float(LinearModel().predict([list(record.values())])[0]), 2)
    assert r.get_json()['umidade_prevista'] == [expected, expected]


def test_single_object_also_works(http):
    assert len(http.post('/prever', json=record).get_json()['umidade_prevista']) == 1


def test_field_order_does_not_change_the_prediction(http):
    reversed_record = dict(reversed(list(record.items())))
    a = http.post('/prever', json=[record]).get_json()['umidade_prevista']
    b = http.post('/prever', json=[reversed_record]).get_json()['umidade_prevista']
    assert a == b


def test_field_order_changes_the_prediction_the_lesson_way():
    # the lesson builds the input with list(d.values()): the order in which the fields arrived is what counts
    model = LinearModel()
    reversed_record = dict(reversed(list(record.items())))
    lesson_way = [model.predict(np.array([list(d.values())]))[0] for d in (record, reversed_record)]
    assert abs(lesson_way[0] - lesson_way[1]) > 0.01


@pytest.mark.parametrize('body, snippet', [
    ([{k: v for k, v in record.items() if k != 'precipitacao'}], 'faltam precipitacao'),
    ([{**record, 'chuva': 10}], 'campos desconhecidos chuva'),
    ([{**record, 'radiacao_solar': 'alta'}], 'radiacao_solar precisa ser um número'),
    ([{**record, 'radiacao_solar': True}], 'radiacao_solar precisa ser um número'),
    ([], 'lista não vazia'),
    ([1, 2], 'não é um objeto'),
])
def test_invalid_input_returns_400(http, body, snippet):
    r = http.post('/prever', json=body)
    assert r.status_code == 400
    assert any(snippet in d for d in r.get_json()['detalhes'])


def test_body_that_is_not_json(http):
    r = http.post('/prever', data='abc', content_type='text/plain')
    assert r.status_code == 400


def test_without_a_model_returns_503(tmp_path):
    c = api.create_app(tmp_path).test_client()
    assert c.get('/saude').status_code == 503
    assert c.post('/prever', json=record).status_code == 503


@slow
def test_network_saved_and_served(tmp_path):
    import humidity_model as hm
    hm.train_and_save(tmp_path, epochs=30, patience=5)
    c = api.create_app(tmp_path).test_client()
    assert c.get('/saude').get_json()['atributos'] == hm.um.FEATURES
    forecast = c.post('/prever', json=record).get_json()['umidade_prevista'][0]
    direct = hm.ServedModel(tmp_path).predict([[record[a] for a in hm.um.FEATURES]])[0]
    assert forecast == pytest.approx(direct, abs=0.01)
