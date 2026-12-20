import os

import numpy as np
import pytest

import api
from cliente import registro

ATRIBUTOS = list(registro)
lento = pytest.mark.skipif(os.environ.get('TESTES_LENTOS') != '1', reason='treina rede; use TESTES_LENTOS=1')


class ModeloLinear:
    """Substitui a rede nos testes das rotas: uma conta linear com pesos
    diferentes por atributo, para que a ordem das colunas importe."""
    atributos = ATRIBUTOS
    info = {'meses_de_treino': 124, 'treinado_em': 'teste'}
    pesos = np.linspace(0.01, 0.1, len(ATRIBUTOS))

    def prever(self, matriz):
        return np.asarray(matriz, float) @ self.pesos


@pytest.fixture(scope='module')
def cliente():
    return api.criar_app(modelo=ModeloLinear()).test_client()


def test_saude(cliente):
    r = cliente.get('/saude')
    assert r.status_code == 200
    corpo = r.get_json()
    assert corpo['status'] == 'ok' and corpo['atributos'] == ATRIBUTOS and corpo['meses_de_treino'] == 124


def test_previsao_bate_com_o_modelo(cliente):
    r = cliente.post('/prever', json=[registro, registro])
    assert r.status_code == 200
    esperado = round(float(ModeloLinear().prever([list(registro.values())])[0]), 2)
    assert r.get_json()['umidade_prevista'] == [esperado, esperado]


def test_objeto_unico_tambem_vale(cliente):
    assert len(cliente.post('/prever', json=registro).get_json()['umidade_prevista']) == 1


def test_ordem_dos_campos_nao_muda_a_previsao(cliente):
    invertido = dict(reversed(list(registro.items())))
    a = cliente.post('/prever', json=[registro]).get_json()['umidade_prevista']
    b = cliente.post('/prever', json=[invertido]).get_json()['umidade_prevista']
    assert a == b


def test_ordem_dos_campos_muda_a_previsao_no_jeito_da_aula():
    # a aula monta a entrada com list(d.values()): vale a ordem em que os campos chegaram
    modelo = ModeloLinear()
    invertido = dict(reversed(list(registro.items())))
    como_na_aula = [modelo.prever(np.array([list(d.values())]))[0] for d in (registro, invertido)]
    assert abs(como_na_aula[0] - como_na_aula[1]) > 0.01


@pytest.mark.parametrize('corpo, trecho', [
    ([{k: v for k, v in registro.items() if k != 'precipitacao'}], 'faltam precipitacao'),
    ([{**registro, 'chuva': 10}], 'campos desconhecidos chuva'),
    ([{**registro, 'radiacao_solar': 'alta'}], 'radiacao_solar precisa ser um número'),
    ([{**registro, 'radiacao_solar': True}], 'radiacao_solar precisa ser um número'),
    ([], 'lista não vazia'),
    ([1, 2], 'não é um objeto'),
])
def test_entrada_invalida_da_400(cliente, corpo, trecho):
    r = cliente.post('/prever', json=corpo)
    assert r.status_code == 400
    assert any(trecho in d for d in r.get_json()['detalhes'])


def test_corpo_que_nao_e_json(cliente):
    r = cliente.post('/prever', data='abc', content_type='text/plain')
    assert r.status_code == 400


def test_sem_modelo_responde_503(tmp_path):
    c = api.criar_app(tmp_path).test_client()
    assert c.get('/saude').status_code == 503
    assert c.post('/prever', json=registro).status_code == 503


@lento
def test_rede_salva_e_servida(tmp_path):
    import modelo_umidade as mu
    mu.treinar_e_salvar(tmp_path, epocas=30, paciencia=5)
    c = api.criar_app(tmp_path).test_client()
    assert c.get('/saude').get_json()['atributos'] == mu.um.ATRIBUTOS
    prev = c.post('/prever', json=registro).get_json()['umidade_prevista'][0]
    direto = mu.ModeloServido(tmp_path).prever([[registro[a] for a in mu.um.ATRIBUTOS]])[0]
    assert prev == pytest.approx(direto, abs=0.01)
