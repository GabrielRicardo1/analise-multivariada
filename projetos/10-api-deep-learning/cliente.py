"""Exemplo de chamada à API rodando localmente (python api.py)."""

import requests

URL = 'http://127.0.0.1:5000'

registro = {
    'indice_vegetacao': 354,
    'capacidade_solo': 684,
    'concentracao_co2': 3736.3,
    'nivel_nutrientes': 914.09,
    'indice_fertilizantes': 849.78,
    'profundidade_raiz': 412.37,
    'radiacao_solar': 889,
    'precipitacao': 49.81,
    'estagio_crescimento': 154.92254,
    'historico_rendimento': 245.3,
}

if __name__ == '__main__':
    print(requests.get(f'{URL}/saude', timeout=10).json())
    resposta = requests.post(f'{URL}/prever', json=[registro], timeout=10)
    print(resposta.status_code, resposta.json())
