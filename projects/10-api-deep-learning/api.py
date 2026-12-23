"""API Flask que serve a previsão de umidade do projeto 9.

Rotas:
- GET  /saude:  se o modelo carregou, quais atributos ele espera e quando foi treinado;
- POST /prever: recebe um registro (objeto JSON) ou uma lista deles e devolve a
  umidade prevista para cada um, na mesma ordem.

Os campos são lidos pelo nome. Faltando um atributo, sobrando um campo
desconhecido ou vindo um valor que não é número, a resposta é 400 com a
lista do que está errado.
"""

import math
from pathlib import Path

from flask import Flask, jsonify, request

from modelo_umidade import PASTA, ModeloServido


def validar(registros, atributos):
    """Devolve (matriz, erros). Cada erro diz o registro e o campo."""
    if isinstance(registros, dict):
        registros = [registros]
    if not isinstance(registros, list) or not registros:
        return None, ['envie um objeto JSON ou uma lista não vazia de objetos']
    erros, matriz = [], []
    for i, r in enumerate(registros):
        if not isinstance(r, dict):
            erros.append(f'registro {i}: não é um objeto JSON')
            continue
        faltando = [a for a in atributos if a not in r]
        sobrando = sorted(set(r) - set(atributos))
        if faltando:
            erros.append(f'registro {i}: faltam {", ".join(faltando)}')
        if sobrando:
            erros.append(f'registro {i}: campos desconhecidos {", ".join(sobrando)}')
        linha = []
        for a in atributos:
            v = r.get(a)
            if a in r and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
                erros.append(f'registro {i}: {a} precisa ser um número')
            linha.append(v)
        matriz.append(linha)
    return (None, erros) if erros else (matriz, [])


def criar_app(pasta=PASTA, modelo=None):
    """Sem modelo, carrega o salvo em pasta. Nos testes entra um objeto
    qualquer com atributos, info e prever()."""
    app = Flask(__name__)
    app.json.ensure_ascii = False
    erro_carga = None
    if modelo is None:
        try:
            modelo = ModeloServido(pasta)
        except Exception as e:  # a API sobe mesmo assim e /saude conta o que houve
            erro_carga = f'{type(e).__name__}: {e}'

    @app.get('/saude')
    def saude():
        if modelo is None:
            return jsonify(status='sem modelo', erro=erro_carga, pasta=str(Path(pasta))), 503
        return jsonify(status='ok', atributos=modelo.atributos, **modelo.info)

    @app.post('/prever')
    def prever():
        if modelo is None:
            return jsonify(erro='modelo não carregado', detalhe=erro_carga), 503
        dados = request.get_json(silent=True)
        if dados is None:
            return jsonify(erro='o corpo precisa ser JSON'), 400
        matriz, erros = validar(dados, modelo.atributos)
        if erros:
            return jsonify(erro='entrada inválida', detalhes=erros), 400
        previsao = modelo.prever(matriz)
        return jsonify(umidade_prevista=[round(float(v), 2) for v in previsao])

    return app


if __name__ == '__main__':
    criar_app().run(host='127.0.0.1', port=5000)
