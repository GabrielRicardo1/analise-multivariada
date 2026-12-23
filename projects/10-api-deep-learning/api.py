"""Flask API that serves the project 9 humidity forecast.

Routes:
- GET  /saude:  whether the model loaded, which features it expects and when it was trained;
- POST /prever: takes one record (a JSON object) or a list of them and returns the
  predicted humidity for each, in the same order.

Fields are read by name. If a feature is missing, an unknown field is sent or
a value is not a number, the response is 400 with the list of what is wrong.
The routes, JSON keys and messages are in Portuguese, like the dataset's
field names.
"""

import math
from pathlib import Path

from flask import Flask, jsonify, request

from humidity_model import MODEL_DIR, ServedModel


def validate(records, features):
    """Returns (matrix, errors). Each error names the record and the field."""
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records:
        return None, ['envie um objeto JSON ou uma lista não vazia de objetos']
    errors, matrix = [], []
    for i, r in enumerate(records):
        if not isinstance(r, dict):
            errors.append(f'registro {i}: não é um objeto JSON')
            continue
        missing = [f for f in features if f not in r]
        extra = sorted(set(r) - set(features))
        if missing:
            errors.append(f'registro {i}: faltam {", ".join(missing)}')
        if extra:
            errors.append(f'registro {i}: campos desconhecidos {", ".join(extra)}')
        row = []
        for f in features:
            v = r.get(f)
            if f in r and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
                errors.append(f'registro {i}: {f} precisa ser um número')
            row.append(v)
        matrix.append(row)
    return (None, errors) if errors else (matrix, [])


def create_app(model_dir=MODEL_DIR, model=None):
    """Without a model, loads the one saved in model_dir. Tests pass in any
    object with features, info and predict()."""
    app = Flask(__name__)
    app.json.ensure_ascii = False
    load_error = None
    if model is None:
        try:
            model = ServedModel(model_dir)
        except Exception as e:  # the API starts anyway and /saude reports what happened
            load_error = f'{type(e).__name__}: {e}'

    @app.get('/saude')
    def health():
        if model is None:
            return jsonify(status='sem modelo', erro=load_error, pasta=str(Path(model_dir))), 503
        return jsonify(status='ok', atributos=model.features, **model.info)

    @app.post('/prever')
    def predict():
        if model is None:
            return jsonify(erro='modelo não carregado', detalhe=load_error), 503
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify(erro='o corpo precisa ser JSON'), 400
        matrix, errors = validate(payload, model.features)
        if errors:
            return jsonify(erro='entrada inválida', detalhes=errors), 400
        forecast = model.predict(matrix)
        return jsonify(umidade_prevista=[round(float(v), 2) for v in forecast])

    return app


if __name__ == '__main__':
    create_app().run(host='127.0.0.1', port=5000)
