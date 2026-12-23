# Project 10: API to serve the project 9 network

**English** · [Português](README.pt-BR.md)

The course workflow is a Flask `app.py` that loads the model and the scaler saved in [project 9](../09-deep-learning-humidity) and exposes a `/predict` route, plus a `cliente.py` that sends a record as JSON. I rebuilt both, with the model trained again from project 9 instead of reusing the material's `.keras` file.

- [humidity_model.py](humidity_model.py): trains the project 9 network (standardized target) on all 124 months and saves to `models/` the network (`.keras`) and a joblib with the feature order and both scalings;
- [api.py](api.py): `GET /saude` and `POST /prever`;
- [client.py](client.py): example call;
- [test_api.py](test_api.py): tests with the Flask test client, without starting a server. The routes are tested with a linear model in place of the network; one extra test, with `SLOW_TESTS=1`, trains the network, saves it, loads it and checks the forecast through the API;
- [api-demo.ipynb](api-demo.ipynb): the routes at work and the differences from the lesson.

## Input, errors and artifacts

The API builds the input row by the name of each field, in the order saved with the model. The lesson's version uses `list(d.values())`, where the order in which the fields arrive is what counts: with the fields reversed, it predicts a humidity of 2.16 instead of 72.15 and responds 200. Humidity comes out on the dataset's scale, which does not state the unit (from 61.6 to 82.5 over the 124 months).

Invalid input gets a 400 with the list of what is wrong (missing field, unknown field, value that is not a number, empty list); in the lesson, it becomes a 500 with the exception message. If the model did not load, `/saude` and `/prever` respond 503 with the loading error, instead of the API starting and failing on every call. The network is stored as `.keras`, next to a joblib with the feature order, the scalings and the training date; in the lesson, model and scaler were separate files, without the column order. The server runs without the lesson's `debug=True`.

## How to run

```
python humidity_model.py   # trains and saves to models/
python api.py              # starts on http://127.0.0.1:5000
python client.py           # in another terminal
```

Example:

```
POST /prever
[{"indice_vegetacao": 354, "capacidade_solo": 684, "concentracao_co2": 3736.3,
  "nivel_nutrientes": 914.09, "indice_fertilizantes": 849.78, "profundidade_raiz": 412.37,
  "radiacao_solar": 889, "precipitacao": 49.81, "estagio_crescimento": 154.92254,
  "historico_rendimento": 245.3}]

200 {"umidade_prevista": [72.15]}
```

The model served is the network because the project is about serving a Keras model. According to project 9, it loses to the seasonal forecasts. To actually use the forecast, I would serve the climatology, which has almost the same error as repeating the same month of the previous year (3.15 versus 3.06) and does not depend on a single year; it would only take changing what `ServedModel` loads, without changing the routes.

## References

- [Flask: testing applications](https://flask.palletsprojects.com/en/stable/testing/)
- [Keras: saving and loading models](https://keras.io/guides/serialization_and_saving/)
