# Projeto 10: API para servir a rede do projeto 9

[English](README.md) · **Português**

O roteiro do curso é um `app.py` em Flask que carrega o modelo e o padronizador salvos no [projeto 9](../09-deep-learning-humidity) e expõe uma rota `/predict`, mais um `cliente.py` que manda um registro em JSON. Refiz os dois, com o modelo treinado de novo a partir do projeto 9 em vez de reaproveitar o `.keras` do material.

- [humidity_model.py](humidity_model.py): treina a rede do projeto 9 (alvo padronizado) com os 124 meses e salva em `models/` a rede (`.keras`) e um joblib com a ordem dos atributos e as duas padronizações;
- [api.py](api.py): `GET /saude` e `POST /prever`;
- [client.py](client.py): exemplo de chamada;
- [test_api.py](test_api.py): testes com o cliente de teste do Flask, sem subir servidor. As rotas são testadas com um modelo linear no lugar da rede; um teste a mais, com `SLOW_TESTS=1`, treina a rede, salva, carrega e confere a previsão pela API;
- [api-demo.ipynb](api-demo.ipynb): as rotas funcionando e as diferenças para a aula.

## Entrada, erros e artefatos

A API monta a linha de entrada pelo nome de cada campo, na ordem salva com o modelo. A da aula usa `list(d.values())`, em que vale a ordem de chegada dos campos: com os campos invertidos, ela prevê umidade de 2,16 em vez de 72,15 e responde 200. A umidade sai na escala da base, que não informa a unidade (de 61,6 a 82,5 nos 124 meses).

Entrada inválida recebe 400 com a lista do que está errado (campo faltando, campo desconhecido, valor que não é número, lista vazia); na aula, vira 500 com a mensagem da exceção. Se o modelo não carregou, `/saude` e `/prever` respondem 503 com o erro da carga, em vez de a API subir e falhar em cada chamada. A rede fica em `.keras`, ao lado de um joblib com a ordem dos atributos, as padronizações e a data do treino; na aula, modelo e padronizador ficavam soltos, sem a ordem das colunas. O servidor roda sem o `debug=True` da aula.

## Como rodar

```
python humidity_model.py   # treina e salva em models/
python api.py              # sobe em http://127.0.0.1:5000
python client.py           # em outro terminal
```

Exemplo:

```
POST /prever
[{"indice_vegetacao": 354, "capacidade_solo": 684, "concentracao_co2": 3736.3,
  "nivel_nutrientes": 914.09, "indice_fertilizantes": 849.78, "profundidade_raiz": 412.37,
  "radiacao_solar": 889, "precipitacao": 49.81, "estagio_crescimento": 154.92254,
  "historico_rendimento": 245.3}]

200 {"umidade_prevista": [72.15]}
```

O modelo servido é a rede porque o projeto é sobre servir um modelo Keras. Pelo projeto 9, ela perde para as previsões pela estação. Para usar a previsão, eu serviria a climatologia, que erra quase o mesmo que repetir o mesmo mês do ano anterior (3,15 contra 3,06) e não depende de um único ano; bastaria trocar o que `ServedModel` carrega, sem mudar as rotas.

## Referências

- [Flask: testando aplicações](https://flask.palletsprojects.com/en/stable/testing/)
- [Keras: salvar e carregar modelos](https://keras.io/guides/serialization_and_saving/)
