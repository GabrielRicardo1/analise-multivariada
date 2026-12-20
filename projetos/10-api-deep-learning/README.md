# Projeto 10: API para servir a rede do projeto 9

O roteiro do curso é um `app.py` em Flask que carrega o modelo e o padronizador salvos no [projeto 9](../09-deep-learning-umidade) e expõe uma rota `/predict`, mais um `cliente.py` que manda um registro em JSON. Refiz os dois, com o modelo treinado de novo a partir do projeto 9 em vez de reaproveitar o `.keras` do material.

- [modelo_umidade.py](modelo_umidade.py): treina a rede do projeto 9 (alvo padronizado) com os 124 meses e salva em `modelos/` a rede (`.keras`) e um joblib com a ordem dos atributos e as duas padronizações;
- [api.py](api.py): `GET /saude` e `POST /prever`;
- [cliente.py](cliente.py): exemplo de chamada;
- [test_api.py](test_api.py): testes com o cliente de teste do Flask, sem subir servidor. As rotas são testadas com um modelo linear no lugar da rede; um teste a mais, com `TESTES_LENTOS=1`, treina a rede, salva, carrega e confere a previsão pela API;
- [demonstracao-api.ipynb](demonstracao-api.ipynb): as rotas funcionando e as diferenças para a aula.

## O que mudou em relação ao roteiro do curso

| ponto | na aula | aqui |
|---|---|---|
| montagem da entrada | `list(d.values())`: vale a ordem em que os campos chegam | Pelo nome, na ordem salva com o modelo. Com os campos invertidos, a versão da aula prevê umidade de 2,16 em vez de 72,15 e responde 200. |
| entrada inválida | vira 500 com a mensagem da exceção | 400 com a lista do que está errado (campo faltando, campo desconhecido, valor que não é número, lista vazia). |
| modelo não carregado | a API sobe e falha em cada chamada | `/saude` e `/prever` respondem 503 com o erro da carga. |
| artefatos | modelo e padronizador soltos, sem a ordem das colunas | Rede em `.keras` e um joblib com a ordem dos atributos, as padronizações e a data do treino. |
| servidor | `debug=True` | Sem modo debug. |

## Como rodar

```
python modelo_umidade.py   # treina e salva em modelos/
python api.py              # sobe em http://127.0.0.1:5000
python cliente.py          # em outro terminal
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

O modelo servido é a rede porque o projeto é sobre servir um modelo Keras. Pelo projeto 9, ela não ganha de prever a média de cada mês; para usar a previsão de verdade, bastaria trocar o que `ModeloServido` carrega, sem mudar as rotas.

## Referências

- [Flask: testando aplicações](https://flask.palletsprojects.com/en/stable/testing/)
- [Keras: salvar e carregar modelos](https://keras.io/guides/serialization_and_saving/)
