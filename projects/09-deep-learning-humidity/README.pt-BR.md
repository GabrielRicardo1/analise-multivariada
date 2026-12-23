# Projeto 9: rede neural para a umidade de uma lavoura

[English](README.md) · **Português**

Base de 124 meses (dezembro de 2012 a março de 2023) com dez medidas da lavoura, como índice de vegetação, nutrientes, radiação solar e precipitação, e a umidade como alvo. O roteiro do curso tira a data, divide os meses 80/20 ao acaso, padroniza os atributos e treina uma rede densa (64, 32 e 16 neurônios, com dropout) por até 100 épocas. O modelo vai para a API do [projeto 10](../10-api-deep-learning).

Notebook: [deep-learning-humidity.ipynb](deep-learning-humidity.ipynb). Dados, rede e janelas de avaliação em [humidity.py](humidity.py), com testes em [test_humidity.py](test_humidity.py) (os que treinam rede rodam com `SLOW_TESTS=1`).

## A rede da aula erra mais que uma constante

A base não informa a unidade da umidade (os valores vão de 61,6 a 82,5, com desvio de 4,4), então os erros abaixo estão em pontos de umidade. Na divisão da aula, com 20% dos meses sorteados para teste, a rede erra 9,55 em média (o material mostra 9,33); prever sempre a média do treino erra 3,91. O alvo, perto de 72, não foi padronizado: a rede começa prevendo perto de zero, com perda de 5.161 na primeira época, e 100 épocas não bastam para chegar ao nível da umidade. Padronizando o alvo, o erro cai para 3,77, praticamente o da média.

![Curva de treino](figures/training-curve.png)

## Avaliação no tempo

Em cinco janelas que avançam no tempo (treina com tudo até a origem, testa nos 12 meses seguintes, de abril de 2018 a março de 2023), as redes com três sementes cada:

![MAE médio por modelo](figures/evaluation-over-time.png)

| previsão | MAE médio nas 5 janelas |
|---|---|
| mesmo mês do ano anterior | 3,06 |
| climatologia (média de cada mês do ano) | 3,15 |
| ridge com atributos e mês | 3,30 |
| ridge com atributos | 3,45 |
| média do treino | 3,59 |
| rede com alvo padronizado | 3,99 |
| rede da aula (alvo sem padronizar) | 25,24 |

- A parte previsível da umidade é a estação: mais úmido em novembro e dezembro, mais seco de junho a setembro. A aula descarta a data logo no início.
- Radiação solar e precipitação têm correlação de cerca de -0,4 com a umidade mesmo sem a estação, mas somadas à climatologia melhoram duas janelas e pioram três. E esses atributos são do mesmo mês da umidade: para prever um mês que ainda não chegou, eles também teriam de ser previstos, problema que a climatologia não tem.
- Com 60 a 110 meses de treino e cerca de 3.300 pesos, a rede ajusta ruído. Mesmo corrigida, erra mais que prever a média, e o resultado muda com a semente (de 3,75 a 4,22).

Em relação ao roteiro do curso, o alvo é padronizado no treino e devolvido à escala original na previsão, a avaliação usa janelas no tempo em vez de meses sorteados, com previsões simples para comparar, e cada número de rede é a média de três sementes. O enunciado fala em rendimento da colheita e irrigação, mas o alvo da base é a umidade, e o rendimento passado é só um atributo.

## Referências

- [Keras: modelos sequenciais](https://keras.io/guides/sequential_model/)
- Hyndman, R. J. e Athanasopoulos, G. *Forecasting: Principles and Practice*. 3ª ed., capítulo 5 (métodos de referência e avaliação em origens móveis). https://otexts.com/fpp3/
