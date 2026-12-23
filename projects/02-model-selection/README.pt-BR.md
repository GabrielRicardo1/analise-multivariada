# Projeto 2: seleção de modelos com dados anonimizados

[English](README.md) · **Português**

Base de 11.500 registros com 178 variáveis anonimizadas e um alvo binário com 20% de positivos. O roteiro do curso compara regressão logística, Naive Bayes, XGBoost e Random Forest, com undersampling, otimização de hiperparâmetros, escolha do modelo e uso num registro novo.

Notebook: [model-selection.ipynb](model-selection.ipynb). Atributos, divisão e bootstrap em [signals.py](signals.py), com testes em [test_signals.py](test_signals.py).

## O que os dados são

As 178 colunas são medidas seguidas de um sinal: cada uma tem correlação de 0,94 com a vizinha, e as linhas desenhadas em ordem são ondas. A estrutura é a da base pública Epileptic Seizure Recognition (UCI): trechos de 1 segundo de eletroencefalograma, com a classe positiva sendo crise epiléptica.

As médias das duas classes são iguais coluna a coluna. O desvio de cada coluna é cerca de cinco vezes maior na classe positiva (341 contra 69, em média), e o desvio mediano de um trecho, seis vezes (277 contra 45). O que separa as classes é o tamanho da oscilação.

![Média e desvio por classe](figures/mean-and-std.png)

## Resultados

| modelo | AUC na validação cruzada |
|---|---|
| Random Forest, 5 atributos de amplitude | 0,997 |
| Random Forest, 178 colunas | 0,995 |
| XGBoost, 178 colunas | 0,994 |
| regressão logística, 5 atributos | 0,993 |
| Naive Bayes, 178 colunas | 0,983 |
| regressão logística, 178 colunas | 0,534 |

- A regressão logística da aula fica no nível de um sorteio porque nenhuma combinação linear das colunas mede amplitude. O Naive Bayes funciona porque estima uma variância por classe.
- O desvio-padrão do trecho, sozinho, tem AUC de 0,99.
- O undersampling não melhora a AUC de nenhum modelo; só desloca as probabilidades. O limiar foi escolhido na validação pelo recall.
- Modelo final: a Random Forest nos 5 atributos, empatada com o XGBoost de 178 colunas pelo bootstrap. No teste: AUC de 0,994, recall de 95%, precisão de 92%. Cada registro original foi cortado em 23 trechos e a base não traz o identificador do registro, então trechos do mesmo registro caem no treino e no teste, e essas métricas devem ser otimistas para registros novos.
- No material: divisão sem semente (o treino gravado e o carregado têm tamanhos diferentes), uma "otimização de hiperparâmetros" que só troca o solver e um texto de escolha final com números que não batem com as saídas.

![Curvas ROC](figures/roc-curves.png)

## Referências

- [Regressão logística (scikit-learn)](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Naive Bayes (scikit-learn)](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [Random Forest (scikit-learn)](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [XGBoost](https://xgboost.readthedocs.io/en/stable)
