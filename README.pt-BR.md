# Análise multivariada de dados

[English](README.md) · **Português**

[![testes](https://github.com/GabrielRicardo1/analise-multivariada/actions/workflows/tests.yml/badge.svg)](https://github.com/GabrielRicardo1/analise-multivariada/actions/workflows/tests.yml)

Anotações e projetos do curso Data Science Para Análise Multivariada de Dados, um dos seis da Formação Cientista de Dados 4.0 da Data Science Academy. Tudo em Python.

Do mesmo jeito que no [curso de matemática e estatística](https://github.com/GabrielRicardo1/applied-math-statistics): sigo o roteiro das aulas, escrevo as técnicas com NumPy, confiro contra o statsmodels e o scikit-learn e aplico em dados de mercado. Os erros que encontrei no material estão resumidos em [Problemas no material](#problemas-no-material) e explicados em cada projeto.

## Projetos

| # | projeto | técnicas | o que saiu dele |
|---|---|---|---|
| 1 | [Análise exploratória de clientes](projects/01-marketing-eda) | limpeza, outliers, KNN, MANOVA, MANCOVA, LDA, importância por permutação, qui-quadrado, regressão logística | Quem mais gasta é quem mais aceita: 73% dos clientes do decil de maior gasto aceitaram alguma campanha, contra 28% na base. Com a renda constante, quem aceita compra mais vinho e carne, escolaridade deixa de importar e estado civil continua importando. A base tinha 41% das datas de cadastro trocadas e 183 clientes duplicados. |
| 2 | [Seleção de modelos com dados anonimizados](projects/02-model-selection) | regressão logística, Naive Bayes, Random Forest, XGBoost, validação cruzada, bootstrap, limiar | As 178 colunas são um sinal (estrutura da base de EEG de crises epilépticas da UCI), e as classes têm a mesma média e diferem na variância. O desvio do trecho sozinho dá AUC de 0,99; 5 atributos de amplitude empatam com o XGBoost de 178 colunas. |
| 3 | [Expectativa de vida por indicadores da OMS](projects/03-life-expectancy) | limpeza, IQR, VIF, Random Forest, regressão linear, Lasso, Ridge, Elastic Net, GridSearch com GroupKFold, gradient boosting, análise de resíduos | A mesma base da OMS do projeto 6 de matemática, agora para previsão. 92% da variância do alvo é diferença entre países, e com linhas sorteadas o erro da Random Forest parece 30% menor (2,04 contra 2,93 anos com países separados). Os outliers que atrapalham são dígitos perdidos. Trocando esses valores por ausente, com log do HIV e gradient boosting, o erro em 37 países nunca vistos cai de 5,07 (modelo do curso) para 2,91 anos; Lasso, Ridge e Elastic Net não ajudam. |
| 4 | [Segmentação da base de clientes](projects/04-customer-segmentation) | K-means, silhueta, estatística gap, mistura gaussiana, bootstrap, decomposição dentro/entre grupos | Os dados têm três grupos de exatamente 33; silhueta, gap e BIC escolhem 2, 3 e 5. A correlação de 0,9 entre as variáveis vem toda das diferenças entre grupos, e o BIC erra por tratar a contagem de chamados como contínua. O cancelamento, tirado do agrupamento, valida os grupos: 3%, 55% e 91%. |
| 5 | [Fatores latentes no comportamento de compra](projects/05-purchase-factor-analysis) | Bartlett, KMO, análise fatorial (eixos principais, varimax), análise paralela de Horn, escores | Só um fator passa do acaso (autovalor 3,99 contra 0,22 a 0,27), e ele é um corte em dois grupos de 250 clientes: cada variável sozinha separa os grupos e dentro deles as correlações somem (KMO abaixo de 0,5). A categoria mais comprada é um código nominal: com outras numerações, a correlação dela com a frequência vai de -0,77 a 0,76. |
| 6 | [PCA em sensores industriais](projects/06-pca-industrial-sensors) | PCA, matriz de covariância, análise paralela, validação cruzada e LOOCV com PCA no pipeline, regressão logística, L1, Random Forest, validação temporal, T² e Q | Na SECOM (1.567 lotes, 590 sensores), a AUC com PCA vai de 0,62 a 0,67 entre 2 e 200 componentes (0,53 com um só), abaixo dos modelos sem PCA (Random Forest 0,76). O PC2 é um relógio do processo (correlação -0,78 com a ordem dos lotes) e, treinando no passado, todos os modelos caem para 0,53 a 0,59 nos lotes seguintes. |
| 7 | [XGBoost para fraude em contas Ethereum](projects/07-ethereum-fraud) | pipeline com transformadores próprios, XGBoost, validação cruzada por grupo, limiar por recall, importância por permutação | O bloco ERC20 vem vazio só nas fraudes e zero só nas legítimas e decide 53% das linhas. Imputado pela média, como no curso, ele vira atalho: com o campo vazio, 1.204 de 1.335 contas legítimas viram fraude. Sem o atalho e avaliando por grupo: AUC de 0,992 e, para pegar 96,7% das fraudes, precisão de 84,8%. |
| 8 | [Vários indicadores macroeconômicos com regressão multi-target](projects/08-multi-target-macro) | regressão multivariada, MultiOutputRegressor, RegressorChain, PLS, Random Forest, média condicional, VAR, Granger, Diebold-Mariano | A base do curso sai de uma fórmula conhecida, então o erro mínimo é calculável: a regressão linear chega nele e a Random Forest fica 44% acima no PIB. A correlação de 0,9 entre os alvos vem toda dos atributos, então prever junto não ganha nada; só ajuda quando os erros são correlacionados e parte dos alvos já é observada. Com IPCA, IBC-Br e dólar do Banco Central, só a inflação é previsível um mês à frente, e o VAR não ganha dos modelos separados. |
| 9 | [Rede neural para a umidade de uma lavoura](projects/09-deep-learning-humidity) | rede densa em Keras, padronização do alvo, avaliação em janelas no tempo, climatologia, ridge | A parte previsível da umidade é a estação. Em 5 janelas de 12 meses, o mesmo mês do ano anterior (MAE de 3,06) e a média de cada mês (3,15) ganham da ridge com atributos (3,45) e da rede com o alvo padronizado (3,99). Sem padronizar o alvo, a rede erra 9,55 no teste de meses sorteados, contra 3,91 de prever a média. |
| 10 | [API para servir a rede do projeto 9](projects/10-api-deep-learning) | Flask, Keras, validação de entrada, testes com o cliente do Flask | A entrada é lida pelo nome dos campos, entrada inválida dá 400 com o motivo e modelo ausente dá 503. Montando a entrada pela ordem dos campos do JSON, como na aula, os mesmos valores em outra ordem dão umidade de 2,16 em vez de 72,15, com resposta 200. |

![Média e desvio por classe no projeto 2](projects/02-model-selection/figures/mean-and-std.png)

![Erro por etapa no projeto 3](projects/03-life-expectancy/figures/error-by-step.png)

![Correlação total e dentro dos grupos no projeto 4](projects/04-customer-segmentation/figures/total-and-within-correlation.png)

![Escores do fator único no projeto 5](projects/05-purchase-factor-analysis/figures/factor-scores.png)

![O segundo componente no tempo no projeto 6](projects/06-pca-industrial-sensors/figures/pc2-over-time.png)

![O atalho do bloco ERC20 no projeto 7](projects/07-ethereum-fraud/figures/erc20-shortcut.png)

![Previsão com dados do Banco Central no projeto 8](projects/08-multi-target-macro/figures/bcb-forecast.png)

![Avaliação no tempo no projeto 9](projects/09-deep-learning-humidity/figures/evaluation-over-time.png)

## Problemas no material

- Projeto 1: datas convertidas sem notar os dois formatos, filtro de outliers que apaga as 24 rendas ausentes antes do KNN, importância por impureza medida no treino (uma coluna de ruído fica em 4º) e teste de hipóteses sobre escolaridade e renda quando a pergunta era o aceite.
- Projeto 2: divisão sem semente (o treino gravado e o carregado têm tamanhos diferentes), "otimização de hiperparâmetros" que só troca o solver e texto da escolha final com números que não batem com as saídas.
- Projeto 3: teste com linhas sorteadas, que põe o mesmo país no treino e no teste, e filtro de IQR que tira 30% da base, quase sempre países grandes ou ricos (nessas linhas o modelo do curso erra 5,90 anos).
- Projeto 4: o comentário fala em 1,5 IQR e o código usa 2,5, `Cancelou` entra no agrupamento e no filtro, e as médias por grupo saem sem as linhas filtradas.
- Projeto 5: o segundo fator é um caso Heywood sobre o código da categoria e só parece pesar 28,5% depois da varimax (3,5% antes); o p-valor 0,0 do Bartlett é o piso do float.
- Projeto 6: sensores e alvo sorteados com `np.random`, sem relação entre eles (acurácia de 0,52, autovalores dentro do acaso).
- Projeto 7: a "AUC de 97%" (0,9728) foi calculada com as classes previstas, e a imputação pela média transforma o bloco ERC20 vazio em marcador de fraude.
- Projeto 8: o texto diz que o `MultiOutputRegressor` aproveita a correlação entre os alvos, mas ele treina um modelo por alvo.
- Projeto 9: alvo sem padronização, data descartada junto com a estação e divisão com meses sorteados.
- Projeto 10: entrada montada pela ordem dos campos do JSON, erro 500 para entrada inválida e servidor com `debug=True`.

## Anotações

| notebook | aulas | o que saiu dele |
|---|---|---|
| [multivariate-sampling](notes/multivariate-sampling.ipynb) | técnicas de amostragem | Com os 17.500 jogadores do FIFA 18 como população e 2.000 amostras de cada técnica: estratificar por setor corta a variância da média de GK diving a 4% da aleatória simples, a sistemática vira estratificação por Overall porque o arquivo vem ordenado, e 350 jogadores sorteados por clube valem 33 sorteados um a um. Amostra desproporcional sem peso distorce a matriz de correlação. |
| [multivariate-tests](notes/multivariate-tests.ipynb) | teste de hipóteses para médias multivariadas, T² de Hotelling, MANOVA, LDA, MANCOVA | Hotelling, MANOVA, MANCOVA e LDA saem do mesmo problema de autovalores e batem com o statsmodels e o scikit-learn. No material, o p-valor para no piso do float, o teste do intercepto foi lido como resultado e "A e C quase não se distinguem" não se sustenta. No BOVA11, o dia da semana não muda o retorno médio, mas a segunda tem o pregão mais calmo e o gap mais arriscado. |
| [multivariate-visualization](notes/multivariate-visualization.ipynb) | dispersão, box plot agrupado, heatmap, swarmplot, coordenadas paralelas, pares, radar, violino, t-SNE | Cada gráfico da aula refeito, com os que distorciam lado a lado (escala do heatmap, radar e violino misturando espécies, t-SNE e perplexidade). Nas 81 ações do Lastro, só pela correlação dos retornos aparecem os blocos de bancos, commodities e economia doméstica. |
| [pca-from-scratch](notes/pca-from-scratch.ipynb) | PCA: covariância, autovalores e autovetores, variância explicada, padronização | PCA com eigh batendo com o sklearn nos 39 componentes com variância. A base que o material chama de quiz de 40 alunos bate com duplicatas de 20 linhas celulares de câncer de pulmão (em 90% das linhas a mais correlacionada é o próprio par). O "77,5+0j" vem de usar eig numa matriz de posto 39, e os 77,5% com 4 componentes caem para 60,6% padronizando. |

O código dos testes fica em [multivariate.py](notes/multivariate.py), com os testes em [test_multivariate.py](notes/test_multivariate.py).

![Gap e amplitude por dia da semana no BOVA11](notes/figures/bova11-monday.png)

![Correlação das 81 ações ordenada por agrupamento](notes/figures/stock-correlation.png)

![Efeito do desenho amostral](notes/figures/design-effect.png)

![PCA do zero](notes/figures/pca-from-scratch.png)

## Dados

Em `notes/data/`:

- `fifa18_players.csv`, `pokemon.csv` e `iris.csv`: as bases do capítulo de visualização (no material, `dataset1` a `dataset3`);
- `lung_cancer_cell_lines.csv`: a base da aula de PCA (no material, `dataset.csv`);
- `bova11.csv`, `daily_prices.csv.gz` e `stocks.csv`: cotações do BOVA11 e preços ajustados de 81 ações, de 2014 a 2026, do [Lastro](https://gabrielricardo1.github.io/lastro/), a plataforma de dados de mercado que montei a partir do COTAHIST da B3.

## Referências

- Hair, J. F., Black, W. C., Babin, B. J. e Anderson, R. E. *Multivariate Data Analysis*. 7ª ed. Pearson.
- Afifi, A., May, S., Donatello, R. e Clark, V. A. *Practical Multivariate Analysis*. Chapman and Hall/CRC.
- Spencer, N. H. *Essentials of Multivariate Data Analysis*. Chapman and Hall/CRC.

## Como rodar

```
python -m venv .venv
.venv\Scripts\activate           # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                 # testes
SLOW_TESTS=1 python -m pytest    # inclui os testes que treinam as redes dos projetos 9 e 10
jupyter lab
```

Para reproduzir os notebooks com as mesmas versões dos pacotes com que rodaram, instale com `pip install -r requirements.txt -c constraints.txt`; o CI continua usando as versões mais recentes.

Os 85 testes, inclusive os que treinam as redes, rodam no GitHub Actions a cada push.

## Licença

Código sob a licença MIT. Os dados de terceiros seguem as licenças das fontes citadas.
