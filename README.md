# Análise multivariada de dados

[![testes](https://github.com/GabrielRicardo1/analise-multivariada/actions/workflows/testes.yml/badge.svg)](https://github.com/GabrielRicardo1/analise-multivariada/actions/workflows/testes.yml)

Anotações e projetos do curso Data Science Para Análise Multivariada de Dados, um dos seis da Formação Cientista de Dados 4.0 da Data Science Academy. Tudo em Python.

Do mesmo jeito que no [curso de matemática e estatística](https://github.com/GabrielRicardo1/applied-math-statistics): sigo o roteiro das aulas, escrevo as técnicas com NumPy, confiro contra o statsmodels e o scikit-learn e aplico em dados de mercado. Quando o material tem um erro, ele fica documentado junto com a correção.

## Projetos

| # | projeto | técnicas | o que saiu dele |
|---|---|---|---|
| 1 | [Análise exploratória de clientes](projetos/01-marketing-exploratoria) | limpeza, outliers, KNN, MANOVA, MANCOVA, LDA, importância por permutação, qui-quadrado, regressão logística | 41% das datas de cadastro estavam trocadas, 183 clientes duplicados e o filtro de outliers apagava as rendas ausentes antes do KNN. Uma coluna de ruído fica em 4º na importância do Random Forest. Escolaridade só importa pela renda; estado civil importa mesmo com a renda constante. |
| 2 | [Seleção de modelos com dados anonimizados](projetos/02-selecao-de-modelos) | regressão logística, Naive Bayes, Random Forest, XGBoost, validação cruzada, bootstrap, limiar | As 178 colunas são um sinal (estrutura da base de EEG de crises epilépticas da UCI), e as classes diferem na variância, não na média. O desvio do trecho sozinho dá AUC de 0,99; 5 atributos de amplitude empatam com o XGBoost de 178 colunas. |
| 3 | [Expectativa de vida por indicadores da OMS](projetos/03-expectativa-de-vida) | limpeza, IQR, VIF, Random Forest, regressão linear, Lasso, Ridge, Elastic Net, GridSearch com GroupKFold, gradient boosting, análise de resíduos | A mesma base da OMS do projeto 6 de matemática, agora para previsão: sortear linhas põe o mesmo país no treino e no teste e esconde 44% do erro da Random Forest, e o filtro de IQR tira justamente os países ricos, onde o modelo do curso erra 5,90 anos. Trocando os dígitos perdidos por ausente, com log do HIV e gradient boosting, o erro em 37 países nunca vistos cai de 5,07 para 2,91 anos; Lasso, Ridge e Elastic Net não ajudam. |
| 4 | [Segmentação da base de clientes](projetos/04-segmentacao-clientes) | K-means, silhueta, estatística gap, mistura gaussiana, bootstrap, decomposição dentro/entre grupos | Silhueta, gap e BIC escolhem 2, 3 e 5 grupos; os dados têm três grupos de exatamente 33. A correlação de 0,9 entre as variáveis vem toda das diferenças entre grupos, e o BIC erra por tratar a contagem de chamados como contínua. O cancelamento, tirado do agrupamento, valida os grupos: 3%, 55% e 91%. |
| 5 | [Fatores latentes no comportamento de compra](projetos/05-analise-fatorial-compras) | Bartlett, KMO, análise fatorial (eixos principais, varimax), análise paralela de Horn, escores | Só um fator passa do acaso (autovalor 3,99 contra 0,22 a 0,27), e ele é um corte em dois grupos de 250 clientes: cada variável sozinha separa os grupos e dentro deles as correlações somem (KMO abaixo de 0,5). O segundo fator do curso é um caso Heywood sobre o código da categoria, que só parece pesar 28,5% depois da varimax (3,5% antes). |
| 6 | [PCA em sensores industriais](projetos/06-pca-sensores-industriais) | PCA, matriz de covariância, análise paralela, validação cruzada e LOOCV com PCA no pipeline, regressão logística, L1, Random Forest, validação temporal, T² e Q | O material roda sobre dados sorteados (acurácia 0,52, autovalores dentro do acaso). Na SECOM (1.567 lotes, 590 sensores), qualquer número de componentes fica em AUC 0,67, abaixo dos modelos sem PCA (Random Forest 0,76); o PC2 é um relógio do processo (correlação -0,78 com a ordem dos lotes) e, treinando no passado, todos os modelos caem para 0,53 a 0,59 nos lotes seguintes. |
| 7 | [XGBoost para fraude em contas Ethereum](projetos/07-fraude-ethereum) | pipeline com transformadores próprios, XGBoost, validação cruzada por grupo, limiar por recall, importância por permutação | O bloco ERC20 vem vazio só nas fraudes e zero só nas legítimas (decide 53% das linhas), e a imputação pela média do curso ensina o modelo a usar isso: com o campo vazio, 1.204 de 1.335 contas legítimas viram fraude. A "AUC de 97%" da aula foi calculada com as classes previstas. Sem o atalho e avaliando por grupo: AUC de 0,992 e, para pegar 96,7% das fraudes, precisão de 84,8%. |
| 8 | [Vários indicadores macroeconômicos com regressão multi-target](projetos/08-multi-target-macro) | regressão multivariada, MultiOutputRegressor, RegressorChain, PLS, Random Forest, média condicional, VAR, Granger, Diebold-Mariano | Na base do curso dá para calcular o erro mínimo: a regressão linear chega nele e o Random Forest fica 44% acima no PIB. A correlação de 0,9 entre os alvos vem toda dos atributos, então prever junto não ganha nada; só ajuda quando os erros são correlacionados e parte dos alvos já é observada. Com IPCA, IBC-Br e dólar do Banco Central, só a inflação é previsível um mês à frente, e o VAR não ganha dos modelos separados. |
| 9 | [Rede neural para a umidade de uma lavoura](projetos/09-deep-learning-umidade) | rede densa em Keras, padronização do alvo, avaliação em janelas no tempo, climatologia, ridge | A rede da aula erra 9,55 contra 3,91 de prever a média, porque o alvo não foi padronizado. Em 5 janelas de 12 meses, o mesmo mês do ano anterior (3,06) e a média de cada mês (3,15) ganham da ridge com atributos (3,45) e da rede corrigida (3,99): o previsível é a estação, que a aula descarta junto com a data. |
| 10 | [API para servir a rede do projeto 9](projetos/10-api-deep-learning) | Flask, Keras, validação de entrada, testes com o cliente do Flask | A API da aula monta a entrada pela ordem dos campos do JSON: com os mesmos valores em outra ordem, prevê umidade de 2,16 em vez de 72,15 e responde 200. Aqui a entrada é lida pelo nome, entrada inválida dá 400 com o motivo e modelo ausente dá 503. |

![Média e desvio por classe no projeto 2](projetos/02-selecao-de-modelos/figuras/media-e-desvio.png)

![Erro por etapa no projeto 3](projetos/03-expectativa-de-vida/figuras/erro-por-etapa.png)

![Correlação total e dentro dos grupos no projeto 4](projetos/04-segmentacao-clientes/figuras/correlacao-total-e-intra.png)

![Escores do fator único no projeto 5](projetos/05-analise-fatorial-compras/figuras/escores-do-fator.png)

![O segundo componente no tempo no projeto 6](projetos/06-pca-sensores-industriais/figuras/pc2-no-tempo.png)

![O atalho do bloco ERC20 no projeto 7](projetos/07-fraude-ethereum/figuras/atalho-erc20.png)

![Previsão com dados do Banco Central no projeto 8](projetos/08-multi-target-macro/figuras/previsao-bcb.png)

![Avaliação no tempo no projeto 9](projetos/09-deep-learning-umidade/figuras/avaliacao-no-tempo.png)

## Anotações

| notebook | aulas | o que saiu dele |
|---|---|---|
| [amostragem-multivariada](anotacoes/amostragem-multivariada.ipynb) | técnicas de amostragem | Com os 17.500 jogadores do FIFA 18 como população e 2.000 amostras de cada técnica: estratificar por setor corta a variância da média de GK diving a 4% da aleatória simples, a sistemática vira estratificação por Overall porque o arquivo vem ordenado, e 350 jogadores sorteados por clube valem 33 sorteados um a um. Amostra desproporcional sem peso distorce a matriz de correlação. |
| [testes-multivariados](anotacoes/testes-multivariados.ipynb) | teste de hipóteses para médias multivariadas, T² de Hotelling, MANOVA, LDA, MANCOVA | Hotelling, MANOVA, MANCOVA e LDA saem do mesmo problema de autovalores e batem com o statsmodels e o scikit-learn. No material, o p-valor para no piso do float, o teste do intercepto foi lido como resultado e "A e C quase não se distinguem" não se sustenta. No BOVA11, o dia da semana não muda o retorno médio, mas a segunda tem o pregão mais calmo e o gap mais arriscado. |
| [visualizacao-multivariada](anotacoes/visualizacao-multivariada.ipynb) | dispersão, box plot agrupado, heatmap, swarmplot, coordenadas paralelas, pares, radar, violino, t-SNE | Cada gráfico da aula refeito, com os que distorciam lado a lado (escala do heatmap, radar e violino misturando espécies, t-SNE e perplexidade). Nas 81 ações do Lastro, só pela correlação dos retornos aparecem os blocos de bancos, commodities e economia doméstica. |
| [pca-do-zero](anotacoes/pca-do-zero.ipynb) | PCA: covariância, autovalores e autovetores, variância explicada, padronização | PCA com eigh batendo com o sklearn nos 39 componentes com variância. A base que o material chama de quiz de 40 alunos bate com duplicatas de 20 linhas celulares de câncer de pulmão (em 90% das linhas a mais correlacionada é o próprio par). O "77,5+0j" vem de usar eig numa matriz de posto 39, e os 77,5% com 4 componentes caem para 60,6% padronizando. |

O código dos testes fica em [multivariados.py](anotacoes/multivariados.py), com os testes em [test_multivariados.py](anotacoes/test_multivariados.py).

![Gap e amplitude por dia da semana no BOVA11](anotacoes/figuras/segunda-feira-bova11.png)

![Correlação das 81 ações ordenada por agrupamento](anotacoes/figuras/correlacao-acoes.png)

![Efeito do desenho amostral](anotacoes/figuras/efeito-do-desenho.png)

![PCA do zero](anotacoes/figuras/pca-do-zero.png)

## Dados

Em `anotacoes/dados/`:

- `jogadores_fifa18.csv`, `pokemon.csv` e `iris.csv`: as bases do capítulo de visualização (no material, `dataset1` a `dataset3`);
- `linhas_celulares_pulmao.csv`: a base da aula de PCA (no material, `dataset.csv`);
- `bova11.csv`, `precos_diarios.csv.gz` e `acoes.csv`: cotações do BOVA11 e preços ajustados de 81 ações, de 2014 a 2026, do [Lastro](https://gabrielricardo1.github.io/lastro/), a plataforma de dados de mercado que montei a partir do COTAHIST da B3.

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
TESTES_LENTOS=1 python -m pytest # inclui os testes que treinam as redes dos projetos 9 e 10
jupyter lab
```

Os 85 testes, inclusive os que treinam as redes, rodam no GitHub Actions a cada push.

## Licença

Código sob a licença MIT. Os dados de terceiros seguem as licenças das fontes citadas.
