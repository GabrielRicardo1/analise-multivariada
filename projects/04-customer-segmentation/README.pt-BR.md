# Projeto 4: segmentação da base de assinantes

[English](README.md) · **Português**

Base fictícia de 99 assinantes com idade, gasto mensal, tempo de assinatura, taxa de uso, chamados no suporte e cancelamento. O roteiro do curso: tratar outliers, olhar a correlação, padronizar, escolher k pelo cotovelo e pela silhueta, rodar o K-means e interpretar os grupos para orientar campanhas de marketing.

Notebook: [customer-segmentation.ipynb](customer-segmentation.ipynb). K-means, silhueta, estatística gap e a decomposição dentro/entre grupos em [segmentation.py](segmentation.py), escritos com NumPy e conferidos contra o scikit-learn em [test_segmentation.py](test_segmentation.py).

## Quantos grupos

| critério | k escolhido |
|---|---|
| cotovelo | 2 ou 3 (ambíguo) |
| silhueta | 2 (0,517 contra 0,448 em k = 3) |
| estatística gap | 3, por pouco |
| mistura gaussiana (BIC), cinco variáveis | 5 |
| mistura gaussiana (BIC), sem a contagem de chamados | 3 |

O BIC escolhe 5 porque um componente pega só os 19 clientes com zero chamado, com variância zero: a contagem discreta tratada como contínua infla a verossimilhança. A silhueta prefere 2 porque um dos grupos está muito longe dos outros dois.

Olhando os dados, são três grupos de exatamente 33 clientes, que no arquivo aparecem em blocos contínuos de linhas. É uma base simulada com três perfis.

![Os três grupos](figures/three-groups.png)

## Resultados

- A correlação de 0,81 a 0,91 entre idade, gasto, tempo e uso vem toda das diferenças entre os grupos: dentro deles fica entre -0,14 e 0,23. Os grupos explicam de 83% a 91% da variância dessas quatro variáveis. Remover variáveis "por serem correlacionadas", como o curso sugere, não se aplica aqui.
- O curso agrupa com a coluna `Cancelou` junto. Tirando ela, a partição é a mesma (ARI = 1), e o cancelamento vira validação externa: 1 em 33, 18 em 33 e 30 em 33 por grupo (qui-quadrado com p = 7 × 10⁻¹²).
- Dentro do grupo do meio, onde metade cancela, nenhuma variável da base distingue quem sai de quem fica (Mann-Whitney com p > 0,13 em todas).
- A versão com 4 grupos só separa 7 clientes com muitos chamados.
- No material: o comentário fala em 1,5 IQR e o código usa 2,5; o filtro inclui `Cancelou`; os 6 "outliers" são só clientes com 5 ou mais chamados; e as médias por grupo são calculadas sem essas linhas, embora o agrupamento use todas.

![Correlação total e dentro dos grupos](figures/total-and-within-correlation.png)

| grupo | perfil | cancelamento |
|---|---|---|
| 0 | 26 anos, R$ 303 por mês, 5,6 meses, uso de 29% | 3% |
| 1 | 39 anos, R$ 690, 15 meses, uso de 62% | 55% |
| 2 | 55 anos, R$ 924, 20 meses, uso de 90% | 91% |

![Perfil e cancelamento por grupo](figures/profile-and-churn.png)

## Referências

- Tibshirani, R., Walther, G. e Hastie, T. (2001). Estimating the number of clusters in a data set via the gap statistic. *Journal of the Royal Statistical Society B*, 63(2), 411-423.
- [K-means (scikit-learn)](https://scikit-learn.org/stable/modules/clustering.html#k-means)
- [Silhueta (scikit-learn)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
