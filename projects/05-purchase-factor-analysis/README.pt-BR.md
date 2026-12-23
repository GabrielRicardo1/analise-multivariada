# Projeto 5: fatores latentes no comportamento de compra

[English](README.md) · **Português**

Base de 500 clientes de um varejo com cinco métricas: compras por mês, valor médio por compra, categoria mais comprada (código de 1 a 10), tempo médio na loja e uma nota de uso do aplicativo. A pergunta dos gestores: quais dimensões explicam o comportamento de compra. O roteiro do curso é teste de Bartlett, KMO e análise fatorial com varimax, ficando com dois fatores.

Notebook: [purchase-factor-analysis.ipynb](purchase-factor-analysis.ipynb). Bartlett, KMO, extração por eixos principais, varimax, escores e análise paralela em [factor_analysis.py](factor_analysis.py), com testes em [test_factor_analysis.py](test_factor_analysis.py) que conferem tudo contra o factor_analyzer.

## Um fator, e ele é um corte em dois grupos

Bartlett e KMO passam com folga (KMO de 0,91), mas só o primeiro autovalor passa do acaso: 3,99 contra 0,22 a 0,27 dos outros, e o percentil 95 da análise paralela é 1,19. Os escores do fator único não formam um contínuo: são dois blocos de 250 clientes, e o vão entre eles coincide com o código da categoria (1 a 5 de um lado, 6 a 10 do outro).

![Escores do fator único](figures/factor-scores.png)

Cada variável sozinha separa os grupos sem erro (frequência de 1 a 7 contra 8 a 14, valor médio até R$ 274,8 contra a partir de R$ 276,4, e assim por diante). Dentro de cada grupo, as correlações ficam entre -0,11 e 0,09, o KMO cai para menos de 0,5 e a análise paralela não acha fator nenhum: toda a correlação da base vem da diferença entre os grupos.

![Correlação na base e dentro dos grupos](figures/within-group-correlation.png)

## Diferenças para o roteiro do curso

| etapa | no curso | o que encontrei |
|---|---|---|
| número de fatores | dois, pelo gráfico de cotovelo | Kaiser e análise paralela dão um. Com dois, a comunalidade da categoria encosta no teto de 0,995 (caso Heywood), a extração leva 7.304 iterações contra 21 e o modelo tem 1 grau de liberdade. |
| variância do F2 | não calculada | 3,5% antes da rotação. A varimax redistribui e faz parecer 28,5%; a acumulada é a mesma, 79,2%. |
| categoria mais comprada | entra como número e vira o F2, lido como "lealdade a produto ou marca" | É um código nominal. Com outras numerações das mesmas categorias, a correlação com a frequência vai de -0,77 a 0,76. A informação que ela carrega é só "1 a 5 ou 6 a 10". |
| p-valor de Bartlett | 0,0 | Piso do float. O valor é da ordem de 10⁻⁴³⁵, calculado pelo log com a forma integral da gama incompleta. |
| `random.seed(1)` | antes do ajuste | Não tem efeito: a extração é determinística e não usa o módulo `random`. |
| factor_analyzer 0.5.1 | `fit` direto | Quebra no scikit-learn atual (`force_all_finite` foi removido); `factor_analysis.factor_analyzer_compat()` corrige. |

## Resultados

- Um fator explica 74,8% da variância das cinco métricas, com cargas de 0,85 a 0,88 em todas.
- O fator é binário na prática: perfil ocasional (média de 4,2 compras por mês, R$ 160 por compra, 32,5 minutos na loja, nota 3 no app) e frequente (11,1 compras, R$ 385, 90 minutos, nota 8), metade da base cada. As faixas sem sobreposição, os dois grupos de exatamente 250 e a correlação nula dentro deles indicam uma base simulada com dois perfis; em dados reais, o mesmo diagnóstico (escores bimodais, correlação que some dentro dos grupos) apontaria para segmentação ou modelo de classes latentes em vez de análise fatorial.
- Para saber o perfil de um cliente basta qualquer uma das cinco métricas. Dentro de cada perfil elas não têm relação entre si: não existe cliente "mais engajado" dentro do grupo.
- As categorias 1 a 5 são compradas só pelo perfil ocasional e as 6 a 10 só pelo frequente.

![Escolha do número de fatores](figures/choosing-factors.png)

![Cargas com dois fatores e com um](figures/loadings.png)

## Referências

- [factor_analyzer](https://factor-analyzer.readthedocs.io/)
- Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika*, 30, 179-185.
- Hair, J. F., Black, W. C., Babin, B. J. e Anderson, R. E. *Multivariate Data Analysis*. 7ª ed. Pearson. Capítulo 3.
