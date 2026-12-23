# Projeto 8: vários indicadores macroeconômicos com regressão multi-target

[English](README.md) · **Português**

No curso: prever PIB, inflação e desemprego ao mesmo tempo a partir de juros, câmbio e produção industrial, numa base fictícia de 1.000 linhas, com um `MultiOutputRegressor` de Random Forest. A ideia anunciada é que o modelo conjunto aproveite a correlação entre os indicadores.

Notebook: [multi-target-macro.ipynb](multi-target-macro.ipynb). Geração da base do curso, regressão multivariada, previsão condicional, janela expansiva e teste de Diebold-Mariano em [multitarget.py](multitarget.py), com testes em [test_multitarget.py](test_multitarget.py).

## Parte 1: a base do curso

A fórmula que gera os dados está no material, então dá para saber o erro mínimo possível: o próprio ruído.

| modelo | PIB | inflação | desemprego |
|---|---|---|---|
| regressão linear | +2,6% | -0,3% | +1,3% |
| PLS com 2 componentes | +5,2% | +7,9% | +31,9% |
| Random Forest do curso (um por alvo) | +43,7% | +9,1% | +31,4% |
| Random Forest com 3 saídas | +45,5% | +14,4% | +55,0% |

(MSE no teste acima do mínimo possível.)

- O R² de 0,94 do curso parece alto, mas o teto era 0,96; a regressão linear chega no piso.
- O `MultiOutputRegressor` treina um modelo por alvo e não usa a correlação entre eles. Na regressão linear, o modelo conjunto e os separados são o mesmo.
- A correlação de 0,89 a 0,94 entre os alvos vem toda dos atributos: os resíduos não têm correlação (Bartlett, p = 0,91). Não há o que um modelo conjunto aproveitar.
- Numa versão simulada com ruídos correlacionados (0,8), prever junto continua igual a prever separado. O ganho só aparece quando um alvo já é conhecido: saber a inflação corta 64% do erro quadrático do PIB, pela média condicional da normal multivariada.

![Erro acima do mínimo possível](figures/error-above-oracle.png)

![Correlação dos alvos e dos resíduos](figures/target-and-residual-correlation.png)

## Parte 2: séries do Banco Central

IPCA, IBC-Br (prévia mensal do PIB) e dólar, mais a Selic como atributo, de 2003 a outubro de 2026, do SGS do Banco Central (códigos 433, 24364, 3698 e 4189). Previsão um mês à frente com janela expansiva, de 2012 a 2026 (178 meses), com modelos simples e sem as expectativas do Focus.

- Só a inflação é previsível: o VAR(1) com mês do ano erra 17% menos que a média histórica (Diebold-Mariano, p = 0,001). Na atividade e no câmbio, nenhum dos modelos testados ganha da média com significância (Diebold-Mariano, p acima de 0,3). As séries usadas são as revisadas, que quem previa na época ainda não tinha, então o erro real seria maior.
- O VAR, que modela as séries juntas, não ganha do AR, que modela cada uma sozinha (2% no IPCA, p = 0,25).
- Dentro da amostra as outras séries passam nos testes (Granger, Wilks com p = 0,011), mas explicam pouco e não melhoram a previsão fora dela.
- Os choques do mesmo mês têm correlação de no máximo 0,22. Condicionar no câmbio e na Selic já observados não muda o IPCA, e o pequeno ganho na atividade vem só dos meses da pandemia.
- Em nível, as séries têm correlação alta por tendência; em variação mensal, os alvos ficam entre -0,26 e 0,07.

![Previsão com dados do Banco Central](figures/bcb-forecast.png)

## Referências

- [MultiOutputRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.multioutput.MultiOutputRegressor.html) e [RegressorChain](https://scikit-learn.org/stable/modules/generated/sklearn.multioutput.RegressorChain.html) (scikit-learn)
- [VAR no statsmodels](https://www.statsmodels.org/stable/vector_ar.html)
- [SGS, Banco Central do Brasil](https://www3.bcb.gov.br/sgspub/)
- Diebold, F. X. e Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.
- Meese, R. A. e Rogoff, K. (1983). Empirical exchange rate models of the seventies: do they fit out of sample? *Journal of International Economics*, 14(1-2), 3-24.
