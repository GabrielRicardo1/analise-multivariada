# Projeto 3: expectativa de vida por indicadores da OMS

[English](README.md) · **Português**

Prever a expectativa de vida de um país a partir de mortalidade, vacinação, HIV, escolaridade e outros indicadores da OMS (193 países, 2000 a 2015). O roteiro do curso passa por limpeza, outliers, ausentes, engenharia de atributos, multicolinearidade, seleção de variáveis com Random Forest e cinco versões de regressão linear (referência, Lasso, Ridge, Elastic Net e busca de hiperparâmetro).

A base é a mesma do [projeto 6 do curso de matemática e estatística](https://github.com/GabrielRicardo1/applied-math-statistics/tree/main/projects/06-statistical-modeling), que olhou os coeficientes. Aqui a pergunta é outra: quanto o modelo erra para um país que ele nunca viu.

![Erro por etapa](figures/error-by-step.png)

92% da variância do alvo é diferença entre países, e o teste do curso, com linhas sorteadas, põe anos do mesmo país no treino e no teste. Separando países inteiros (`GroupKFold`), o erro da Random Forest do curso sobe 44%, de 2,04 para 2,93 anos. A regressão linear quase não muda, porque não consegue decorar país.

O filtro de IQR do curso tira 30% da base, quase sempre países grandes ou ricos: o Canadá perde os 16 anos e os Estados Unidos, 15. Nessas linhas, o modelo do curso erra 5,90 anos, contra 4,67 nas que o filtro deixa. Os outliers que atrapalham são dígitos perdidos: a mortalidade adulta do Brasil vai de 172 para 17 e volta para 163, e são 451 casos só nessa variável. O álcool vira 0,01 em 87 países em 2014. Trocar esses valores por ausente, sem apagar linha, mantém 2.928 linhas (o curso fica com 2.023).

- Com 6 variáveis, VIF abaixo de 4 e 2 mil linhas, a regularização não tem o que conter: o Lasso escolhido na validação fica sem penalidade, e o `alpha=1` do curso só piora o Lasso e o Elastic Net. O limite da regressão é a forma da relação, porque o efeito do HIV é logarítmico.
- O modelo final é um gradient boosting. Nos 37 países de teste, ele erra 2,91 anos (R² de 0,917), contra 4,73 da regressão linear na mesma base limpa e 5,07 do modelo do curso.
- 43% da variância do resíduo é o nível médio de cada país, e o resíduo de um ano tem correlação de 0,66 com o do ano seguinte.
- A linha do `new_data.csv` traz `lifestyle = 0,922`, valor abaixo do percentil 1 que quase só existe na base como preenchimento do álcool. Para essa linha, o material prevê 68,1 anos (refazendo o modelo do curso com a base inteira, 68,25); o modelo final prevê 73,8. As observações mais parecidas da base (Maldivas, de 2003 a 2011) ficam entre 72,7 e 77,3 anos.

![Resíduos](figures/residuals.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [life-expectancy.ipynb](life-expectancy.ipynb) | o projeto na ordem das aulas |
| [life_expectancy.py](life_expectancy.py) | leitura, dicionário, limpeza do curso e a minha, divisão por país, VIF, seleção por correlação como etapa de pipeline, checagem de faixa para dados novos |
| [test_life_expectancy.py](test_life_expectancy.py) | testes (reproduz os números do curso, pega o dígito perdido do Brasil, divisão sem país repetido, VIF contra o statsmodels) |
| `data/` | a base do curso e a linha de dados novos |
| `models/final_model.joblib` | gerado pelo notebook na seção 14 (fora do git): o gradient boosting treinado com a base limpa inteira |

## Como rodar

```
pip install -r ../../requirements.txt
python -m pytest
jupyter lab life-expectancy.ipynb
```
