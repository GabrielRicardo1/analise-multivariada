# Projeto 3: expectativa de vida por indicadores socioeconômicos

Prever a expectativa de vida de um país a partir de mortalidade, vacinação, HIV, escolaridade e outros indicadores da OMS (193 países, 2000 a 2015). O roteiro do curso passa por limpeza, outliers, ausentes, engenharia de atributos, multicolinearidade, seleção de variáveis com Random Forest e cinco versões de regressão linear (benchmark, Lasso, Ridge, Elastic Net e busca de hiperparâmetro).

A base é a mesma do [projeto 6 do curso de matemática e estatística](https://github.com/GabrielRicardo1/Applied-Mathematics-and-Statistics-for-Data-Science-Machine-Learning-and-AI/tree/main/projetos/06-modelagem-estatistica), que olhou os coeficientes. Aqui a pergunta é outra: quanto o modelo erra para um país que ele nunca viu.

![Erro por etapa](figuras/erro-por-etapa.png)

O que mudou em relação ao material:

- **O teste do curso mistura anos do mesmo país no treino e no teste.** 92% da variância do alvo é diferença entre países. Separando países inteiros (`GroupKFold`), o erro da Random Forest do curso sobe 44% (de 2,04 para 2,93 anos). A regressão linear quase não muda, porque não consegue decorar país.
- **O filtro de IQR tira 30% da base, e os países que ele tira são justamente os grandes ou ricos.** Canadá perde os 16 anos e os Estados Unidos 15. Nessas linhas, o modelo do curso erra 5,90 anos, contra 4,67 nas que o filtro deixa.
- **Os outliers que atrapalham são dígitos perdidos.** A mortalidade adulta do Brasil vai de 172 para 17 e volta para 163; são 451 casos só nessa variável. O álcool vira 0,01 em 87 países em 2014. Trocar esses valores por ausente, sem apagar linha, mantém 2.928 linhas (o curso fica com 2.023).
- **A regularização não tem o que fazer.** Com 6 variáveis, VIF abaixo de 4 e 2 mil linhas, o Lasso escolhido na validação fica sem penalidade, e o `alpha=1` do curso só piora o Lasso e o Elastic Net. O limite da regressão é a forma da relação: o efeito do HIV é logarítmico.
- **O modelo final é um gradient boosting.** Nos 37 países de teste, ele erra 2,91 anos (R² de 0,917), contra 4,73 da regressão linear na mesma base limpa e 5,07 do modelo do curso.
- **O resíduo é do país.** 43% da variância do resíduo é o nível médio de cada país, e o resíduo de um ano tem correlação de 0,66 com o do ano seguinte.
- **A linha do `novos_dados.csv` traz `lifestyle = 0,922`.** Esse valor fica abaixo do percentil 1 e quase só existe na base como preenchimento do álcool. O curso prevê 68,1 anos para essa linha; o modelo final, 73,8. As observações mais parecidas da base (Maldivas, de 2003 a 2011) ficam entre 72,7 e 77,3 anos.

![Resíduos](figuras/residuos.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [expectativa-de-vida.ipynb](expectativa-de-vida.ipynb) | o projeto na ordem das aulas |
| [expectativa.py](expectativa.py) | leitura, dicionário, limpeza do curso e a minha, divisão por país, VIF, seleção por correlação como etapa de pipeline, checagem de faixa para dados novos |
| [test_expectativa.py](test_expectativa.py) | testes (reproduz os números do curso, pega o dígito perdido do Brasil, divisão sem país repetido, VIF contra o statsmodels) |
| `dados/` | a base do curso e a linha de dados novos |
| `modelos/modelo_final.joblib` | gerado pelo notebook na seção 14 (fora do git): o gradient boosting treinado com a base limpa inteira |

## Como rodar

```
pip install -r ../../requirements.txt
python -m pytest
jupyter lab expectativa-de-vida.ipynb
```
