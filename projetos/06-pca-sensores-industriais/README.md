# Projeto 6: PCA em dados de sensores industriais

A proposta do curso é reduzir a dimensão de dados de sensores de máquinas com PCA e usar os componentes para prever falhas. O roteiro: padronização, PCA, matriz de covariância, variância explicada, interpretação dos componentes, número de componentes por validação cruzada e LOOCV, modelo final e deploy.

O material gera os "sensores" com `np.random.randn` e o alvo com `np.random.randint`, sem relação entre eles. Por isso o notebook tem duas partes: o roteiro do curso como está e o mesmo roteiro na SECOM, uma base pública de uma linha de produção de semicondutores (1.567 lotes, 590 sensores, teste de linha passa ou falha, julho a outubro de 2008).

![O segundo componente no tempo](figuras/pc2-no-tempo.png)

O que saiu:

- **O roteiro do curso roda sobre ruído.** A covariância é a identidade, os 8 autovalores ficam dentro da faixa do acaso (análise paralela) e a acurácia vai de 0,50 a 0,54, com 51% de uns no alvo. O "6 componentes é o ideal" é o maior de 8 números ruidosos. Avaliado nos mesmos dados em que foi escolhido, ele chega a p = 0,04 num teste de permutação, um falso positivo em dados sem sinal.
- **Na SECOM há redundância, mas a variância se espalha.** 274 pares de sensores têm correlação acima de 0,95. Mesmo assim, o PC1 explica 5,7%, e são 81 componentes acima do acaso, com 78% da variância.
- **Para prever falha, o PCA atrapalha.** Com o PCA dentro do pipeline e AUC como métrica (a falha é 6,6% dos lotes), qualquer número de componentes fica perto de 0,67. A regressão com todos os sensores chega a 0,69, a L1 a 0,73 e a Random Forest a 0,76. As direções de maior variância não são as da falha.
- **O PC2 é um relógio do processo.** Ele tem correlação de -0,78 com a ordem dos lotes e acompanha a queda da taxa de falha, de 22% em julho para 3% em setembro. Só a ordem do lote já dá AUC de 0,64. Treinando com o passado e testando nos lotes seguintes, todos os modelos caem para 0,53 a 0,59.
- **No monitoramento com T² e Q, o limite decide tudo.** Com o limite tirado dos mesmos lotes do ajuste, quase 100% dos lotes de setembro e outubro viram alarme. Com o limite tirado de lotes separados, quase nenhum vira. A mudança de processo existe (o erro de reconstrução típico fica de 4 a 5 vezes maior), mas não separa as falhas.
- **O LOOCV custa 1.567 ajustes e dá a mesma AUC que 5 dobras.**

![AUC por número de componentes](figuras/auc-por-componentes.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [pca-sensores-industriais.ipynb](pca-sensores-industriais.ipynb) | as duas partes, na ordem das aulas |
| [sensores.py](sensores.py) | dados do curso e da SECOM, pré-processamento, análise paralela, T² e Q, divisão temporal |
| [test_sensores.py](test_sensores.py) | testes (dados do curso iguais aos do material, análise paralela acha os fatores de uma base simulada, autovalores contra o sklearn, propriedades do T² e do Q) |
| `dados/secom.csv.gz` | a SECOM com data, alvo e os 590 sensores numa tabela só |
| `modelos/modelo_final.joblib` | gerado pelo notebook (fora do git): PCA com 15 componentes e regressão logística, com a lista de sensores esperada |

A implementação do PCA com NumPy está nas anotações, em [pca-do-zero](../../anotacoes/pca-do-zero.ipynb).

## Dados

SECOM, do UCI Machine Learning Repository: McCann, M. e Johnston, A. (2008), [SECOM Data Set](https://archive.ics.uci.edu/dataset/179/secom), licença CC BY 4.0. Juntei os dois arquivos originais (sensores e rótulos com data) num CSV comprimido; o rótulo -1/1 virou 0/1 (1 = falha) e os sensores foram nomeados de `s000` a `s589` na ordem do arquivo.

## Como rodar

```
pip install -r ../../requirements.txt
python -m pytest
jupyter lab pca-sensores-industriais.ipynb
```

O notebook leva uns 10 minutos, quase todos no LOOCV.
