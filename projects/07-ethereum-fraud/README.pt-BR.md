# Projeto 7: XGBoost para fraude em contas Ethereum

[English](README.md) · **Português**

Base [Ethereum Fraud Detection](https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset) do Kaggle: 9.841 endereços com contagens, intervalos e valores das transações em ether e em tokens ERC20, 22% marcados como fraude. O roteiro do curso monta um pipeline de pré-processamento com classes próprias (seleção de colunas, imputação pela média, padronização), treina um XGBoost, mede a AUC no teste e classifica uma conta nova com o modelo salvo.

Notebook: [ethereum-fraud.ipynb](ethereum-fraud.ipynb). Dados, grupos e pipeline em [fraud.py](fraud.py), com testes em [test_fraud.py](test_fraud.py).

## O atalho do bloco ERC20

A base junta três coletas (duas de contas legítimas e uma de fraudes), e cada uma gravou "sem tokens" de um jeito: as 829 contas com o bloco ERC20 vazio são todas fraude, as 4.399 com zero são todas legítimas. Só isso decide 53% das linhas. A imputação pela média do curso transforma o vazio num valor que nenhuma conta real tem, e o modelo aprende que ele é fraude: trocando o zero por vazio nas contas legítimas do teste, 1.204 de 1.335 passam a ser marcadas como fraude.

![O atalho do bloco ERC20](figures/erc20-shortcut.png)

## Onde o roteiro do curso muda

| etapa | no curso | o que encontrei |
|---|---|---|
| métrica | "AUC de 97,28%" (0,9728) | Calculada com as classes previstas no lugar das probabilidades, o que dá a média de sensibilidade e especificidade no limiar 0,5. Com as probabilidades, 0,998. |
| bloco ERC20 vazio | imputado pela média | Vazio só nas fraudes e zero só nas legítimas. O pipeline troca o vazio por zero (`ERC20MissingAsZero`), e a conta sem token fica igual nas duas classes. |
| linhas repetidas | divisão aleatória | 553 linhas são cópias de outras, a maior parte contas de fraude sem nenhuma transação; 168 linhas do teste tinham cópia no treino. 25 endereços aparecem duas vezes. A avaliação é por grupo. |
| padronização | antes do XGBoost | Não ajuda árvores (AUC 0,9979 com, 0,9976 sem). Saiu. |
| limiar | 0,5 | Escolhido na validação cruzada do treino para pegar 95% das fraudes. |
| conta nova | classificada como "não fraude" | É uma linha da própria base, no treino. Serve só para testar o caminho do modelo salvo. |

## Resultados

| modelo (validação cruzada por grupo no treino) | AUC | precisão média | AUC nas contas com tokens e transações |
|---|---|---|---|
| regressão logística (log nos valores) | 0,953 | 0,834 | 0,946 |
| árvore de profundidade 3 | 0,827 | 0,688 | 0,846 |
| XGBoost | 0,990 | 0,969 | 0,993 |
| XGBoost com o atalho ERC20 | 0,998 | 0,993 | 0,992 |

- Na parte difícil da base, o XGBoost tem AUC de 0,993 contra 0,946 da regressão logística. O atalho não muda nada ali; o ganho dele vem só das linhas que a coleta já decide.
- No teste (grupos que o modelo nunca viu): AUC de 0,992; com o limiar da validação, recall de 96,7% e precisão de 84,8%. Cerca de 15% dos alertas serão contas legítimas. Como as fraudes vieram de outra coleta, e há mais marcas disso além do bloco ERC20 (1.818 contas legítimas receberam exatamente 101 ou 2.001 ether, valor que nenhuma fraude tem), esses números valem para esta base; numa carteira real, o modelo precisa ser validado com contas coletadas do mesmo jeito.
- Os sinais mais fortes são de quantos endereços a conta recebe (mediana de 5 nas fraudes, 2 nas legítimas) e quanto tempo fica ativa: 61% das fraudes duram de 1 a 60 dias, contra 12% das legítimas.

![Tempo de vida das contas](figures/account-lifetime.png)

## Referências

- [Ethereum Fraud Detection Dataset (Kaggle)](https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset)
- [Ethereum](https://ethereum.org/en/)
- [XGBoost](https://xgboost.readthedocs.io/en/stable/)
- [Pipeline e transformadores próprios (scikit-learn)](https://scikit-learn.org/stable/modules/compose.html)
