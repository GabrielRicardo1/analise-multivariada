# Projeto 1: análise exploratória multivariada de clientes

[English](README.md) · **Português**

Base de 2.237 clientes de um varejo de alimentos, com renda, família, escolaridade, gasto em seis categorias e a resposta a seis campanhas de marketing. A pergunta: quem aceita as campanhas, e o que a área de marketing deve fazer com isso.

Notebook: [marketing-eda.ipynb](marketing-eda.ipynb). Limpeza e atributos em [customers.py](customers.py), com testes em [test_customers.py](test_customers.py).

## Limpeza e escolhas

916 datas de cadastro (41%) estavam em mês/dia/ano lidas como ano/mês/dia e criavam clientes cadastrados em 2001; corrigidas, caem no mesmo intervalo das outras (jul/2012 a jun/2014). 183 clientes aparecem repetidos, com IDs diferentes e todas as outras colunas iguais. O filtro de outliers da aula, `(x >= inf) & (x <= sup)`, também apaga as 24 rendas ausentes, e a imputação por KNN que vem depois fica sem nada para imputar; removi só a renda de 666.666 e imputei as ausentes com KNN usando o perfil de consumo. A idade, que a aula calcula com `datetime.now().year`, aqui é medida na data do último cadastro.

Na importância por impureza da Random Forest, calculada no treino como na aula, uma coluna de ruído puro fica em 4º lugar, acima de todas as variáveis binárias. Pela permutação no teste, sobram gasto total, visitas ao site e tempo de casa. No teste de hipóteses, a aula compara a renda entre "com" e "sem graduação", mas a categoria traduzida como "Ensino Médio" é a 2n Cycle da base original, nível de mestrado, e a pergunta do negócio é sobre escolaridade e aceite.

## Resultados

- Os 10% que mais gastam aceitam campanhas 2,6 vezes mais que a média (73% contra 28%).
- Mesmo descontada a renda, quem aceita tem outra cesta: mais vinho, carne e outros itens, menos peixe, frutas e doces (MANCOVA, p da ordem de 10⁻²⁷).
- Escolaridade está associada ao aceite (de 12% a 32%), mas o efeito some quando a renda entra no modelo (p = 0,67).
- Estado civil importa mesmo com a renda constante: solteiros e viúvos têm chance 43% e 52% maior de aceitar que casados.

![Aceite por decil](figures/acceptance-by-decile.png)

![Perfil de gasto](figures/spending-profile-lda.png)

![Importância das variáveis](figures/feature-importance.png)
