# Projeto 1: análise exploratória multivariada de clientes

Base de 2.237 clientes de um varejo de alimentos, com renda, família, escolaridade, gasto em seis categorias e a resposta a seis campanhas de marketing. A pergunta: quem aceita as campanhas, e o que a área de marketing deve fazer com isso.

Notebook: [analise-exploratoria-marketing.ipynb](analise-exploratoria-marketing.ipynb). Limpeza e atributos em [clientes.py](clientes.py), com testes em [test_clientes.py](test_clientes.py).

## O que mudou em relação ao roteiro do curso

| etapa | no curso | o que encontrei |
|---|---|---|
| datas de cadastro | convertidas direto | 916 datas (41%) eram mês/dia/ano lidos como ano/mês/dia e criavam clientes cadastrados em 2001. Corrigidas, caem no mesmo intervalo das outras (jul/2012 a jun/2014). |
| duplicados | não tratados | 183 clientes repetidos com IDs diferentes e todas as outras colunas iguais. |
| outliers | 8 rendas removidas pelo IQR | O filtro `(x >= inf) & (x <= sup)` também apaga as 24 rendas ausentes, e a imputação por KNN que vem depois não imputa nada. Removi só o 666.666 e imputei com KNN usando o perfil de consumo. |
| idade | `datetime.now().year` | A idade mudava conforme o ano em que o notebook roda. Medida na data do último cadastro. |
| variáveis relevantes | importância por impureza do Random Forest, no treino | Uma coluna de ruído puro fica em 4º lugar, acima de todas as variáveis binárias. Pela permutação no teste, sobram gasto total, visitas ao site e tempo de casa. |
| teste de hipóteses | Shapiro e Mann-Whitney da renda entre "com" e "sem graduação" | A categoria traduzida como "Ensino Médio" é a 2n Cycle da base original, nível de mestrado. E a pergunta testada (escolaridade e renda) não era a do negócio (escolaridade e aceite). |

## Resultados

- Os 10% que mais gastam aceitam campanhas 2,6 vezes mais que a média (73% contra 28%).
- Mesmo descontada a renda, quem aceita tem outra cesta: mais vinho, carne e outros itens, menos peixe, frutas e doces (MANCOVA, p da ordem de 10⁻²⁷).
- Escolaridade está associada ao aceite (de 12% a 32%), mas o efeito some quando a renda entra no modelo (p = 0,67).
- Estado civil importa mesmo com a renda constante: solteiros e viúvos têm chance 40% a 50% maior de aceitar que casados.

![Aceite por decil](figuras/aceite-por-decil.png)

![Perfil de gasto](figuras/perfil-gasto-lda.png)

![Importância das variáveis](figuras/importancia-variaveis.png)
