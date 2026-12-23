# Project 1: multivariate exploratory analysis of customers

**English** · [Português](README.pt-BR.md)

A base of 2,237 customers of a food retailer, with income, household, education, spending in six categories and the response to six marketing campaigns. The question: who accepts the campaigns, and what should the marketing team do with that.

Notebook: [marketing-eda.ipynb](marketing-eda.ipynb). Cleaning and features in [customers.py](customers.py), with tests in [test_customers.py](test_customers.py).

## Cleaning and choices

916 signup dates (41%) were month/day/year values read as year/month/day, which created customers who signed up in 2001; once fixed, they fall in the same range as the others (Jul/2012 to Jun/2014). 183 customers appear twice, with different IDs and every other column equal. The course's outlier filter, `(x >= inf) & (x <= sup)`, also drops the 24 missing incomes, and the KNN imputation that comes next is left with nothing to impute; I removed only the income of 666,666 and imputed the missing ones with KNN on the spending profile. Age, which the course computes with `datetime.now().year`, is measured here at the date of the last signup.

In the Random Forest impurity importance, computed on the training data as in the course, a column of pure noise ranks 4th, above every binary variable. With permutation importance on the test set, what remains is total spending, website visits and tenure. In the hypothesis test, the course compares income between customers "with" and "without a degree", but the category translated as "Ensino Médio" (high school) is the 2n Cycle of the original data, a master's level, and the business question is about education and acceptance.

## Results

- The top 10% spenders accept campaigns 2.6 times more often than average (73% against 28%).
- Even after accounting for income, those who accept have a different basket: more wine, meat and other items, less fish, fruit and sweets (MANCOVA, p on the order of 10⁻²⁷).
- Education is associated with acceptance (from 12% to 32%), but the effect disappears once income enters the model (p = 0.67).
- Marital status matters even with income held constant: single and widowed customers have 43% and 52% higher odds of accepting than married ones.

![Acceptance by decile](figures/acceptance-by-decile.png)

![Spending profile](figures/spending-profile-lda.png)

![Feature importance](figures/feature-importance.png)
