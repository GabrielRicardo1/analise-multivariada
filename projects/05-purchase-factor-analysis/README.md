# Project 5: latent factors in purchasing behavior

**English** · [Português](README.pt-BR.md)

A base of 500 customers of a retailer with five metrics: purchases per month, average value per purchase, most purchased category (a code from 1 to 10), average time in store and an app usage score. The managers' question: which dimensions explain purchasing behavior. The course script is Bartlett's test, KMO and factor analysis with varimax, keeping two factors.

Notebook: [purchase-factor-analysis.ipynb](purchase-factor-analysis.ipynb). Bartlett, KMO, principal axis extraction, varimax, scores and parallel analysis in [factor_analysis.py](factor_analysis.py), with tests in [test_factor_analysis.py](test_factor_analysis.py) that check everything against factor_analyzer.

## One factor, and it is a split into two groups

Bartlett and KMO pass comfortably (KMO of 0.91), but only the first eigenvalue beats chance: 3.99 against 0.22 to 0.27 for the others, and the 95th percentile of the parallel analysis is 1.19. The scores of the single factor do not form a continuum: they are two blocks of 250 customers, and the gap between them coincides with the category code (1 to 5 on one side, 6 to 10 on the other).

![Scores of the single factor](figures/factor-scores.png)

Each variable on its own separates the groups without error (frequency of 1 to 7 against 8 to 14, average value up to R$ 274.8 against R$ 276.4 and up, and so on). Within each group, the correlations stay between -0.11 and 0.09, KMO drops below 0.5 and the parallel analysis finds no factor at all: all the correlation in the base comes from the difference between the groups.

![Correlation in the full base and within the groups](figures/within-group-correlation.png)

## Differences from the course script

| step | in the course | what I found |
|---|---|---|
| number of factors | two, from the elbow plot | Kaiser and parallel analysis give one. With two, the communality of the category hits the 0.995 ceiling (Heywood case), the extraction takes 7,304 iterations against 21 and the model has 1 degree of freedom. |
| variance of F2 | not computed | 3.5% before rotation. Varimax redistributes it and makes it look like 28.5%; the cumulative share is the same, 79.2%. |
| most purchased category | enters as a number and becomes F2, read as "product or brand loyalty" | It is a nominal code. With other numberings of the same categories, its correlation with frequency ranges from -0.77 to 0.76. The only information it carries is "1 to 5 or 6 to 10". |
| Bartlett p-value | 0.0 | Float floor. The value is on the order of 10⁻⁴³⁵, computed on the log scale with the integral form of the incomplete gamma. |
| `random.seed(1)` | before fitting | Has no effect: the extraction is deterministic and does not use the `random` module. |
| factor_analyzer 0.5.1 | `fit` directly | Breaks on current scikit-learn (`force_all_finite` was removed); `factor_analysis.factor_analyzer_compat()` fixes it. |

## Results

- One factor explains 74.8% of the variance of the five metrics, with loadings of 0.85 to 0.88 on all of them.
- In practice the factor is binary: an occasional profile (an average of 4.2 purchases per month, R$ 160 per purchase, 32.5 minutes in store, app score of 3) and a frequent one (11.1 purchases, R$ 385, 90 minutes, score of 8), half of the base each. The non-overlapping ranges, the two groups of exactly 250 and the zero correlation within them point to a simulated base with two profiles; in real data, the same diagnosis (bimodal scores, correlation that vanishes within groups) would point to segmentation or a latent class model instead of factor analysis.
- Any one of the five metrics is enough to know a customer's profile. Within each profile they are unrelated to each other: there is no "more engaged" customer within a group.
- Categories 1 to 5 are bought only by the occasional profile and 6 to 10 only by the frequent one.

![Choosing the number of factors](figures/choosing-factors.png)

![Loadings with two factors and with one](figures/loadings.png)

## References

- [factor_analyzer](https://factor-analyzer.readthedocs.io/)
- Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika*, 30, 179-185.
- Hair, J. F., Black, W. C., Babin, B. J. and Anderson, R. E. *Multivariate Data Analysis*. 7th ed. Pearson. Chapter 3.
