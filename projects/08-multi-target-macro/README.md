# Project 8: several macroeconomic indicators with multi-target regression

**English** · [Português](README.pt-BR.md)

In the course: predict GDP, inflation and unemployment at the same time from interest rates, the exchange rate and industrial production, on a fictitious dataset of 1,000 rows, with a Random Forest `MultiOutputRegressor`. The stated idea is that the joint model takes advantage of the correlation between the indicators.

Notebook: [multi-target-macro.ipynb](multi-target-macro.ipynb). Generation of the course dataset, multivariate regression, conditional forecasting, the expanding window and the Diebold-Mariano test are in [multitarget.py](multitarget.py), with tests in [test_multitarget.py](test_multitarget.py).

## Part 1: the course dataset

The formula that generates the data is in the material, so the minimum achievable error is known: the noise itself.

| model | GDP | inflation | unemployment |
|---|---|---|---|
| linear regression | +2.6% | -0.3% | +1.3% |
| PLS with 2 components | +5.2% | +7.9% | +31.9% |
| course Random Forest (one per target) | +43.7% | +9.1% | +31.4% |
| Random Forest with 3 outputs | +45.5% | +14.4% | +55.0% |

(Test MSE above the minimum achievable.)

- The course's R² of 0.94 looks high, but the ceiling was 0.96; linear regression reaches the floor.
- `MultiOutputRegressor` trains one model per target and does not use the correlation between them. In linear regression, the joint model and the separate ones are the same.
- The 0.89 to 0.94 correlation between the targets comes entirely from the features: the residuals are uncorrelated (Bartlett, p = 0.91). There is nothing for a joint model to exploit.
- In a simulated version with correlated noise (0.8), predicting jointly is still the same as predicting separately. The gain only appears when one target is already known: knowing inflation cuts 64% of the squared error for GDP, through the conditional mean of the multivariate normal.

![Error above the minimum achievable](figures/error-above-oracle.png)

![Correlation of the targets and of the residuals](figures/target-and-residual-correlation.png)

## Part 2: Banco Central series

IPCA, IBC-Br (the monthly GDP proxy) and the dollar, plus Selic as a feature, from 2003 to October 2026, from the Banco Central SGS (codes 433, 24364, 3698 and 4189). One-month-ahead forecasts with an expanding window, from 2012 to 2026 (178 months), with simple models and without the Focus survey expectations.

- Only inflation is predictable: the VAR(1) with month of the year has 17% less error than the historical mean (Diebold-Mariano, p = 0.001). For activity and the exchange rate, none of the models tested beats the mean with significance (Diebold-Mariano, p above 0.3). The series used are the revised ones, which forecasters at the time did not have yet, so the real error would be larger.
- The VAR, which models the series jointly, does not beat the AR, which models each one alone (2% on IPCA, p = 0.25).
- In sample the other series pass the tests (Granger, Wilks with p = 0.011), but they explain little and do not improve the out-of-sample forecast.
- Same-month shocks have a correlation of at most 0.22. Conditioning on the exchange rate and Selic already observed does not change IPCA, and the small gain for activity comes only from the pandemic months.
- In levels, the series are highly correlated through their trends; in monthly changes, the targets fall between -0.26 and 0.07.

![Forecasts with Banco Central data](figures/bcb-forecast.png)

## References

- [MultiOutputRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.multioutput.MultiOutputRegressor.html) and [RegressorChain](https://scikit-learn.org/stable/modules/generated/sklearn.multioutput.RegressorChain.html) (scikit-learn)
- [VAR in statsmodels](https://www.statsmodels.org/stable/vector_ar.html)
- [SGS, Banco Central do Brasil](https://www3.bcb.gov.br/sgspub/)
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253-263.
- Meese, R. A. and Rogoff, K. (1983). Empirical exchange rate models of the seventies: do they fit out of sample? *Journal of International Economics*, 14(1-2), 3-24.
