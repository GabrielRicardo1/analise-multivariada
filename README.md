# Multivariate data analysis

**English** · [Português](README.pt-BR.md)

[![tests](https://github.com/GabrielRicardo1/analise-multivariada/actions/workflows/tests.yml/badge.svg)](https://github.com/GabrielRicardo1/analise-multivariada/actions/workflows/tests.yml)

Notes and projects from the course Data Science for Multivariate Data Analysis, one of the six in Data Science Academy's Data Scientist 4.0 program. Everything is in Python. The notebooks and charts are in Portuguese.

Same approach as in the [math and statistics course](https://github.com/GabrielRicardo1/applied-math-statistics): I follow the lessons, write the techniques with NumPy, check them against statsmodels and scikit-learn, and apply them to market data. Each project README explains where its version departs from the course material; there is a short summary in [Notes on the course material](#notes-on-the-course-material).

## Projects

| # | project | what it found | techniques |
|---|---|---|---|
| 1 | [Exploratory analysis of customers](projects/01-marketing-eda) | The biggest spenders are the ones who accept the most: 73% of customers in the top spending decile accepted some campaign, against 28% in the whole base. Holding income constant, those who accept buy more wine and meat, education stops mattering and marital status still matters. 41% of the signup dates in the data were swapped and 183 customers were duplicated. | cleaning, outliers, KNN, MANOVA, MANCOVA, LDA, permutation importance, chi-square, logistic regression |
| 2 | [Model selection with anonymized data](projects/02-model-selection) | The 178 columns are a signal (the structure of the UCI epileptic seizure EEG dataset), and the classes have the same mean and differ in variance. The standard deviation of the segment alone gives an AUC of 0.99; 5 amplitude features tie with the 178-column XGBoost. | logistic regression, Naive Bayes, Random Forest, XGBoost, cross-validation, bootstrap, threshold |
| 3 | [Life expectancy from WHO indicators](projects/03-life-expectancy) | The same WHO dataset as project 6 of the math course, now for prediction. 92% of the target's variance is differences between countries, and with shuffled rows the Random Forest error looks 30% smaller (2.04 against 2.93 years with countries kept apart). The outliers that cause trouble are lost digits. Replacing those values with missing, with the log of HIV and gradient boosting, the error on 37 unseen countries falls from 5.07 (the original model) to 2.91 years; Lasso, Ridge and Elastic Net do not help. | cleaning, IQR, VIF, Random Forest, linear regression, Lasso, Ridge, Elastic Net, GridSearch with GroupKFold, gradient boosting, residual analysis |
| 4 | [Customer base segmentation](projects/04-customer-segmentation) | The data has three groups of exactly 33; silhouette, gap and BIC pick 2, 3 and 5. The 0.9 correlation between the variables comes entirely from differences between groups, and BIC gets it wrong by treating the support ticket count as continuous. Churn, left out of the clustering, validates the groups: 3%, 55% and 91%. | K-means, silhouette, gap statistic, Gaussian mixture, bootstrap, within/between-group decomposition |
| 5 | [Latent factors in purchase behavior](projects/05-purchase-factor-analysis) | Only one factor beats chance (eigenvalue 3.99 against 0.22 to 0.27), and it is a split into two groups of 250 customers: each variable alone separates the groups, and within them the correlations vanish (KMO below 0.5). The most purchased category is a nominal code: with other numberings, its correlation with frequency ranges from -0.77 to 0.76. | Bartlett, KMO, factor analysis (principal axis, varimax), Horn's parallel analysis, scores |
| 6 | [PCA on industrial sensors](projects/06-pca-industrial-sensors) | On SECOM (1,567 lots, 590 sensors), the AUC with PCA goes from 0.62 to 0.67 between 2 and 200 components (0.53 with a single one), below the models without PCA (Random Forest 0.76). PC2 is a process clock (correlation of -0.78 with the lot order) and, training on the past, every model drops to 0.53 to 0.59 on the following lots. | PCA, covariance matrix, parallel analysis, cross-validation and LOOCV with PCA in the pipeline, logistic regression, L1, Random Forest, time-based validation, T² and Q |
| 7 | [XGBoost for fraud in Ethereum accounts](projects/07-ethereum-fraud) | The ERC20 block is empty only for frauds and zero only for legitimate accounts, and it decides 53% of the rows. Imputed with the mean, as in the course, it becomes a shortcut: with the field empty, 1,204 of 1,335 legitimate accounts become fraud. Without the shortcut and evaluating by group: AUC of 0.992 and, to catch 96.7% of the frauds, precision of 84.8%. | pipeline with custom transformers, XGBoost, group cross-validation, threshold by recall, permutation importance |
| 8 | [Several macroeconomic indicators with multi-target regression](projects/08-multi-target-macro) | Linear regression reaches the minimum error, which can be computed because the course data comes from a known formula, and Random Forest stays 44% above it on GDP. The 0.9 correlation between the targets comes entirely from the features, so predicting them jointly gains nothing; it only helps when the errors are correlated and some of the targets are already observed. With IPCA, IBC-Br and the dollar from the Central Bank, only inflation is predictable one month ahead, and VAR does not beat the separate models. | multivariate regression, MultiOutputRegressor, RegressorChain, PLS, Random Forest, conditional mean, VAR, Granger, Diebold-Mariano |
| 9 | [Neural network for the humidity of a farm](projects/09-deep-learning-humidity) | The predictable part of humidity is the season. Over 5 windows of 12 months, the same month of the previous year (MAE of 3.06) and the mean of each month (3.15) beat ridge with features (3.45) and the network with a standardized target (3.99). Without standardizing the target, the network's error is 9.55 on the shuffled-month test, against 3.91 for predicting the mean. | dense network in Keras, target standardization, rolling time-window evaluation, climatology, ridge |
| 10 | [API to serve the project 9 network](projects/10-api-deep-learning) | The input is read by field name, invalid input returns 400 with the reason and a missing model returns 503. Building the input from the order of the JSON fields, as in the lesson, the same values in another order give a humidity of 2.16 instead of 72.15, with a 200 response. | Flask, Keras, input validation, tests with the Flask client |

![Mean and standard deviation by class in project 2](projects/02-model-selection/figures/mean-and-std.png)

![Error by step in project 3](projects/03-life-expectancy/figures/error-by-step.png)

![Total and within-group correlation in project 4](projects/04-customer-segmentation/figures/total-and-within-correlation.png)

![Scores of the single factor in project 5](projects/05-purchase-factor-analysis/figures/factor-scores.png)

![The second component over time in project 6](projects/06-pca-industrial-sensors/figures/pc2-over-time.png)

![The ERC20 block shortcut in project 7](projects/07-ethereum-fraud/figures/erc20-shortcut.png)

![Forecast with Central Bank data in project 8](projects/08-multi-target-macro/figures/bcb-forecast.png)

![Evaluation over time in project 9](projects/09-deep-learning-humidity/figures/evaluation-over-time.png)

## Notes on the course material

Two course datasets are not what the material describes: the anonymized data in project 2 has the structure of the UCI epileptic seizure EEG set, and the sensors in project 6 are random numbers with no relation to the target. In the other projects the changes are in the method, such as splits that keep a whole country or period on one side (projects 3 and 9), an imputation that does not create a fraud marker (project 7) and an API that reads the input by field name (project 10). Each project README has the details.

## Notes

| notebook | lessons | what came out of it |
|---|---|---|
| [multivariate-sampling](notes/multivariate-sampling.ipynb) | sampling techniques | With the 17,500 FIFA 18 players as the population and 2,000 samples from each technique: stratifying by position cuts the variance of the mean GK diving to 4% of simple random sampling, systematic sampling turns into stratification by Overall because the file comes sorted, and 350 players drawn by club are worth 33 drawn one by one. A disproportionate sample without weights distorts the correlation matrix. |
| [multivariate-tests](notes/multivariate-tests.ipynb) | hypothesis tests for multivariate means, Hotelling's T², MANOVA, LDA, MANCOVA | Hotelling, MANOVA, MANCOVA and LDA come from the same eigenvalue problem and match statsmodels and scikit-learn. In the material, the p-value stops at the float floor, the intercept test was read as a result, and "A and C are barely distinguishable" does not hold. On BOVA11, the day of the week does not change the mean return, but Monday has the calmest session and the riskiest gap. |
| [multivariate-visualization](notes/multivariate-visualization.ipynb) | scatter, grouped box plot, heatmap, swarmplot, parallel coordinates, pair plot, radar, violin, t-SNE | Every chart from the lesson redone, with the misleading ones side by side (heatmap scale, radar and violin mixing species, t-SNE and perplexity). On the 81 stocks from Lastro, the correlation of returns alone reveals the blocks of banks, commodities and the domestic economy. |
| [pca-from-scratch](notes/pca-from-scratch.ipynb) | PCA: covariance, eigenvalues and eigenvectors, explained variance, standardization | PCA with eigh matching sklearn on the 39 components with variance. The data the material calls a quiz of 40 students matches duplicates of 20 lung cancer cell lines (in 90% of the rows the most correlated row is its own pair). The "77.5+0j" comes from using eig on a rank-39 matrix, and the 77.5% with 4 components drops to 60.6% after standardizing. |

The code for the tests is in [multivariate.py](notes/multivariate.py), with the tests in [test_multivariate.py](notes/test_multivariate.py).

![Gap and range by day of the week on BOVA11](notes/figures/bova11-monday.png)

![Correlation of the 81 stocks ordered by clustering](notes/figures/stock-correlation.png)

![Effect of the sampling design](notes/figures/design-effect.png)

![PCA from scratch](notes/figures/pca-from-scratch.png)

## Data

In `notes/data/`:

- `fifa18_players.csv`, `pokemon.csv` and `iris.csv`: the datasets from the visualization chapter (`dataset1` to `dataset3` in the material);
- `lung_cancer_cell_lines.csv`: the dataset from the PCA lesson (`dataset.csv` in the material);
- `bova11.csv`, `daily_prices.csv.gz` and `stocks.csv`: BOVA11 quotes and adjusted prices of 81 stocks, from 2014 to 2026, from [Lastro](https://gabrielricardo1.github.io/lastro/), the market data platform I built from B3's COTAHIST files.

## References

- Hair, J. F., Black, W. C., Babin, B. J. and Anderson, R. E. *Multivariate Data Analysis*. 7th ed. Pearson.
- Afifi, A., May, S., Donatello, R. and Clark, V. A. *Practical Multivariate Analysis*. Chapman and Hall/CRC.
- Spencer, N. H. *Essentials of Multivariate Data Analysis*. Chapman and Hall/CRC.

## How to run

```
python -m venv .venv
.venv\Scripts\activate           # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                 # tests
SLOW_TESTS=1 python -m pytest    # includes the tests that train the networks of projects 9 and 10
jupyter lab
```

To reproduce the notebooks with the same package versions they were run with, install with `pip install -r requirements.txt -c constraints.txt`; the CI keeps using the latest versions.

All 85 tests, including the ones that train the networks, run on GitHub Actions on every push.

## License

Code under the MIT license. Third-party data follows the licenses of the cited sources.
