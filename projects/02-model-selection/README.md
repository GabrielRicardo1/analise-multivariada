# Project 2: model selection with anonymized data

**English** · [Português](README.pt-BR.md)

A dataset of 11,500 records with 178 anonymized variables and a binary target with 20% positives. The course outline compares logistic regression, Naive Bayes, XGBoost and Random Forest, with undersampling, hyperparameter tuning, model choice and use on a new record.

Notebook: [model-selection.ipynb](model-selection.ipynb). Features, split and bootstrap in [signals.py](signals.py), with tests in [test_signals.py](test_signals.py).

## What the data is

The 178 columns are consecutive measurements of a signal: each one has a correlation of 0.94 with its neighbor, and the rows plotted in order are waves. The structure is that of the public Epileptic Seizure Recognition dataset (UCI): 1-second segments of electroencephalogram, with the positive class being an epileptic seizure.

The means of the two classes are equal column by column. The standard deviation of each column is about five times larger in the positive class (341 against 69, on average), and the median standard deviation of a segment, six times (277 against 45). What separates the classes is the size of the oscillation.

![Mean and standard deviation by class](figures/mean-and-std.png)

## Results

| model | cross-validated AUC |
|---|---|
| Random Forest, 5 amplitude features | 0.997 |
| Random Forest, 178 columns | 0.995 |
| XGBoost, 178 columns | 0.994 |
| logistic regression, 5 features | 0.993 |
| Naive Bayes, 178 columns | 0.983 |
| logistic regression, 178 columns | 0.534 |

- The course's logistic regression performs at the level of a coin flip because no linear combination of the columns measures amplitude. Naive Bayes works because it estimates one variance per class.
- The standard deviation of the segment alone has an AUC of 0.99.
- Undersampling does not improve the AUC of any model; it only shifts the probabilities. The threshold was chosen on the validation set based on recall.
- Final model: the Random Forest on the 5 features, tied with the 178-column XGBoost according to the bootstrap. On the test set: AUC of 0.994, recall of 95%, precision of 92%. Each original recording was cut into 23 segments and the data does not include the recording identifier, so segments of the same recording end up in both training and test, and these metrics are likely optimistic for new recordings.
- In the course material: a split without a seed (the saved and the loaded training sets have different sizes), a "hyperparameter tuning" that only changes the solver, and a final-choice write-up with numbers that do not match the outputs.

![ROC curves](figures/roc-curves.png)

## References

- [Logistic regression (scikit-learn)](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Naive Bayes (scikit-learn)](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [Random Forest (scikit-learn)](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [XGBoost](https://xgboost.readthedocs.io/en/stable)
