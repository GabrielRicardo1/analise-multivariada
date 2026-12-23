# Project 7: XGBoost for fraud in Ethereum accounts

**English** · [Português](README.pt-BR.md)

Kaggle's [Ethereum Fraud Detection](https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset) dataset: 9,841 addresses with counts, intervals and values of the transactions in ether and in ERC20 tokens, 22% flagged as fraud. The course script builds a preprocessing pipeline with custom classes (column selection, mean imputation, standardization), trains an XGBoost, measures the AUC on the test set and classifies a new account with the saved model.

Notebook: [ethereum-fraud.ipynb](ethereum-fraud.ipynb). Data, groups and pipeline in [fraud.py](fraud.py), with tests in [test_fraud.py](test_fraud.py).

## The ERC20 block shortcut

The dataset merges three collections (two of legitimate accounts and one of frauds), and each recorded "no tokens" in its own way: the 829 accounts with an empty ERC20 block are all fraud, the 4,399 with zero are all legitimate. That alone decides 53% of the rows. The course's mean imputation turns the empty block into a value no real account has, and the model learns that it means fraud: replacing the zero with an empty block in the legitimate accounts of the test set, 1,204 of 1,335 become flagged as fraud.

![The ERC20 block shortcut](figures/erc20-shortcut.png)

## Where the course script changes

| step | in the course | what I found |
|---|---|---|
| metric | "AUC of 97.28%" (0.9728) | Computed with the predicted classes instead of the probabilities, which gives the mean of sensitivity and specificity at the 0.5 threshold. With the probabilities, 0.998. |
| empty ERC20 block | mean imputation | Empty only in frauds and zero only in legitimate accounts. The pipeline replaces the empty block with zero (`ERC20MissingAsZero`), and an account without tokens looks the same in both classes. |
| repeated rows | random split | 553 rows are copies of others, mostly fraud accounts with no transactions at all; 168 test rows had a copy in the training set. 25 addresses appear twice. Evaluation is by group. |
| standardization | before XGBoost | Does not help trees (AUC 0.9979 with it, 0.9976 without). Removed. |
| threshold | 0.5 | Chosen in cross-validation on the training set to catch 95% of the frauds. |
| new account | classified as "not fraud" | It is a row of the dataset itself, in the training set. It only serves to test the saved-model path. |

## Results

| model (group cross-validation on the training set) | AUC | average precision | AUC on accounts with tokens and transactions |
|---|---|---|---|
| logistic regression (log of the values) | 0.953 | 0.834 | 0.946 |
| depth-3 tree | 0.827 | 0.688 | 0.846 |
| XGBoost | 0.990 | 0.969 | 0.993 |
| XGBoost with the ERC20 shortcut | 0.998 | 0.993 | 0.992 |

- On the hard part of the dataset, XGBoost has an AUC of 0.993 against 0.946 for logistic regression. The shortcut changes nothing there; its gain comes only from the rows that the collection already decides.
- On the test set (groups the model never saw): AUC of 0.992; with the threshold from validation, recall of 96.7% and precision of 84.8%. About 15% of the alerts will be legitimate accounts. Since the frauds came from a different collection, and there are more traces of that beyond the ERC20 block (1,818 legitimate accounts received exactly 101 or 2,001 ether, a value no fraud has), these numbers hold for this dataset; on a real portfolio, the model needs to be validated with accounts collected the same way.
- The strongest signals are how many addresses the account receives from (a median of 5 for frauds, 2 for legitimate accounts) and how long it stays active: 61% of the frauds last 1 to 60 days, against 12% of the legitimate accounts.

![Account lifetime](figures/account-lifetime.png)

## References

- [Ethereum Fraud Detection Dataset (Kaggle)](https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset)
- [Ethereum](https://ethereum.org/en/)
- [XGBoost](https://xgboost.readthedocs.io/en/stable/)
- [Pipelines and custom transformers (scikit-learn)](https://scikit-learn.org/stable/modules/compose.html)
