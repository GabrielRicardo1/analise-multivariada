# Project 4: segmenting the subscriber base

**English** · [Português](README.pt-BR.md)

A fictional base of 99 subscribers with age, monthly spend, subscription length, usage rate, support tickets and churn. The course script: handle outliers, look at the correlation, standardize, choose k by the elbow and the silhouette, run K-means and interpret the clusters to guide marketing campaigns.

Notebook: [customer-segmentation.ipynb](customer-segmentation.ipynb). K-means, silhouette, gap statistic and the within/between decomposition in [segmentation.py](segmentation.py), written in NumPy and checked against scikit-learn in [test_segmentation.py](test_segmentation.py).

## How many clusters

| criterion | chosen k |
|---|---|
| elbow | 2 or 3 (ambiguous) |
| silhouette | 2 (0.517 against 0.448 at k = 3) |
| gap statistic | 3, by a small margin |
| Gaussian mixture (BIC), five variables | 5 |
| Gaussian mixture (BIC), without the ticket count | 3 |

BIC picks 5 because one component captures only the 19 customers with zero tickets, with zero variance: the discrete count treated as continuous inflates the likelihood. The silhouette prefers 2 because one of the clusters is very far from the other two.

Looking at the data, there are three clusters of exactly 33 customers, which show up in the file as contiguous blocks of rows. It is a simulated base with three profiles.

![The three clusters](figures/three-groups.png)

## Results

- The correlation of 0.81 to 0.91 among age, spend, tenure and usage comes entirely from the differences between clusters: within them it stays between -0.14 and 0.23. The clusters explain 83% to 91% of the variance of these four variables. Dropping variables "because they are correlated", as the course suggests, does not apply here.
- The course clusters with the `Cancelou` (churned) column included. Without it, the partition is the same (ARI = 1), and churn becomes an external validation: 1 in 33, 18 in 33 and 30 in 33 by cluster (chi-square with p = 7 × 10⁻¹²).
- Within the middle cluster, where half churn, no variable in the base tells apart those who leave from those who stay (Mann-Whitney with p > 0.13 for all of them).
- The 4-cluster version only splits off 7 customers with many tickets.
- In the course material: the comment says 1.5 IQR and the code uses 2.5; the filter includes `Cancelou`; the 6 "outliers" are just customers with 5 or more tickets; and the cluster means are computed without those rows, although the clustering uses all of them.

![Total and within-cluster correlation](figures/total-and-within-correlation.png)

| cluster | profile | churn |
|---|---|---|
| 0 | 26 years old, R$ 303 per month, 5.6 months, 29% usage | 3% |
| 1 | 39 years old, R$ 690, 15 months, 62% usage | 55% |
| 2 | 55 years old, R$ 924, 20 months, 90% usage | 91% |

![Profile and churn by cluster](figures/profile-and-churn.png)

## References

- Tibshirani, R., Walther, G. and Hastie, T. (2001). Estimating the number of clusters in a data set via the gap statistic. *Journal of the Royal Statistical Society B*, 63(2), 411-423.
- [K-means (scikit-learn)](https://scikit-learn.org/stable/modules/clustering.html#k-means)
- [Silhouette (scikit-learn)](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
