# Project 9: neural network for the humidity of a crop field

**English** · [Português](README.pt-BR.md)

Dataset of 124 months (December 2012 to March 2023) with ten crop measurements, such as vegetation index, nutrients, solar radiation and precipitation, and humidity as the target. The course workflow drops the date, splits the months 80/20 at random, standardizes the features and trains a dense network (64, 32 and 16 neurons, with dropout) for up to 100 epochs. The model goes into the API of [project 10](../10-api-deep-learning).

Notebook: [deep-learning-humidity.ipynb](deep-learning-humidity.ipynb). Data, network and evaluation windows are in [humidity.py](humidity.py), with tests in [test_humidity.py](test_humidity.py) (the ones that train a network run with `SLOW_TESTS=1`).

## The lesson's network does worse than a constant

The dataset does not give the unit of humidity (values range from 61.6 to 82.5, with a standard deviation of 4.4), so the errors below are in humidity points. On the lesson's split, with 20% of the months drawn at random for testing, the network's mean error is 9.55 (the material shows 9.33); always predicting the training mean gives 3.91. The target, close to 72, was not standardized: the network starts out predicting close to zero, with a loss of 5,161 in the first epoch, and 100 epochs are not enough to reach the level of the humidity. With the target standardized, the error drops to 3.77, practically the same as the mean.

![Training curve](figures/training-curve.png)

## Evaluation over time

In five windows that move forward in time (train on everything up to the origin, test on the next 12 months, from April 2018 to March 2023), with three seeds for each network:

![Mean MAE by model](figures/evaluation-over-time.png)

| forecast | mean MAE over the 5 windows |
|---|---|
| same month of the previous year | 3.06 |
| climatology (mean of each calendar month) | 3.15 |
| ridge with features and month | 3.30 |
| ridge with features | 3.45 |
| training mean | 3.59 |
| network with standardized target | 3.99 |
| lesson's network (unstandardized target) | 25.24 |

- The predictable part of humidity is the season: wetter in November and December, drier from June to September. The lesson drops the date right at the start.
- Solar radiation and precipitation have a correlation of about -0.4 with humidity even after removing the season, but added to the climatology they improve two windows and worsen three. And these features are from the same month as the humidity: to forecast a month that has not happened yet, they would also have to be forecast, a problem the climatology does not have.
- With 60 to 110 training months and about 3,300 weights, the network fits noise. Even after the fix, it does worse than predicting the mean, and the result changes with the seed (from 3.75 to 4.22).

Compared with the course workflow, the target is standardized during training and brought back to the original scale at prediction time, the evaluation uses windows over time instead of randomly drawn months, with simple forecasts for comparison, and each network figure is the mean of three seeds. The assignment talks about crop yield and irrigation, but the dataset's target is humidity, and past yield is only a feature.

## References

- [Keras: the Sequential model](https://keras.io/guides/sequential_model/)
- Hyndman, R. J. and Athanasopoulos, G. *Forecasting: Principles and Practice*. 3rd ed., chapter 5 (benchmark methods and evaluation on rolling origins). https://otexts.com/fpp3/
