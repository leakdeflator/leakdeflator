| Pair | Runs | Real effect | Replayed, rebuilt | off by | Replayed, stand-in | off by |
| --- | --- | --- | --- | --- | --- | --- |
| select_logistic | 10 | +0.091 | +0.091 | 0.000 | +0.070 | 0.040 |
| select_forest | 10 | +0.074 | +0.074 | 0.000 | +0.070 | 0.037 |
| select_naive_bayes | 10 | +0.051 | +0.051 | 0.000 | +0.070 | 0.042 |
| scale_neighbours | 10 | +0.003 | +0.003 | 0.000 | +0.000 | 0.013 |
| minmax_logistic | 10 | -0.000 | -0.000 | 0.000 | +0.000 | 0.003 |
| pca_logistic | 10 | -0.004 | -0.004 | 0.000 | +0.037 | 0.105 |
| select_scaled_neighbours | 10 | +0.061 | +0.061 | 0.000 | +0.070 | 0.053 |
| select_pca_naive_bayes | 10 | +0.152 | +0.152 | 0.000 | +0.070 | 0.095 |
| select_searched_logistic | 10 | +0.091 | +0.091 | 0.001 | +0.070 | 0.041 |
| columns_neighbours | 10 | -0.005 | -0.005 | 0.000 | +nan | nan |
| all | 100 | +0.051 | +0.051 | 0.000 | +0.051 | 0.048 |

"off by" is the mean absolute difference between the replayed and the real effect, run by run.
The real effect lies inside the replayed 95% interval (rebuilt) in 100% of the runs.

Choosing on the test rows. The real effect is the best test score of the candidates minus the test score of the candidate chosen on a validation part. In one run it is mostly chance, so the means over the seeds are what can be compared. The replay picks on halves of the test rows.

| Pair | Runs | Real effect, mean | Replayed, mean | Difference of the means | off by, run by run |
| --- | --- | --- | --- | --- | --- |
| pick_neighbours | 10 | +0.060 | +0.048 | -0.012 | 0.046 |
| pick_tree_depth | 10 | +0.041 | +0.027 | -0.014 | 0.037 |
| pick_regularisation | 10 | +0.023 | +0.016 | -0.007 | 0.028 |
| all picks | 30 | +0.042 | +0.031 | -0.011 | 0.037 |

The leak was named in 130 of 130 runs.
