| Pair | Runs | Real effect | Replayed, rebuilt | off by | Replayed, stand-in | off by |
| --- | --- | --- | --- | --- | --- | --- |
| select_logistic | 10 | +0.091 | +0.091 | 0.000 | +0.070 | 0.040 |
| select_forest | 10 | +0.074 | +0.081 | 0.047 | +0.070 | 0.037 |
| select_naive_bayes | 10 | +0.051 | +0.051 | 0.000 | +0.070 | 0.042 |
| scale_neighbours | 10 | +0.003 | +0.003 | 0.000 | +0.000 | 0.013 |
| minmax_logistic | 10 | -0.000 | -0.000 | 0.000 | +0.000 | 0.003 |
| pca_logistic | 10 | -0.004 | -0.004 | 0.000 | +0.037 | 0.105 |
| select_scaled_neighbours | 10 | +0.061 | +0.061 | 0.000 | +0.070 | 0.053 |
| select_pca_naive_bayes | 10 | +0.152 | +0.152 | 0.000 | +0.070 | 0.095 |
| select_searched_logistic | 10 | +0.091 | +0.091 | 0.001 | +0.070 | 0.041 |
| all | 90 | +0.058 | +0.059 | 0.005 | +0.051 | 0.048 |

"off by" is the mean absolute difference between the replayed and the real effect, run by run.
The leak was named in 90 of 90 runs. The real effect lies inside the replayed 95% interval (rebuilt) in 99% of the runs.
