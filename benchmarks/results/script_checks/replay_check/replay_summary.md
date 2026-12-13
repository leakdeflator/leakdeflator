| Pair | Runs | Real effect | Replayed, rebuilt | off by | Replayed, stand-in | off by |
| --- | --- | --- | --- | --- | --- | --- |
| select_logistic | 10 | +0.091 | +0.091 | 0.001 | +0.070 | 0.040 |
| select_forest | 10 | +0.074 | +0.081 | 0.047 | +0.070 | 0.037 |
| select_naive_bayes | 10 | +0.051 | +0.051 | 0.000 | +0.070 | 0.042 |
| scale_neighbours | 10 | +0.003 | +0.003 | 0.000 | +0.000 | 0.013 |
| minmax_logistic | 10 | -0.000 | -0.000 | 0.000 | +0.000 | 0.003 |
| pca_logistic | 10 | -0.004 | +0.027 | 0.039 | +0.037 | 0.105 |
| all | 60 | +0.036 | +0.042 | 0.014 | +0.041 | 0.040 |

"off by" is the mean absolute difference between the replayed and the real effect, run by run.
The leak was named in 60 of 60 runs. The real effect lies inside the replayed 95% interval (rebuilt) in 98% of the runs.
