Each row: one pair of scripts, the same seeds for every column. "off by" is the mean absolute difference from the real effect, run by run. LeakVerity gives two numbers: on the script's own split, and its headline, the mean over three splits.

| Pair | Runs | Real effect | LeakVerity, same split | off by | LeakVerity, headline | off by | LeakDeflator | off by | LeakVerity gave a number |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| select_logistic | 10 | +0.091 | +0.091 | 0.000 | +0.102 | 0.029 | +0.091 | 0.000 | 10 of 10 |
| select_forest | 10 | +0.074 | +0.074 | 0.000 | +0.102 | 0.032 | +0.074 | 0.000 | 10 of 10 |
| select_naive_bayes | 10 | +0.051 | +0.051 | 0.000 | +0.050 | 0.020 | +0.051 | 0.000 | 10 of 10 |
| scale_neighbours | 10 | +0.003 | +0.003 | 0.000 | -0.003 | 0.010 | +0.003 | 0.000 | 10 of 10 |
| minmax_logistic | 10 | -0.000 | -0.000 | 0.000 | +0.000 | 0.002 | -0.000 | 0.000 | 10 of 10 |
| pca_logistic | 10 | -0.004 | -0.004 | 0.000 | +0.014 | 0.031 | -0.004 | 0.000 | 10 of 10 |
| select_scaled_neighbours | 10 | +0.061 | +0.061 | 0.000 | +0.092 | 0.051 | +0.061 | 0.000 | 10 of 10 |
| select_pca_naive_bayes | 10 | +0.152 | +0.152 | 0.000 | +0.153 | 0.032 | +0.152 | 0.000 | 10 of 10 |
| select_searched_logistic | 10 | +0.091 | no number | no number | no number | no number | +0.091 | 0.001 | 0 of 10 |
| columns_neighbours | 10 | -0.005 | no number | no number | no number | no number | -0.005 | 0.000 | 0 of 10 |
| pick_neighbours | 10 | +0.060 | +0.065 | 0.031 | +0.041 | 0.036 | +0.048 | 0.046 | 10 of 10 |
| pick_tree_depth | 10 | +0.041 | +0.016 | 0.041 | +0.019 | 0.035 | +0.027 | 0.037 | 10 of 10 |
| pick_regularisation | 10 | +0.023 | +0.005 | 0.026 | +0.016 | 0.026 | +0.016 | 0.028 | 10 of 10 |
| all | 130 | +0.049 | +0.047 | 0.009 | +0.053 | 0.028 | +0.047 | 0.009 | 110 of 130 |
