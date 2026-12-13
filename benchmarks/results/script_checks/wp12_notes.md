# WP12: the replay check and four more reader gaps (13 December 2026)

Two things were done after WP11. The effect the tool reports for a script's leak was checked against scripts
run for real. And the notebooks the reader still missed among the 99 were read, which showed four gaps.

## The replay check: is the reported effect the real one?

`benchmarks/run_replay_check.py`, results in `replay_check/`. Six pairs of scripts, one with a step fitted
before the split and one repaired, on made-up data with 200 noise columns and 3 weak ones, ten seeds each.
Both scripts of a pair are run for real; the difference of their scores is the truth. The tool then reads the
leaky script without running it and replays the step both ways: with the script's own step and model rebuilt
from the code (WP11, ticket 6), and with its stand-in step and model, as before ticket 6.

| Pair | Real effect (AUC) | Rebuilt | off by | Stand-in | off by |
| --- | --- | --- | --- | --- | --- |
| SelectKBest, logistic regression | +0.091 | +0.091 | 0.000 | +0.070 | 0.040 |
| SelectKBest, random forest | +0.074 | +0.081 | 0.047 | +0.070 | 0.037 |
| SelectKBest, naive Bayes | +0.051 | +0.051 | 0.000 | +0.070 | 0.042 |
| StandardScaler, k-neighbours | +0.003 | +0.003 | 0.000 | +0.000 | 0.013 |
| MinMaxScaler, logistic regression | -0.000 | -0.000 | 0.000 | +0.000 | 0.003 |
| PCA, logistic regression | -0.004 | -0.004 | 0.000 | +0.037 | 0.105 |
| all 60 runs | +0.036 | +0.037 | 0.008 | +0.041 | 0.040 |

"off by" is the mean absolute difference from the real effect, run by run. The leak was named in 60 of 60 runs.

What it shows:
- With the script's own step and model, the replay gives the real effect to three decimals for five of the six
  pairs. The stand-in gives the same +0.070 whatever model the script uses, because it does not know the model.
- The first run of this check (#42) had PCA off by 0.039: the script's step was run on the tool's prepared
  columns (imputed and standardized), and a PCA is not the same on standardized columns. Since #43 the step
  runs on the columns as the script had them, when they are all numbers without gaps. That closed it.
- The random forest is still off by 0.047 run by run, and right on average (+0.081 against +0.074). A forest
  draws rows at random, and what it draws depends on the order of the training rows; `train_test_split`
  shuffles them and the audit keeps the file's order. For a model that draws at random, the replay is the
  effect of the leak for that kind of model, not the script's exact number.
- The scripts and the data are ours and simple. This is a check of the method, not of real notebooks. The 19
  notebooks of `tahh1/LeakageRepairPackage` come with their data and a repaired version each; they are the
  next, harder check.

This replaces the roadmap's limit "not validated against scripts run both ways" with a narrower one: validated
on six made-up pairs, exact for the five whose model does not draw at random.

## Four gaps in the reader

Found by reading the notebooks of the 99 whose preprocessing leak was missed, and the false alarms:

1. **Tables of unknown origin.** A table built by a function the reader does not know was not a table for it,
   so nothing computed on it counted. A name that is later given to `train_test_split`, or an object on which
   `fillna`, `drop`, `astype` and the like are called, is now a table: all rows, unless its name says a part.
2. **Keras `Tokenizer`.** `fit_on_texts` is a fit and `texts_to_sequences` a transform.
3. **A look at the first rows.** `X[:5]` was taken for a cut by position. A prefix of fewer than 100 rows
   counts as a cut only when the script also uses the rest (`X[5:]`).
4. **Cluster scores.** `silhouette_score` and the like are not an evaluation on held-out rows, so clusters
   scored on their own rows are no longer "scored on training rows". "tr" and "te" in a name are read as
   train and test only when the script has both.

## Where the script check stands

On the 99 notebooks of Yang et al. (development material; the four gaps were found on them), found level:

| Reader | Preprocessing | false alarms | Overlap | false alarms | Multi-test | false alarms |
| --- | --- | --- | --- | --- | --- | --- |
| final run (12 December) | 12 of 20 | 6 of 79 | 5 of 8 | 6 of 91 | 8 of 32 | 2 of 67 |
| after WP11 | 13 of 20 | 6 of 79 | 5 of 8 | 1 of 91 | 9 of 32 | 2 of 67 |
| after WP12 | 17 of 20 | 5 of 79 | 5 of 8 | 1 of 91 | 10 of 32 | 2 of 67 |
| waldean 0.6.0 (best other syntax tool) | 14 of 20 | 4 of 79 | 5 of 8 | 13 of 91 | 0 of 32 | 0 of 67 |
| Yang et al., their own run | 15 of 20 | 0 of 79 | 7 of 8 | 0 of 91 | 18 of 32 | 1 of 67 |

- Preprocessing: 17 of 20 is more than any other tool on this set, Yang et al. included. It is a development
  number: these are the notebooks the fixes were made on. And Yang et al. raise no false alarm where the
  reader raises five. In three of those five the code fits a scaler or a `ColumnTransformer` on the whole
  table and calls `train_test_split` afterwards; the hand labels say there is no leak, and the reader is not
  changed to agree with them.
- Overlap and multi-test: still behind Yang et al.
- The third outside set, fixed before WP11: 10 of 13 and 3 of 5, the same on every notebook before WP11,
  after WP11 and after WP12. It was run a third time for this note, which its rules did not foresee. No change
  to the reader came from it. On notebooks nobody on the project has read, there is still no evidence of a
  gain; the benchmark of Draoui et al. (FSE 2026) is what could show one.

## Code leaks as players of the Shapley game: evaluated, not built

The question was whether to put the script's leaks into the Shapley game, if it improves the benchmarks.

- It would not move any benchmark we have. The script comparison and the third set count what is found, and
  attribution does not change what is found. LeakBench's error and coverage are about data leaks.
- What it would add is a share of the inflation for a step fitted too early, next to the shares of the data
  leaks. That is only honest if the replayed effect is the real one. The replay check says it is for four
  pairs of six, and right only on average for a model that draws at random.
- It changes what the main table of the paper means: with a script, every coalition would have to be scored
  with the rebuilt pipeline, so the numbers of an audit would depend on whether a script was given.

So: not now. Conditions for doing it: whole pipelines rebuilt, the replay check passed on real notebooks run
both ways and not only on our six pairs, and both authors agreeing (ticket 8 of WP11).
