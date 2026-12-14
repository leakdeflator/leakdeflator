# WP15: multi-test detection against Yang et al.

14 December 2026. Branch `multi-test-yang`. Not merged: the fourth-set freeze rule says the reader must not change on
main until Mahdi's labels are in.

## Why we were behind

Yang et al.'s Datalog rule (`MultiUseTestLeak` in their `main.dl`) fires when two models that do not flow from one
another are scored, or make predictions that reach a score, on overlapping test data. Nothing more is needed: no
comparison, no `max`, no table of scores. The labels of the 99 notebooks use their definition.

Our rule (decision G4) only said "found" when the code compared the test scores. Without a comparison the same
notebook was "possible". So 14 leaky notebooks sat at "possible" and counted as misses at the found level.

## What changed

1. **Yang's definition at the found level.** Two different models scored on the same test rows is found, whether or
   not the scores are compared. This reverses G4 and needs Mahdi's agreement.
2. **A wrapper is the same model.** yellowbrick's `ConfusionMatrix(model)` and similar objects built around a model
   count as that model (Yang leaves out models that flow from each other). Fixes the nb_498 false alarm.
3. **Test rows from two different files stay apart.** Two models each scored on its own file's test rows is clean.
   Re-splits of the same table (nb_1559 rebalances and splits again) still overlap, as in Yang's `DataOverlap`.
4. **Watched, then reported.** Test rows given as `validation_data` and later scored or predicted by the same model
   are found. Watched and never reported stays possible.
5. **A new model each round.** Predictions on the test rows inside a loop that trains a new model each round are
   found (nb_281), as in Yang's loop case.

The reader now records a `predict` event for predictions on held-out rows, and `Flow.files` for the origins read
from a file.

## Results on the 99 notebooks (development; the rules were written looking at them)

| Multi-test, found level | Hits | False alarms |
| --- | --- | --- |
| LeakDeflator before (after WP14) | 11 of 32 | 3 of 67 |
| LeakDeflator now | 24 of 32 | 6 of 67 |
| Yang et al. | 18 of 32 | 1 of 67 |

At found or possible we name 26 of 32 with 7 false alarms. Preprocessing and overlap are unchanged (18/3 and 6/0).

These are development numbers. A fair test is the fourth set, below.

## The six false alarms

Every one scores more than one model on the same test rows, so by Yang's definition the label looks wrong. That is a
convenient thing to conclude, so each needs a person to look, not just us.

| Notebook | What the code does | Yang |
| --- | --- | --- |
| nb_1761, nb_2239, nb_1550 | already in Mahdi's blind label-review sheet | silent |
| nb_125 | LinearRegression, DecisionTree and RandomForest each scored on the test rows and printed | silent |
| nb_1743 | MultinomialNB, LogisticRegression, RandomForest and SVC each scored on the test rows | flags it |
| nb_1417 | SVR scored on the test rows (line 37), grid-search winner predicts them (47), LSTM watches them as `validation_data` and predicts them (95, 101) | silent |

## Still missed (8)

- nb_891, nb_773: PyTorch epoch loops scored on the test rows with nothing kept; possible.
- nb_86, nb_606 (13th), nb_1959, nb_1322: not yet read closely.
- nb_89: models fitted in one loop, loaded back and predicted on the test rows in another loop.
- nb_3449: silhouette score in a loop over k (clustering).

## The fourth set

`fourth_set/candidate_wp15_output.csv` (sha256 6f45fda6…2642f9b) is this reader's output on the 30 notebooks, made
before any labels exist. `frozen_output.csv` is untouched (c7bebd37…8d75d91). Multi-test changes on six notebooks:
f06, f08, f12, f25 and f30 from possible to found, f26 from possible to no. When the labels come in, both files are
scored and both numbers reported.
