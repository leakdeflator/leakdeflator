# WP14: close the gaps (14 December 2026)

Plan: *WP14 plan v1* (project doc 17). Tasks 1 to 3 are in #47, tasks 4 to 7 and the fourth set in #48. Not
yet seen by Mahdi. Everything here is development material except the fourth set, which has no result yet.

## Tasks 1 to 3: the reader (#47)

The third set's misses were read now that the set is open (WP13): `np.c_[...]` lost the table, and an empty
frame filled column by column lost what its columns had learned. Fixed, with `get_group`, arrays taken out of
an `np.load` file by key, and the old `DataFrame.append`. A model trained and scored on the test rows was not
reported at all; it is S9 now.

The five preprocessing false alarms on the 99 were read. Two were ours: an encoder inside a
`ColumnTransformer` was "found" while a bare encoder is "possible", and `X.loc[:, columns]` was read as a part
of the table. Fixed. In the three others the code shows the step before the split and the label says none.
Every found-level false alarm left (six notebooks) is such a disagreement; `label_review/` has the lines and
a blind sheet for a second reader. Until it is filled, counts stand against the labels as they are.

PyTorch is read: datasets and loaders have a part, `model(batch)` predicts, `loss.backward()` trains, and a
comparison with the labels scores. The test loader scored every epoch is "possible"; "found" when the score
decides (`if test_acc > best_acc`, `max(...)`, `scheduler.step(test_loss)`). Keras folders, generators and
`train_on_batch`.

| The 99 notebooks, found level | after WP13 | after WP14 | Yang et al. |
| --- | --- | --- | --- |
| preprocessing | 17 of 20, 5 false alarms | 18 of 20, 3 | 15, 0 |
| overlap | 6 of 8, 1 | 6 of 8, 0 | 7, 0 |
| multi-test | 10 of 32, 2 | 11 of 32, 3 | 18, 1 |
| multi-test, found or possible | 22 of 32, 7 | 25 of 32, 8 | |

## Task 4: what choosing on the test set was worth

The models the script scores on its test rows are rebuilt (several models, a list, or one model in a loop over
a written-out list or `range`), fitted on the training rows, and the luck of the pick is estimated by drawing
the test rows again (Efron's optimism bootstrap).

The plan said to pick on one half of the test rows and score on the other. That was built first and checked
against the same 30 runs: it overshot (+0.062 against a real +0.042), because a pick on half the rows is
luckier, as the plan expected. It was replaced by the bootstrap before anything was merged. The bootstrap
comes out on the low side and was not tuned to these pairs.

| Pair (scripts run for real, 10 seeds each) | Real effect, mean | Replayed, mean |
| --- | --- | --- |
| 8 values of k-neighbours | +0.060 | +0.048 |
| 8 tree depths | +0.041 | +0.027 |
| 6 values of C | +0.023 | +0.016 |
| all, 30 runs | +0.042 | +0.031 |

Run by run both are off by about 0.04: in one run most of the effect is chance.

## Tasks 5 and 6: `ColumnTransformer`, and the random forest

A `ColumnTransformer` with its columns written out as names is rebuilt and run on those columns; positions
are refused. The random forest was off by 0.047 run by run because its draws depend on the order of the
training rows. When the script's `train_test_split` is written out and cuts the audited rows the same way,
the rows now come in the script's order, and the forest is exact.

Replay check, all preprocessing pairs, 100 runs: rebuilt off by 0.000 on average (stand-in 0.048); the real
effect lies inside the replayed 95% interval in every run. The leak was named in 130 of 130 runs.

## Task 7: LeakVerity on the same scripts

`run_leakverity_compare.py`: LeakVerity 0.1 (commit of 20 November 2026, its pinned libraries), each audit
as an unprivileged user without a network.

| | Runs | Real | LeakVerity, script's split | LeakVerity, headline | LeakDeflator |
| --- | --- | --- | --- | --- | --- |
| preprocessing pairs it answered | 80 | | off by 0.000 | off by 0.028 | off by 0.000 |
| grid search, `ColumnTransformer` | 20 | | no number | no number | off by 0.001 |
| choosing on the test set | 30 | +0.042 | off by 0.033 | off by 0.032 | off by 0.037 |
| all | 130 | +0.049 | +0.047 (110 runs) | +0.053 | +0.047 |

LeakVerity runs the code, so on the script's own split it is exact; we match that without running anything.
Its headline, the number in its report, averages three splits. It gives no number for the grid search and
`ColumnTransformer` scripts. These are scripts we wrote, binary and hold-out, which is what LeakVerity
supports; it is not a test on real notebooks.

## The fourth set

Rules written before the draw (`fourth_set/rules.md`). 30 notebooks from 30 public repositories, picked by six
fixed searches and a fixed seed, named by blob in `manifest.csv`, never run. The reader is frozen at the merge
of #48 and run once; its output and sha256 are committed (`frozen.md`) before anyone labels. The labels need
a person who has not seen the output (`fourth_set/README.md`).

## Open

- The six disputed notebooks of the 99, and the fourth set, need a second reader (Mahdi).
- The FSE 2026 benchmark: the request is drafted (`fourth_set/fse_request.md`) and needs to be sent by a person.
- The nb_1080148 question (a leak in a branch the call turns off) still waits for Mahdi.
