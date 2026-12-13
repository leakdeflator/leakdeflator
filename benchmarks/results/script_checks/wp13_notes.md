# WP13: helpers and scores, whole pipelines, real notebooks both ways (13 December 2026)

Three tasks, in this order because the third one opens the notebooks of the outside set: the reader first,
then one last run of the outside set, then the replay, then the notebooks.

## Task A: the overlap and multi-test misses (#44)

The notebooks the reader still missed among the 99 were read one by one.

Overlap, 3 of 8 missed. One showed a real gap: a helper with several `return` branches, called before the
split. The reader followed only the first `return` it met, so `if method == "original": return X, y` ended the
reading and the branch that resamples was never seen. This cut short any helper with an early exit. Now each
branch that returns is followed and the returned values are merged. Inside a helper a condition on a value
the call states outright (`balance=False`) is followed as stated. `fit_sample`, imbalanced-learn's name before
0.4, is read as `fit_resample`. The other two misses (a subset-selection library, causal learners) are not
patterns worth a rule.

Multi-test, 22 of 32 missed at "found". Yang et al.'s rules count test rows scored in a loop or by more than
one model, with no choice needed; that is our "possible" level (decision G4), so most of the gap is the
definition. Two real gaps were closed: a score written by hand (`np.mean((pred - y_test) ** 2)`) and a metric
called with keywords were not evaluations. The ten notebooks still silent were read: two are PyTorch loops;
the others predict on the test rows in a loop without scoring, reuse folds with no test set, or score the
members of an ensemble and average them. The rule was not widened.

Development result on the 99 notebooks, our rows only (the other tools did not change):

| | after WP12 | after task A |
| --- | --- | --- |
| preprocessing, found | 17 of 20, 5 false alarms of 79 | same |
| overlap, found | 5 of 8, 1 false alarm of 91 | 6 of 8, 1 false alarm |
| multi-test, found | 10 of 32, 2 false alarms of 67 | same |
| multi-test, found or possible | 20 of 32, 7 false alarms | 22 of 32, 7 false alarms |

### The comparison run again, and one hit lost on Yang et al.'s test files

After all of WP13 the comparison with the six other script tools was run again (`after_wp13/`). Our row on
the 99 notebooks is the one in the table above; the other tools' rows are the same as in `after_wp12/`. The
development scripts (58 of 58, none of 34 clean ones flagged) and the paper's scripts (11 of 11) are
unchanged.

On Yang et al.'s 38 test files our row goes from 24 to 23 of 27 preprocessing leaks. The file is
`nb_1080148`. Its helper `do_classify(..., standardize=False, ...)` standardizes on all rows inside
`if standardize:`, and the notebook's only call leaves `standardize` at its default. Their test expects the
leak, because their analysis does not look at which branch a call takes. Since task A the reader follows the
condition as the call states it, so it no longer names a step that this notebook never runs. We count the lost
hit and keep the behaviour: naming it would be a false alarm for the person who wrote the call. A helper that
would leak with another argument is not reported at all for now; reporting it as "possible" could follow.

## The third outside set, last run

With the reader as it is after task A: 10 of 13 preprocessing (12 with possible), 3 of 5 overlap, false alarms
1 of 3 and 0 of 11 (`third_set/after_wp13_*`). The same as before WP11, after WP11 and after WP12. Task C opens
these notebooks, so from here on the set is development material.

## Task B: whole pipelines in the replay (#45)

Since WP11 the effect of a step fitted too early is measured with the script's own step and model, rebuilt
from the code. For a script that scores a pipeline, the model was the pipeline's last step alone. Now the
pipeline is rebuilt with every step, or not at all when one step cannot be. Of a search the model it goes
over is rebuilt with the settings written in the code, and the result says the search was not repeated. A
model that is only cross-validated is taken as the script's model when nothing is scored on held-out rows.

Replay check with three more pairs (`replay_check/`, ten seeds each, scripts run for real):

| Model in the script | Real effect (AUC) | Last step alone, off by | Whole pipeline, off by | Stand-in, off by |
| --- | --- | --- | --- | --- |
| MinMaxScaler, k-neighbours | +0.061 | 0.022 | 0.000 | 0.053 |
| PCA, naive Bayes | +0.152 | 0.044 | 0.000 | 0.095 |
| grid search over logistic regression | +0.091 | 0.001 | 0.001 | 0.041 |
| all nine pairs, 90 runs | +0.058 | | 0.005 | 0.048 |

The six pairs of WP12 are unchanged. The random forest pair is still the one that is off run by run (0.047)
and right on average.

## Task C: real notebooks both ways

`benchmarks/run_real_notebooks.py`, results in `real_notebooks/`. The 19 notebooks of
`github.com/tahh1/LeakageRepairPackage` (commit `9f88908`) were run for real: twice as their authors wrote
them, and once for each of the package's three repaired versions (E1, E2, E3, written by a coding agent and
judged by the package's authors). A recorder notes every score a run computes. Where the original and a
repaired version compute the same scores, the difference is what the leak was worth in that notebook; the
difference between the two original runs says how much of that could be chance.

How they were run. Other people's code, and repairs written by an agent, so nothing was trusted: every run
is a process of an unprivileged user in a network namespace without a network, with an empty environment, a
10-minute limit and a folder of its own, laid out as the notebook's Dockerfile says. It was checked by hand
that such a process is not root, reaches no host and cannot write into this repository. The libraries are
today's (Python 3.12, scikit-learn 1.10, pandas 3.1, Keras 3), not the ones the Dockerfiles pin: there is no
Docker on the machine and no older Python.

### How many run

8 of 19 run to the end as written. 3 have no data in the package (files over GitHub's size limit). 8 stop on
a call today's libraries no longer have: `DataFrame.ix`, `sklearn.preprocessing.Imputer`, pickles of an old
pandas, an old seaborn argument, Keras 2 (`real_summary.md` has the cell and the error of each). Of the 8
that run, all three repaired versions run too. 7 share a score with a repaired version; the eighth clusters
the iris table and scores cluster numbers against class numbers, which changes from run to run by itself.

### What the leaks were worth

The repaired version is the first one the package's authors call fully acceptable.

| Notebook | The leak (their label; what our reader says) | Score | As written | Repaired | Worth | Noise |
| --- | --- | --- | --- | --- | --- | --- |
| nb_677, weather | preprocessing: label encoding before the split, and dated rows split at random | accuracy | 0.786 | 0.778 | +0.008 | 0.000 |
| nb_1215, spam | preprocessing: `CountVectorizer` before the split; found (S1) | accuracy, from the confusion matrix | 0.990 | 0.989 | +0.002 | 0.000 |
| nb_224, bank | preprocessing: one-hot encoding before the split; possible (S1) | accuracy | 0.871 | 0.869 | +0.002 | 0.000 |
| nb_225, car | preprocessing: one-hot encoding before the split; possible (S1) | accuracy | 0.890 | 0.890 | 0.000 | 0.000 |
| nb_2646, hypothyroid | preprocessing: label encoding and imputation before the split | accuracy | 0.984 | 0.984 | 0.000 | |
| bbose71, housing | overlap: training rows used as test rows; nothing | R² | 0.700 | 0.700 | 0.000 | 0.000 |
| svetlanaiyshanina, wine | overlap: test rows among the training rows; found: a scaler fitted before cross-validation (S3), no test set (S10) | cross-validated accuracy | 0.966 | 0.965 | +0.001 | 0.000 |

The largest real effect is 0.008, and it comes with a change of the split from random to by date, so it is
not the encoding alone. In every other notebook the scores both versions compute moved by 0.002 or less. This agrees with Roth (2026), who
measured a scaler fitted before the split at 0.005 AUC or less. It also speaks for one choice of the reader:
an encoder fitted before the split is "possible" and not "found", and the two notebooks where that choice
cost a hit (nb_224, nb_225) are worth +0.002 and 0.000.

What this does not show. Seven notebooks are few. They are the ones that still run on today's libraries, which
favours simple ones. A repair can change more than the leak (nb_677). And these are preprocessing and overlap
leaks of the mild kind; a copy of the target among the features is another matter, and none of these
notebooks has one.

### The audit's replay against a real run

One notebook has a leak of the kind the audit measures and data that needs no file: the wine notebook fits a
`StandardScaler` on all rows and then cross-validates k-neighbours models. The audit was given the wine table
and the notebook. It read the notebook without running it, named the leak (S3), rebuilt the notebook's own
`StandardScaler()` and `KNeighborsClassifier(n_neighbors=29)`, and replayed the scaler both ways on five
random splits: -0.007 to +0.007 accuracy, -0.001 on average (0.007 is one row). Run for real, the last
cross-validation of the repaired versions differs from the original's by 0.000 to +0.001. Both say that this
leak did nothing here. It is one notebook, and an effect of zero is the easy case to agree on; the replay
check with scripts of our own (task B) is where effects of 0.05 to 0.15 are compared.

### Limits and what could follow

- The old library versions would bring back up to eight more notebooks. That needs Docker or old Pythons.
- The recorder notes scikit-learn metrics, `.score`, `cross_val_score` and Keras `evaluate`. A score computed
  another way is not seen; a confusion matrix is turned into an accuracy only when a run records nothing else.
- Two runs "share a score" when they call the same scoring functions in the same order, or else by the last
  call of each function. A repair that reorders its scoring is compared on fewer numbers.
- The third set's notebooks are open now. They can no longer judge the reader.
