# LeakVerity and LeakDeflator on real notebooks (14 December 2026)

`benchmarks/run_leakverity_real.py`. The seven notebooks of `LeakageRepairPackage` that run to their end on
today's libraries (WP13), as their authors wrote them. Their real effect is known: in WP13 each was run as
written and as repaired, and the scores compared (`real_notebooks/real_pairs.csv`, the first repair the
package's authors accept). Here LeakVerity is given each notebook with its data file, and runs, repairs and
runs it again in its sandbox. LeakDeflator's script check reads it.

LeakVerity ran with its own pinned libraries (scikit-learn 1.9.1, pandas 3.0.5), plus the libraries the
notebooks import that it does not ship (matplotlib, seaborn, nltk with its stopword list, graphviz, pydotplus,
IPython, xgboost, lightgbm, statsmodels). A first run lacked IPython and pydotplus, so the weather notebook
failed on the import; that was our setup, it was fixed, and the run was repeated. The numbers below are from
the repeated run. Each audit was a process of an unprivileged user without a network.

| Notebook | In LeakVerity's scope | Real effect | LeakVerity found | LeakVerity's number | Why not | LeakDeflator named | LeakDeflator's number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| weather (nb_677) | yes | +0.008 | preprocessing | none | its repair crashed (`LabelEncoder` given a 1D array) | preprocessing, possible | none: an encoder is "possible", not measured |
| hypothyroid (nb_2646) | yes | 0.000 | preprocessing, duplicates | none | its repair crashed (1D array) | preprocessing, found | not tried: only the wine notebook was set up for the audit |
| spam (nb_1215) | yes | +0.002 | nothing | none | no score it recognises (a confusion matrix) | preprocessing, found | none: text steps are not measured |
| bank (nb_224) | yes | +0.002 | preprocessing, a proposed feature | none | its repair crashed (categories only in the test rows) | preprocessing, possible | none: encoder |
| car (nb_225) | no, four classes | 0.000 | preprocessing | none | its repair crashed (sparse labels) | preprocessing, possible | none: encoder |
| housing (bbose71) | no, regression | 0.000 | nothing | none | the notebook reads a folder; it hands over one file | overlap, found | none: no split to replay |
| wine (svetlanaiyshanina) | no, cross-validation | +0.001 | nothing | none | cross-validation is not replayed | preprocessing, found | -0.001 (5 splits; real +0.001) |

## What it shows

- Neither tool gives many numbers on real notebooks. LeakVerity gave none of seven. It reproduced the
  notebooks and found the preprocessing leak in four of them, but its automatic repair failed every time it
  tried, so it abstained, as it is built to. LeakDeflator gave one of seven, close to the real effect; the
  others are encoders (which it reports as "possible" and does not measure, by decision B4), text, a notebook
  with no split, and one (hypothyroid) where the measurement was not set up.
- Detection: LeakVerity named a leak in four notebooks, LeakDeflator in seven (four "found", three
  "possible"). LeakVerity missed the spam, housing and wine notebooks, where it did not get far enough.
- The leaks here are worth 0.008 at most, so a tool that abstains loses little on these notebooks. The
  comparison says more about robustness than about accuracy: running and repairing real code fails often;
  reading it does not.

## Limits

Seven notebooks, the ones that run on today's libraries; four are outside LeakVerity's stated scope (two by
task, one by protocol, one by how it reads data). LeakVerity was given the notebook as a script and one data
file, which is its interface. A newer version of LeakVerity may repair more of them.
