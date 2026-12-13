# The third outside set, fixed before the reader is changed again (13 December 2026)

WP11 changes the reader of the script check (splits written by hand, classes, test rows used more than once).
The 38 test files and the 99 notebooks of Yang et al. are development material since 6 December, so they can no
longer judge it. This file fixes a small new set before the first of those changes. It is committed, with the
"before" run of the unchanged reader, before anything under `src/leakdeflator/script/` is touched.

## The files

The 19 notebooks of `github.com/tahh1/LeakageRepairPackage`, commit `9f88908` (6 November 2026), a replication
package on the repair of data leakage in notebooks. Its table `Experiments/E1/Experiment results.csv` has one
row per model pair with two labels we use: `preproc GT` and `overlap GT (detection)`. The package has no
multi-test labels.

Nobody on the project has opened one of the 19 notebooks. To find the label columns, the header and the first
two rows of the table were printed once; their `reason` cells (two notebooks) were seen and are not used.

## The rules

1. Only the `.ipynb` files in `Original notebooks/` are read, by the reader. The fixed notebooks, the detection
   reports and the other columns of the table are not opened.
2. A notebook is leaky for a kind when at least one of its model pairs has the label 1.
3. Overlap uses `overlap GT (detection)`, not `overlap GT (ToCorrect)`: the question is whether the leak is
   there, not whether the package's authors chose to repair it.
4. Preprocessing leak named: one of S1, S2, S3, S6, S7, S8. Overlap leak named: one of S4, S5, S9, S16. The
   same sets as in the first two runs.
5. "Found" and "found or possible" are both reported. The headline is "found".
6. A notebook the reader cannot read counts as nothing named.
7. A notebook with the same name as one of the 99 or the 38 is left out, and the summary names it.
8. Two runs are made: the reader as it is on `main` today ("before"), and the reader after the last WP11
   change to it ("after"), once. Nothing in the reader or in these rules changes after the "after" numbers
   are seen.

## What this set can and cannot show

It is small, and almost every notebook in it is leaky, because the package was built to study repairs. It can
show whether the changes find more of the labelled leaks. It cannot measure false alarms, and a difference of
one or two notebooks is not evidence. Its labels count a `LabelEncoder` fitted on all rows as preprocessing
leakage; the script check reports that as "possible" (decision B4), so the "found or possible" row is the
fairer one for that kind.

The larger set this should be replaced by is the benchmark of Draoui, Mkaouer and Newman (FSE 2026, 568
labelled train-test pairs from 451 notebooks). Its archive was restricted when this was written.
