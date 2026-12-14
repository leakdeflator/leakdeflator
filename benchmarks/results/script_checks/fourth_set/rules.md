# The fourth set: rules written before the draw (14 December 2026)

Every set used so far is development material: Yang et al.'s 38 test files and 99 notebooks since 6
December, the 19 notebooks of `LeakageRepairPackage` since 13 December. This set is new, and these rules are
written before any notebook is searched for, read or labelled.

## The reader is frozen first

The reader is the one on `main` after the pull request that adds this file (WP14, tasks 4 to 7). Its commit
is written in `frozen.md` next to this file when the reader is run. Nothing under `src/leakdeflator/script/`
changes between that commit and the end of the labelling. A change made after the labels are seen is
development and is reported as such.

## The draw

1. Six GitHub code searches, fixed in `benchmarks/draw_fourth_set.py` (`QUERIES`), one for each kind of code
   the labels cover: scaling, feature selection, resampling, model search, PyTorch loops, Keras with
   validation data.
2. From the first 100 hits of each, five notebooks are picked with a fixed seed, one per repository. Notebooks
   from the repositories of the sets used before are left out.
3. The picked notebooks are named by repository, path and blob in `manifest.csv`, so the same files can be
   fetched again whatever the search returns later. The files themselves are not committed.
4. A notebook that cannot be fetched or read stays in the set and counts as nothing named.

## The labels

5. One person who has not seen the reader's output labels every notebook, with the questions of
   `labelling_sheet.csv`: for each of preprocessing, overlap and test set used to choose, yes or no, the lines,
   and a comment when it is not clear-cut. The definitions are those of Yang et al. (ASE 2022), as in
   `label_review/README.md`.
6. The labeller does not open `frozen_output.csv` until the sheet is filled and committed.
7. A notebook the labeller cannot decide is marked "unsure" and is left out of the counts, by name.

## The counts

8. For each kind: notebooks labelled yes and named by the reader at "found", and at "found or possible";
   notebooks labelled no and named at "found" (false alarms). Leak named: the same rule sets as before
   (preprocessing S1, S2, S3, S6, S7, S8; overlap S4, S5, S9, S16; test set used to choose S11).
9. The reader is run once (`draw_fourth_set.py run`). Its output and its sha256 are committed before the
   labels exist.

## What this set can and cannot show

Thirty notebooks are few, and the searches favour code that uses the libraries the reader knows, so it says
little about notebooks written another way. It is the first set where both false alarms and misses are
judged by someone other than the tool's authors, on notebooks the tool was not built on. The larger set this
should join is the FSE 2026 benchmark of Draoui, Mkaouer and Newman, whose archive is restricted
(`fse_request.md`).
