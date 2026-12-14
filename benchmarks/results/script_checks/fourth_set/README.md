# The fourth set: how to label it

For the labeller (Mahdi). The rules are in `rules.md`; please read them first.

1. Open only `labelling_sheet.csv`. **Do not open `frozen_output.csv`** until the sheet is filled and committed.
2. Each row names a repository and a path. The exact version is the blob in `manifest.csv`; the notebooks can be
   fetched with `python benchmarks/draw_fourth_set.py fetch`, which puts them in `/tmp/fourth_set` as `f01.ipynb`
   and so on. Read them; there is no need to run them.
3. For each notebook answer three questions with yes, no or unsure, and give the lines:
   - **Preprocessing:** is a preprocessing or feature-selection step (scaling, imputation, encoding, feature
     selection, PCA, normalisation statistics) fitted on rows that are later used to test or validate?
   - **Overlap:** is a model scored on rows it was trained on, or are rows resampled, augmented or copied before
     the split, so that the same or derived rows end up on both sides?
   - **Test set used to choose:** do the test rows help to choose a model, a setting, the best epoch or when
     training stops?
4. Answer about the notebook as written, not about what the author meant. A notebook with no model at all is
   "no" for all three.
5. Commit the filled sheet as `labels.csv`. Only then open `frozen_output.csv`.
