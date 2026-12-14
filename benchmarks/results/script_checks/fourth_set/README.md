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

## How `labels.csv` was made (14 December 2026)

The labels were not made as point 5 of `rules.md` planned. Mahdi asked Claude (the AI assistant that helps the
authors, and that took part in building the script check) to label the 30 notebooks, because reading every
notebook's code needs a reader who knows each library call. So:

1. Claude read the 30 notebooks, rendered with the reader's cell and line numbers, and answered the three
   questions above for each, with the lines and a comment. `frozen_output.csv` and `frozen.md` were not opened.
2. Eight grey cases were put to Mahdi with Claude's recommendation; he agreed with all eight. Four of them are
   rules for kinds of code, written down here before `frozen_output.csv` is opened:
   - **R1.** An encoder that learns only the list of categories (`LabelEncoder`, `OneHotEncoder`,
     `get_dummies` on features) fitted on all rows is not counted as preprocessing: it learns nothing about the
     answers (f05, f07, f17, f25).
   - **R2.** Rows oversampled or copied from the training rows, then cross-validated (a grid search on them),
     count as overlap: a row and its copy fall on both sides of a fold. This touches the tuning, not the test
     score (f09, f30).
   - **R3.** A training score printed as such, beside a test score, is not "scored on rows it was trained on"
     (f08, f21, f26).
   - **R4.** A test score that is only printed during training, with nothing in the code acting on it, is not
     "test set used to choose"; EarlyStopping or a best-model check on the test rows is (f01 against f11, f15,
     f16, f21).
   The other four were single notebooks: f03 (a dev set chooses the epoch and is reported; the real test file
   has no labels: no), f10 (the data file repeats sentences, but the code copies nothing: no), f27 (a leaky
   cell that was never run and would stop at its first line: labelled on the code as written, yes), f30 (the
   test result led to a new feature set scored on the same rows: yes).
3. Mahdi confirmed the sheet; it is committed before anyone opens `frozen_output.csv`.

So these labels are not independent of the tool's authors. A second reader with the knowledge for it, chosen
with Dr. Kadry, will label the same 30 notebooks blind (without these labels and without the frozen output),
with the questions and the rules R1 to R4 above. Their labels go in a file of their own, and the paper reports
both and how often they agree.
