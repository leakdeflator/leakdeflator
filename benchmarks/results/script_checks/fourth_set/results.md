# The fourth set: results (14 December 2026)

`frozen_output.csv` was opened after the labels were merged (#55, `labels.csv`). Its sha256 is the one written in
`frozen.md` (`c7bebd37…5d91`), so the file is the one made by the frozen reader before any label existed. The
counts follow `rules.md`, point 8, and come from `python benchmarks/score_fourth_set.py`.

## The frozen reader against the labels

| Kind | Labelled yes | Found | Found or possible | False alarms (found) | Possible on a "no" |
| --- | --- | --- | --- | --- | --- |
| Preprocessing | 10 | 8 of 10 | 8 of 10 | 1 of 20 | 1 |
| Overlap | 4 | 3 of 4 | 3 of 4 | 0 of 26 | 0 |
| Test set used to choose | 5 | 2 of 5 | 3 of 5 | 3 of 25 | 5 |

No label is "unsure" and every notebook was read. A "possible" on a notebook labelled no is not a false alarm
under rule 8; those are listed for completeness.

### Each miss

| Notebook | Kind | What the code does | Why the reader misses it |
| --- | --- | --- | --- |
| f14 | Preprocessing | The Box-Cox power is estimated on all rows (`boxcox_normmax`, cell 6, line 1) before the split | `boxcox_normmax` is not among the fitted steps the reader knows |
| f23 | Preprocessing | `SelectKBest` with the target on all labelled rows (cell 3, line 16), then a train/validation split (cell 4, line 20) | `X` is never defined in the notebook, so the selection is not tied to the rows that are split later |
| f18 | Overlap | `balance_data` (SMOTE, by its comment) on all rows before `train_test_split` (cell 1, lines 26 and 29) | The helper is defined in another file; the reader reads one file |
| f11 | Test set used to choose | The test windows are `validation_data` with `EarlyStopping` on `val_loss` (cell 10, lines 7-8) | Not recognised in this form (the same pattern in f15 and f21 is found) |
| f16 | Test set used to choose | A loop over C and kernel keeps the model with the best test accuracy and saves it (cell 9, lines 27-36) | The hand-written "keep the best" over a list of settings is not recognised |

f30 (test set used to choose) is named at "possible" only: the test result led the author to a new feature set,
which the markdown says and the code alone does not show.

### Each false alarm

| Notebook | Kind | The reader said | What the code does |
| --- | --- | --- | --- |
| f26 | Preprocessing | S3, preprocessing outside cross-validation (cells 1-3, line 20) | The scaler is fitted on all training rows, then a grid search cross-validates on them. See the second look below |
| f13 | Test set used to choose | S11 found at cell 22, line 10 | A hand-written accuracy loop over the test images, one model, scored once: read as picking |
| f19 | Test set used to choose | S11 found at cell 34, lines 4 and 6 | Several classifiers scored on the test rows and printed; nothing is chosen in the code. Under Yang et al.'s definition (several models scored on the same test rows) this would be a leak; under the set's question it is not |
| f24 | Test set used to choose | S11 found at cell 4, lines 28-30 | One model per dataset (lung, bladder), each scored once; the loop is over datasets, not candidates |

## A second look, after seeing the output (kept apart)

`labels.csv` stays as committed. One label looks wrong by the question's own words: in **f26** the scaler is
fitted on all training rows and a 10-fold grid search then validates on those same rows, so a step is fitted on
rows later used to validate. Claude had looked only at the final test split. Read that way, f26 is preprocessing
"yes" and the frozen reader's S3 is a hit: preprocessing would be 9 of 11 found with 0 false alarms of 19. The
same reading touches no other notebook's label (f06, f09, f22, f28 are already yes; f27 is yes from cell 5). This
is a change made after the output was seen, so it is reported beside the blind count, not in place of it, and the
second reader settles it.

## The candidate reader of #53 (not frozen; reported apart)

Pull request #53 (Mohammad, 14 December 2026, not merged) changes the rule for the test set used to choose to
follow Yang et al.: two different models scored on the same test rows is "found", with no comparison needed. It
was run on the fourth set before the labels existed (`candidate_wp15_output.csv` on its branch), after the reader
was frozen, so it is a development result.

| Kind | Found | Found or possible | False alarms (found) |
| --- | --- | --- | --- |
| Test set used to choose, frozen reader | 2 of 5 | 3 of 5 | 3 of 25 |
| Test set used to choose, #53 | 3 of 5 | 3 of 5 | 7 of 25 |

Preprocessing and overlap are the same for both. #53 adds f30 as found and four false alarms (f06, f08, f12, f25),
all notebooks that score more than one model on the test rows without choosing in the code. Against Yang et al.'s
own labels on the 99 notebooks it does better (24 of 32 found against 11 of 32); against this set's question, which
asks whether the test rows help to choose, it does worse. The two definitions differ, and the choice is decision
G4.

## What this set can and cannot show

Thirty notebooks are few; the searches favour libraries the reader knows. The labels were drafted by Claude and
confirmed by Mahdi (`README.md`), so they are not independent of the tool's authors; a second reader is to label
the same notebooks blind. The misses and false alarms above are now known, so any change made for them is
development and is reported as such (`rules.md`).
