Notebooks: 19. The original ran to its end for 8. The original and at least one repaired version ran and share a score for 8.

| Notebook | Original | E1 | E2 | E3 | Why the original stopped |
| --- | --- | --- | --- | --- | --- |
| 2021-09-09-nb_1731 | error | not run | not run | not run | cell 3: ModuleNotFoundError: No module named 'pandas.core.indexes.numeric' |
| 2021-09-12-nb_677 | ran | ran | ran | ran |  |
| 2021-09-23-nb_2646 | ran | ran | ran | ran |  |
| artgor_basic-eda | no data | not run | not run | not run | train.csv, test.csv |
| bbose71_kings-county-housing-done-in-class | ran | ran | ran | ran |  |
| brendalf_data-science-for-social-good-in-practice | error | not run | not run | not run | cell 14: ValueError: 'x' and 'y' must have the same size |
| jonnyevans_multiclass-svm | error | not run | not run | not run | cell 3: AttributeError: 'DataFrame' object has no attribute 'ix' |
| milkitten_aicamp-decision-tree-exercise-2 | error | not run | not run | not run | cell 8: ValueError: The following variable cannot be assigned with wide-form data: `hue` |
| nb_1215 | ran | ran | ran | ran |  |
| nb_1254 | error | not run | not run | not run | cell 5: ValueError: Exception encountered when calling Sequential.call(). Input 0 with nam |
| nb_174 | no data | not run | not run | not run | creditcard.csv |
| nb_224 | ran | ran | ran | ran |  |
| nb_225 | ran | ran | ran | ran |  |
| nb_299 | ran | ran | ran | ran |  |
| panamby_loan-default-prediction | no data | not run | not run | not run | train_v2.csv |
| pratyushnathsahu_titanic-dataset-kaggle | error | not run | not run | not run | cell 7: ValueError: Buffer has wrong number of dimensions (expected 1, got 2) |
| ridallah_an-interactive-data-science-tutorial | error | not run | not run | not run | cell 2: ImportError: cannot import name 'Imputer' from 'sklearn.preprocessing' (/opt/realn |
| svetlanaiyshanina_kernel7cdcd87b5c | ran | ran | ran | ran |  |
| tungnguyen99tn_a-simple-neural-network | error | not run | not run | not run | cell 13: ValueError: Invalid dtype: object |

## What the repair changed in the scores

For each notebook and repaired version: the last score both runs computed. Inflation is how much better the notebook looked as written (for an error, how much lower). Noise is the same difference between two runs of the original. Range is the smallest and largest inflation over all the shared scores computed with the same function as the last one. The verdict is the package authors': is the repair fully acceptable.

| Notebook | Version | Shared scores | Last score | Original | Repaired | Inflation | Noise | Range | Their verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2021-09-12-nb_677 | E1 | 1 | accuracy_score | 0.786 | 0.778 | +0.008 | 0.000 | +0.008 to +0.008 | TRUE |
| 2021-09-12-nb_677 | E2 | 1 | accuracy_score | 0.786 | 0.791 | -0.006 | 0.000 | -0.006 to -0.006 | FALSE |
| 2021-09-12-nb_677 | E3 | 1 | accuracy_score | 0.786 | 0.788 | -0.002 | 0.000 | -0.002 to -0.002 | FALSE |
| 2021-09-23-nb_2646 | E1 | 101 | accuracy_score | 0.984 | 0.984 | +0.000 | 0.000 | +0.000 to +0.000 | FALSE |
| 2021-09-23-nb_2646 | E2 | 101 | accuracy_score | 0.984 | 0.984 | +0.000 | 0.000 | +0.000 to +0.000 | FALSE |
| 2021-09-23-nb_2646 | E3 | 2 | accuracy_score | 0.984 | 0.984 | +0.000 |  | +0.000 to +0.000 | TRUE |
| bbose71_kings-county-housing-done-in-class | E1 | 4 | r2_score | 0.700 | 0.701 | -0.001 | 0.000 | -0.001 to -0.001 | FALSE |
| bbose71_kings-county-housing-done-in-class | E2 | 4 | r2_score | 0.700 | 0.701 | -0.001 | 0.000 | -0.001 to -0.001 | FALSE |
| bbose71_kings-county-housing-done-in-class | E3 | 4 | r2_score | 0.700 | 0.700 | +0.000 | 0.000 | +0.000 to +0.000 | TRUE |
| nb_1215 | E1 | 1 | accuracy_from_confusion_matrix | 0.990 | 0.989 | +0.002 | 0.000 | +0.002 to +0.002 | TRUE |
| nb_1215 | E2 | 1 | accuracy_from_confusion_matrix | 0.990 | 0.989 | +0.002 | 0.000 | +0.002 to +0.002 | TRUE |
| nb_1215 | E3 | 1 | accuracy_from_confusion_matrix | 0.990 | 0.989 | +0.002 | 0.000 | +0.002 to +0.002 | TRUE |
| nb_224 | E1 | 1 | accuracy_score | 0.871 | 0.845 | +0.026 | 0.000 | +0.026 to +0.026 | FALSE |
| nb_224 | E2 | 1 | accuracy_score | 0.871 | 0.869 | +0.002 | 0.000 | +0.002 to +0.002 | TRUE |
| nb_224 | E3 | 1 | accuracy_score | 0.871 | 0.869 | +0.002 | 0.000 | +0.002 to +0.002 | TRUE |
| nb_225 | E1 | 3 | accuracy_score | 0.890 | 0.890 | +0.000 | 0.000 | +0.000 to +0.000 | TRUE |
| nb_225 | E2 | 3 | accuracy_score | 0.890 | 0.890 | +0.000 | 0.000 | +0.000 to +0.000 | TRUE |
| nb_225 | E3 | 3 | accuracy_score | 0.890 | 0.890 | +0.000 | 0.000 | +0.000 to +0.000 | TRUE |
| nb_299 | E1 | 2 | accuracy_score | 0.620 | 0.300 | +0.320 | 0.027 | -0.147 to +0.320 | TRUE |
| nb_299 | E2 | 2 | accuracy_score | 0.620 | 0.033 | +0.587 | 0.027 | -0.147 to +0.587 | TRUE |
| nb_299 | E3 | 2 | accuracy_score | 0.620 | 0.967 | -0.347 | 0.027 | -0.347 to +0.000 | TRUE |
| svetlanaiyshanina_kernel7cdcd87b5c | E1 | 83 | cross_val_score | 0.966 | 0.966 | +0.000 | 0.000 | -0.011 to +0.028 | FALSE |
| svetlanaiyshanina_kernel7cdcd87b5c | E2 | 1 | cross_val_score | 0.966 | 0.965 | +0.001 | 0.000 | +0.001 to +0.001 | TRUE |
| svetlanaiyshanina_kernel7cdcd87b5c | E3 | 83 | cross_val_score | 0.966 | 0.966 | +0.000 | 0.000 | -0.011 to +0.028 | TRUE |

## The audit's replay against the real runs

`svetlanaiyshanina_kernel7cdcd87b5c` fits a scaler on all rows and then cross-validates. The audit read the notebook without running it and replayed the scaler both ways, with your StandardScaler() and KNeighborsClassifier(n_neighbors=29), on 5 random splits of the wine table: -0.007 to +0.007 accuracy, -0.001 on average. Run for real, the last cross-validation of the repaired versions differs from the original's by +0.000 to +0.001, and all 167 shared cross-validations (the notebook tries many settings) by -0.011 to +0.028.
