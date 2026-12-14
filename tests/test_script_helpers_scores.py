"""Helpers with more than one return, scores written by hand, and loops that make a new model each round."""
from leakdeflator.script import check_text

HEAD = '''import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("data.csv")
X = df.drop(columns=["y"])
y = df["y"]
'''
SPLIT = "X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)\n"
HELPER = '''def sampled(method, X, y):
    if method == "original":
        return X, y
    elif method == "smote":
        return SMOTE().fit_resample(X, y)
    else:
        return RandomOverSampler().fit_resample(X, y)
'''
FIT_AND_SCORE = "model = LogisticRegression().fit(X_train, y_train)\nprint(model.score(X_test, y_test))\n"


def found(text: str, rule: str) -> list:
    return sorted(f.level for f in check_text(HEAD + text, strict=True) if f.rule == rule)


# ---- helpers with several returns

def test_a_helper_that_resamples_in_one_of_its_branches():
    text = HELPER + 'X, y = sampled("smote", X, y)\n' + SPLIT + FIT_AND_SCORE
    assert found(text, "S4") == ["found"]


def test_the_branch_that_changes_nothing_alone_is_clean():
    helper = 'def sampled(method, X, y):\n    if method == "original":\n        return X, y\n    return X.copy(), y\n'
    assert found(helper + 'X, y = sampled("original", X, y)\n' + SPLIT + FIT_AND_SCORE, "S4") == []


def test_a_helper_that_resamples_only_the_training_rows_is_clean():
    text = HELPER + SPLIT + 'X_train, y_train = sampled("smote", X_train, y_train)\n' + FIT_AND_SCORE
    assert found(text, "S4") == []
    assert found(text, "S5") == []


def test_a_helper_called_in_a_loop_over_its_options():
    text = HELPER + ('for method in ["original", "smote", "ros"]:\n    Xs, ys = sampled(method, X, y)\n'
                     "    X_train, X_test, y_train, y_test = train_test_split(Xs, ys, random_state=0)\n"
                     "    model = LogisticRegression().fit(X_train, y_train)\n"
                     "    print(method, model.score(X_test, y_test))\n")
    assert set(found(text, "S4")) == {"found"}      # one finding for each sampler


def test_a_helper_told_outright_not_to_resample_is_clean():
    helper = HELPER.replace("def sampled(method, X, y):", 'def sampled(X, y, method="original"):')
    assert found(helper + "X, y = sampled(X, y)\n" + SPLIT + FIT_AND_SCORE, "S4") == []
    assert found(HELPER + 'X, y = sampled("original", X, y)\n' + SPLIT + FIT_AND_SCORE, "S4") == []


def test_the_old_name_of_fit_resample():
    text = "X, y = SMOTE().fit_sample(X, y)\n" + SPLIT + FIT_AND_SCORE
    assert found(text, "S4") == ["found"]


def test_a_return_at_the_end_after_an_early_return():
    helper = ("def prepared(X, y, balance):\n    if not balance:\n        return X, y\n"
              "    X2, y2 = SMOTE().fit_resample(X, y)\n    return X2, y2\n")
    assert found(helper + "X, y = prepared(X, y, True)\n" + SPLIT + FIT_AND_SCORE, "S4") == ["found"]


# ---- scores written by hand

TWO_BY_HAND = ("a = Lasso().fit(X_train, y_train)\npred_a = a.predict(X_test)\n"
               "mse_a = np.mean((pred_a - y_test) ** 2)\n"
               "b = Ridge().fit(X_train, y_train)\npred_b = b.predict(X_test)\n"
               "mse_b = np.mean((y_test - pred_b) ** 2)\n")


def test_two_models_with_a_squared_error_written_by_hand():
    assert found(SPLIT + TWO_BY_HAND + "print(mse_a)\nprint(mse_b)\n", "S11") == ["found"]      # Yang's definition since WP15


def test_hand_written_errors_that_are_compared():
    assert found(SPLIT + TWO_BY_HAND + "best = min(mse_a, mse_b)\n", "S11") == ["found"]


def test_one_model_with_a_hand_written_error_is_clean():
    text = SPLIT + "a = Lasso().fit(X_train, y_train)\nprint(np.mean((a.predict(X_test) - y_test) ** 2))\n"
    assert found(text, "S11") == []


def test_a_hand_written_error_on_the_training_rows_is_seen():
    text = "a = Lasso().fit(X, y)\nprint(np.mean((a.predict(X) - y) ** 2))\n"
    assert found(text, "S9") or found(text, "S10")


def test_a_metric_called_with_keywords():
    text = SPLIT + ("a = LinearRegression().fit(X_train, y_train)\nb = Ridge().fit(X_train, y_train)\n"
                    "r_a = r2_score(y_true=y_test, y_pred=a.predict(X_test))\n"
                    "r_b = r2_score(y_true=y_test, y_pred=b.predict(X_test))\nbest = max(r_a, r_b)\n")
    assert found(text, "S11") == ["found"]


# ---- a new model in every round of a loop

def test_a_list_of_models_fitted_and_scored_on_the_test_rows():
    text = SPLIT + ("for model in [LogisticRegression(), KNeighborsClassifier(), DecisionTreeClassifier()]:\n"
                    "    model.fit(X_train, y_train)\n    print(model.score(X_test, y_test))\n")
    assert found(text, "S11") == ["found"]


def test_a_search_for_each_model_then_the_test_rows():
    text = SPLIT + ('candidates = {"knn": (KNeighborsClassifier(), {"n_neighbors": [3, 5]}),\n'
                    '              "tree": (DecisionTreeClassifier(), {"max_depth": [2, 4]})}\n'
                    "for name, (model, grid) in candidates.items():\n"
                    "    search = GridSearchCV(model, grid, cv=5)\n    search.fit(X_train, y_train)\n"
                    "    pred = search.predict(X_test)\n    print(name, accuracy_score(y_test, pred))\n")
    assert found(text, "S11") == ["found"]


def test_one_model_scored_in_a_loop_over_metrics_is_clean():
    text = SPLIT + ("model = LogisticRegression().fit(X_train, y_train)\npred = model.predict(X_test)\n"
                    "for metric in [accuracy_score, r2_score]:\n    print(metric(y_test, pred))\n")
    assert found(text, "S11") == []


def test_a_loop_over_folds_is_not_a_loop_over_models():
    text = ("from sklearn.model_selection import KFold\n"
            "for train, test in KFold(5).split(X):\n"
            "    model = LogisticRegression().fit(X.iloc[train], y.iloc[train])\n"
            "    print(model.score(X.iloc[test], y.iloc[test]))\n")
    assert found(text, "S11") == []
