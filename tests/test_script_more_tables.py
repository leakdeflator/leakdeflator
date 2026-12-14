"""Tables the reader lost on the way: np.c_ and np.r_, an empty frame filled column by column, get_group."""
from leakdeflator.script import check_text

HEAD = '''import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
'''
SPLIT_AND_SCORE = ("X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)\n"
                   "model = LinearRegression().fit(X_train, y_train)\nprint(model.score(X_test, y_test))\n")


def rules(text: str, level: str = "found") -> set:
    return {f.rule for f in check_text(HEAD + text, strict=True) if f.level == level}


# ---- np.c_ and np.r_

HOUSING = 'housing = pd.read_csv("housing.csv")\nX = np.c_[housing[["rooms", "area"]]]\ny = np.c_[housing["price"]]\n'


def test_a_model_scored_on_its_training_rows_through_np_c():
    assert "S9" in rules(HOUSING + "model = LinearRegression()\nmodel.fit(X, y)\nprint(model.score(X, y))\n")


def test_np_c_with_a_split_is_clean():
    assert rules(HOUSING + SPLIT_AND_SCORE) == set()


def test_a_scaler_fitted_on_columns_put_together_with_np_c():
    text = ('data = pd.read_csv("data.csv")\ny = data["y"]\n'
            'X = MinMaxScaler().fit_transform(np.c_[data["a"], data["b"]])\n' + SPLIT_AND_SCORE)
    assert "S1" in rules(text)


def test_training_and_test_rows_stacked_with_np_r_are_all_rows():
    text = ('data = pd.read_csv("data.csv")\nX = data.drop(columns=["y"])\ny = data["y"]\n'
            "X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)\n"
            "scaler = MinMaxScaler().fit(np.r_[X_train, X_test])\n"
            "model = LinearRegression().fit(scaler.transform(X_train), y_train)\n"
            "print(model.score(scaler.transform(X_test), y_test))\n")
    assert rules(text) & {"S1", "S8"}


# ---- an empty frame filled column by column

JOINED = ('train = pd.read_csv("train.csv")\ntest = pd.read_csv("test.csv")\nfull = pd.concat([train, test])\n'
          "imputed = pd.DataFrame()\n")
CUT = ('full_X = pd.concat([imputed, pd.get_dummies(full.Embarked)], axis=1)\n'
       "train_valid_X = full_X[0:891]\ntrain_valid_y = train.Survived\n"
       "train_X, valid_X, train_y, valid_y = train_test_split(train_valid_X, train_valid_y, train_size=0.7)\n"
       "model = LogisticRegression().fit(train_X, train_y)\nprint(model.score(valid_X, valid_y))\n")


def test_a_mean_of_all_rows_put_into_an_empty_frame():
    text = JOINED + 'imputed["Age"] = full.Age.fillna(full.Age.mean())\n' + CUT
    assert "S6" in rules(text)


def test_the_old_append_method_joins_like_concat():
    text = JOINED.replace("pd.concat([train, test])", "train.append(test, ignore_index=True)")
    found = [f for f in check_text(HEAD + text + 'imputed["Age"] = full.Age.fillna(full.Age.mean())\n' + CUT, strict=True)
             if f.rule == "S6"]
    assert found and "all rows" in found[0].message


def test_an_empty_frame_filled_without_statistics_is_clean():
    text = JOINED + 'imputed["Age"] = full.Age.fillna(0)\n' + CUT
    assert "S6" not in rules(text)


def test_an_empty_frame_used_for_results_changes_nothing():
    text = ('data = pd.read_csv("data.csv")\nX = data.drop(columns=["y"])\ny = data["y"]\n' + SPLIT_AND_SCORE
            + 'results = pd.DataFrame()\nresults["model"] = ["linear"]\nresults["r2"] = [model.score(X_test, y_test)]\n')
    assert rules(text) == set() and rules(text, "possible") == set()


# ---- one group taken out of a grouped table

def test_a_scaler_fitted_again_on_the_test_part_of_one_group():
    text = ('def one_country(name):\n    cases = pd.read_csv("cases.csv")\n    return cases.groupby("location").get_group(name)\n'
            'df = one_country("England")\nsize = int(0.7 * len(df))\ntrain = df[:size]\ntest = df[size:]\n'
            'scaler = MinMaxScaler()\ntrain[["cases"]] = scaler.fit_transform(train[["cases"]])\n'
            'test[["cases"]] = scaler.fit_transform(test[["cases"]])\n')
    assert "S8" in rules(text)


def test_the_same_with_transform_on_the_test_part_is_clean():
    text = ('df = pd.read_csv("cases.csv").groupby("location").get_group("England")\n'
            'size = int(0.7 * len(df))\ntrain = df[:size]\ntest = df[size:]\n'
            'scaler = MinMaxScaler()\ntrain[["cases"]] = scaler.fit_transform(train[["cases"]])\n'
            'test[["cases"]] = scaler.transform(test[["cases"]])\n')
    assert "S8" not in rules(text) and "S1" not in rules(text)


# ---- a model trained on the test rows

def test_a_model_trained_and_scored_on_the_test_rows():
    text = ('data = pd.read_csv("data.csv")\nX = data.drop(columns=["y"])\ny = data["y"]\n'
            "X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)\n"
            "model = LinearRegression()\nmodel.fit(X_test, y_test)\nprint(model.score(X_test, y_test))\n")
    assert "S9" in rules(text)


def test_a_model_trained_on_the_validation_part_and_scored_on_the_test_part_is_not_that():
    text = ('data = pd.read_csv("data.csv")\nX = data.drop(columns=["y"])\ny = data["y"]\n'
            "X_rest, X_test, y_rest, y_test = train_test_split(X, y, random_state=0)\n"
            "X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, random_state=0)\n"
            "model = LinearRegression()\nmodel.fit(X_val, y_val)\nprint(model.score(X_test, y_test))\n")
    assert "S9" not in rules(text)
