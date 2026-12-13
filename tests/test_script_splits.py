"""Splits written by hand: the script check must see them, and must not call them "scored on training rows"."""
import pytest

from leakdeflator.script import check_text

HEAD = '''import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data.csv")
'''
XY = HEAD + 'X = df.drop(columns=["y"])\ny = df["y"]\n'
FIT_SCORE = "model = LogisticRegression().fit(X_a, y_a)\nprint(model.score(X_b, y_b))\n"
PIPE_SCORE = "model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_a, y_a)\nprint(model.score(X_b, y_b))\n"
SCALE = "X = pd.DataFrame(StandardScaler().fit_transform(X))\n"

MASK = "msk = np.random.rand(len(X)) < 0.8\nX_a, X_b = X[msk], X[~msk]\ny_a, y_b = y[msk], y[~msk]\n"
PERMUTATION = ("order = np.random.permutation(len(X))\nfirst, rest = order[:800], order[800:]\n"
               "X_a, X_b = X.iloc[first], X.iloc[rest]\ny_a, y_b = y.iloc[first], y.iloc[rest]\n")
INDEX_SPLIT = ("rows_a, rows_b = train_test_split(np.arange(len(X)), test_size=0.2)\n"
               "X_a, X_b = X.iloc[rows_a], X.iloc[rows_b]\ny_a, y_b = y.iloc[rows_a], y.iloc[rows_b]\n")
NP_SPLIT = "X_a, X_b = np.split(X, [800])\ny_a, y_b = np.split(y, [800])\n"
BY_DATE = ('X_a, X_b = X[df["day"] < "2020-01-01"], X[df["day"] >= "2020-01-01"]\n'
           'y_a, y_b = y[df["day"] < "2020-01-01"], y[df["day"] >= "2020-01-01"]\n')
FLAG = ('X_a, X_b = X[df["part"] == "train"], X[df["part"] == "test"]\n'
        'y_a, y_b = y[df["part"] == "train"], y[df["part"] == "test"]\n')
IS_TRAIN = ("X_a, X_b = X[df.is_train == 1], X[df.is_train == 0]\n"
            "y_a, y_b = y[df.is_train == 1], y[df.is_train == 0]\n")
SPLITS = {"mask": MASK, "permutation": PERMUTATION, "index_split": INDEX_SPLIT, "np_split": NP_SPLIT,
          "by_date": BY_DATE, "flag_column": FLAG, "is_train": IS_TRAIN}


def named(text: str, level: str = "found") -> set:
    return {f.rule for f in check_text(text, strict=True) if f.level == level}


@pytest.mark.parametrize("how", sorted(SPLITS))
def test_a_scaler_fitted_before_a_split_by_hand_is_found(how):
    assert named(XY + SCALE + SPLITS[how] + FIT_SCORE) == {"S1"}


@pytest.mark.parametrize("how", sorted(SPLITS))
def test_a_clean_split_by_hand_is_not_scored_on_training_rows(how):
    text = XY + SPLITS[how] + PIPE_SCORE
    assert named(text) == set()
    assert "S9" not in named(text, "possible")


def test_statistics_by_hand_before_a_mask_split_are_found():
    assert named(XY + "X = (X - X.mean()) / X.std()\n" + MASK + FIT_SCORE) == {"S6"}


def test_tensors_cut_by_a_permutation():
    text = HEAD + ('import torch\nX = torch.tensor(df.drop(columns=["y"]).values)\ny = torch.tensor(df["y"].values)\n'
                   "X = (X - X.mean(0)) / X.std(0)\norder = torch.randperm(len(X))\nfirst, rest = order[:800], order[800:]\n"
                   "model = LogisticRegression().fit(X[first], y[first])\nprint(model.score(X[rest], y[rest]))\n")
    assert named(text) == {"S6"}


def test_the_part_a_model_is_fitted_on_is_the_training_part_whatever_the_order():
    text = XY + ("msk = np.random.rand(len(X)) < 0.2\nX_b, X_a = X[msk], X[~msk]\ny_b, y_a = y[msk], y[~msk]\n"
                 "scaler = StandardScaler().fit(X_a)\nmodel = LogisticRegression().fit(scaler.transform(X_a), y_a)\n"
                 "print(model.score(scaler.transform(X_b), y_b))\n")
    assert named(text) == set()
    assert named(text, "possible") == set()


def test_scoring_the_very_part_the_model_was_fitted_on_is_still_found():
    text = XY + "msk = np.random.rand(len(X)) < 0.8\nmodel = LogisticRegression().fit(X[msk], y[msk])\nprint(model.score(X[msk], y[msk]))\n"
    assert named(text) == {"S9"}


def test_two_filters_the_reader_cannot_tell_apart_are_only_possible():
    text = XY + ('X_a, y_a = X[df["age"] > 30], y[df["age"] > 30]\nX_b, y_b = X[df["city"] == "Tyre"], y[df["city"] == "Tyre"]\n'
                 + FIT_SCORE)
    assert named(text) == set()
    assert named(text, "possible") == {"S9"}


def test_a_filter_alone_is_not_a_split():
    filtered = XY + 'keep = df["age"] > 0\nX, y = X[keep], y[keep]\n'
    split = "X_a, X_b, y_a, y_b = train_test_split(X, y)\n"
    assert named(filtered + split + PIPE_SCORE) == set()
    assert named(filtered + SCALE + split + FIT_SCORE) == {"S1"}


LOADED = HEAD + ('import pickle\nwith open("parts.pkl", "rb") as file:\n'
                 "    X_train, X_test, y_train, y_test = pickle.load(file)\n")


def test_parts_loaded_from_a_file_take_the_role_their_names_state():
    text = LOADED + ("model = LogisticRegression().fit(X_train, y_train)\n"
                     "print(model.score(X_train, y_train))\nprint(model.score(X_test, y_test))\n")
    assert named(text) == set() and named(text, "possible") == set()


def test_a_scaler_fitted_on_loaded_parts_put_together_is_found():
    text = LOADED + ("scaler = StandardScaler().fit(pd.concat([X_train, X_test]))\n"
                     "model = LogisticRegression().fit(scaler.transform(X_train), y_train)\n"
                     "print(model.score(scaler.transform(X_test), y_test))\n")
    assert named(text) == {"S1"}


def test_a_loader_told_which_part_to_load():
    text = HEAD + ('import tensorflow_datasets as tfds\nfrom tensorflow import keras\n'
                   'first = tfds.load("cifar10", split="train")\nsecond = tfds.load("cifar10", split="test")\n'
                   "model = keras.Sequential([keras.layers.Dense(1)])\nmodel.fit(first, epochs=3)\n"
                   "print(model.evaluate(second))\n")
    assert named(text) == set() and "S9" not in named(text, "possible")


def test_a_whole_file_named_train_and_split_again_still_counts():
    text = HEAD + ('train = pd.read_csv("everything.csv")\nX = train.drop(columns=["y"])\ny = train["y"]\n'
                   + SCALE + "X_a, X_b, y_a, y_b = train_test_split(X, y)\n" + FIT_SCORE)
    assert named(text) == {"S1"}
