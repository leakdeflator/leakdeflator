"""Tables the reader did not see being loaded, and text tokenizers: found on the 99 notebooks after WP11."""
from leakdeflator.script import check_text

HEAD = '''import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
'''
FIT_SCORE = ("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)\n"
             "model = LogisticRegression().fit(X_train, y_train)\nprint(model.score(X_test, y_test))\n")


def named(text: str, level: str = "found") -> set:
    return {f.rule for f in check_text(HEAD + text, strict=True) if f.level == level}


def test_a_table_built_by_a_function_the_reader_does_not_know_and_scaled_by_hand():
    text = ("from chem import descriptors\nX = descriptors(molecules)\ny = labels\n"
            "X = (X - X.mean()) / X.std()\n" + FIT_SCORE)
    assert named(text) == {"S6"}


def test_the_same_table_split_first_is_clean():
    text = ("from chem import descriptors\nX = descriptors(molecules)\ny = labels\n"
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)\n"
            "mean, spread = X_train.mean(), X_train.std()\n"
            "model = LogisticRegression().fit((X_train - mean) / spread, y_train)\n"
            "print(model.score((X_test - mean) / spread, y_test))\n")
    assert named(text) == set()


def test_a_table_of_unknown_origin_filled_with_its_own_mean_and_split_later():
    text = ("from loader import build\ndf = build()\ndf = df.fillna(df.mean())\n"
            "scaled = (df - df.min()) / (df.max() - df.min())\nready = scaled.fillna(0)\n"
            'X = ready.drop(["y"], axis=1)\ny = ready["y"]\n' + FIT_SCORE)
    assert named(text) == {"S6"}


def test_a_part_of_unknown_origin_named_for_training_is_not_all_rows():
    text = ("from loader import parts\ntrain_part, test_part = parts()\n"
            "train_part = train_part.fillna(train_part.mean())\n"
            'model = LogisticRegression().fit(train_part.drop(["y"], axis=1), train_part["y"])\n'
            'print(model.score(test_part.drop(["y"], axis=1), test_part["y"]))\n')
    assert named(text) == set()


TOKENS = ("from keras.preprocessing.text import Tokenizer\nfrom keras.preprocessing.sequence import pad_sequences\n"
          'data = pd.read_csv("reviews.csv")\n')


def test_a_tokenizer_fitted_on_all_texts_before_the_split():
    text = TOKENS + ('tokenizer = Tokenizer(num_words=2000)\ntokenizer.fit_on_texts(data["text"].values)\n'
                     'X = pad_sequences(tokenizer.texts_to_sequences(data["text"].values))\ny = data["label"]\n' + FIT_SCORE)
    assert named(text) == {"S1"}


def test_a_tokenizer_fitted_on_the_training_texts_is_clean():
    text = TOKENS + ('train, test = train_test_split(data, test_size=0.25)\n'
                     'tokenizer = Tokenizer(num_words=2000)\ntokenizer.fit_on_texts(train["text"].values)\n'
                     'X_train = pad_sequences(tokenizer.texts_to_sequences(train["text"].values))\n'
                     'X_test = pad_sequences(tokenizer.texts_to_sequences(test["text"].values))\n'
                     'model = LogisticRegression().fit(X_train, train["label"])\nprint(model.score(X_test, test["label"]))\n')
    assert named(text) == set()


def test_a_vectorizer_fitted_on_a_column_turned_into_a_list():
    text = ("from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer\n"
            'data = pd.read_csv("reviews.csv")\nvect = CountVectorizer()\ncounts = vect.fit_transform(data["text"].tolist())\n'
            'X = TfidfTransformer().fit_transform(counts)\ny = data["label"]\n' + FIT_SCORE)
    assert named(text) == {"S1"}


def test_clusters_scored_on_the_rows_they_were_made_from_are_not_an_overlap():
    text = ("from sklearn.cluster import KMeans\nfrom sklearn.metrics import silhouette_score\n"
            'data = pd.read_csv("players.csv")\nX = data.drop(columns=["y"])\ny = data["y"]\n'
            "groups = KMeans(n_clusters=3).fit_predict(X)\nprint(silhouette_score(X, groups))\n" + FIT_SCORE)
    assert named(text) == set() and "S9" not in named(text, "possible")


SCALED = ('from sklearn.preprocessing import StandardScaler\ndata = pd.read_csv("market.csv")\n'
          "X = StandardScaler().fit_transform(data)\n")


def test_a_look_at_the_first_rows_is_not_a_split():
    text = SCALED + "print(pd.DataFrame(X[:5]))\nfirst = X[:10]\n"
    assert named(text) == set()


def test_a_cut_by_position_with_both_parts_is_still_a_split():
    text = SCALED + ('y = data["y"]\nX_a, X_b, y_a, y_b = X[:80], X[80:], y[:80], y[80:]\n'
                     "model = LogisticRegression().fit(X_a, y_a)\nprint(model.score(X_b, y_b))\n")
    assert named(text) == {"S1"}


def test_tr_in_a_name_means_training_only_next_to_a_test_part():
    alone = ('from sklearn.decomposition import PCA\ndata = pd.read_csv("market.csv")\n'
             'X = data.drop(columns=["y"])\nX_tr = PCA(n_components=2).fit_transform(X)\nprint(X_tr.shape)\n')
    assert named(alone) == set()
    paired = ('data = pd.read_csv("market.csv")\nX = data.drop(columns=["y"])\ny = data["y"]\n'
              "X = (X - X.mean()) / X.std()\nX_tr, X_te, y_tr, y_te = X[:80], X[80:], y[:80], y[80:]\n"
              "model = LogisticRegression().fit(X_tr, y_tr)\nprint(model.score(X_te, y_te))\n")
    assert named(paired) == {"S6"}
