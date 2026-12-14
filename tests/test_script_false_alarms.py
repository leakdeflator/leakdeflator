"""Two false alarms read out of real notebooks: every row taken with a full slice, encoders inside a wrapper."""
from leakdeflator.script import check_text

HEAD = '''import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

data = pd.read_csv("data.csv")
'''
SPLIT_AND_SCORE = ("x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)\n"
                   "model = LinearRegression().fit(x_train, y_train)\nprint(model.score(x_test, y_test))\n")
COLUMNS = "x = data.iloc[:, :-1].values\ny = data.iloc[:, -1].values\n"


def levels(text: str, rule: str = "S1") -> list:
    return sorted({f.level for f in check_text(HEAD + text, strict=True) if f.rule == rule})


# ---- a full slice of the rows is not a part of the table

def test_clustering_with_a_variable_called_test_has_no_split():
    text = ("X = data.loc[:, data.columns != 'target']\nX = MinMaxScaler().fit_transform(X)\n"
            "test_pca = PCA(n_components=2)\nx_tr_test = test_pca.fit_transform(X)\n"
            "clusters_test = KMeans(n_clusters=2).fit_predict(x_tr_test)\n")
    assert check_text(HEAD + text, strict=True) == []


def test_all_rows_and_some_columns_then_a_real_split_is_still_found():
    text = "x = data.iloc[:, 1:]\ny = data.iloc[:, 0]\nx = StandardScaler().fit_transform(x)\n" + SPLIT_AND_SCORE
    assert levels(text) == ["found"]


def test_a_part_cut_by_position_is_still_a_part():
    text = ("x = data.drop(columns=['y'])\nx = StandardScaler().fit_transform(x)\n"
            "x_train = x[:800]\nx_test = x[800:]\ny_train = data['y'][:800]\ny_test = data['y'][800:]\n"
            "model = LinearRegression().fit(x_train, y_train)\nprint(model.score(x_test, y_test))\n")
    assert levels(text) == ["found"]


# ---- encoders learn only the names of the categories, also inside a ColumnTransformer or a pipeline

def test_a_column_transformer_that_only_encodes_is_possible():
    text = COLUMNS + ("ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [3])], remainder='passthrough')\n"
                      "x = np.array(ct.fit_transform(x))\n") + SPLIT_AND_SCORE
    assert levels(text) == ["possible"]


def test_a_bare_encoder_is_possible_as_before():
    text = COLUMNS + "x = OneHotEncoder().fit_transform(x).toarray()\n" + SPLIT_AND_SCORE
    assert levels(text) == ["possible"]


def test_a_column_transformer_that_also_scales_is_found():
    text = COLUMNS + ("ct = ColumnTransformer([('encoder', OneHotEncoder(), [3]), ('scale', StandardScaler(), [0, 1])])\n"
                      "x = ct.fit_transform(x)\n") + SPLIT_AND_SCORE
    assert levels(text) == ["found"]


def test_a_scaler_as_the_remainder_is_found():
    text = COLUMNS + ("ct = ColumnTransformer([('encoder', OneHotEncoder(), [3])], remainder=StandardScaler())\n"
                      "x = ct.fit_transform(x)\n") + SPLIT_AND_SCORE
    assert levels(text) == ["found"]


def test_made_with_the_short_functions():
    encoders = COLUMNS + "x = make_column_transformer((OneHotEncoder(), [3]), (OrdinalEncoder(), [2])).fit_transform(x)\n"
    assert levels(encoders + SPLIT_AND_SCORE) == ["possible"]
    scaled = COLUMNS + "x = make_pipeline(OrdinalEncoder(), StandardScaler()).fit_transform(x)\n"
    assert levels(scaled + SPLIT_AND_SCORE) == ["found"]


# ---- a table that is called a training set and is cut again with head and tail

HEAD_TAIL = ("trainset = pd.read_csv('trainset.csv')\nseen = trainset[~trainset['item'].isnull()]\n"
             "n = int(len(seen) * 0.8)\nXy_train = seen.head(n)\nXy_test = seen.tail(len(seen) - n)\n"
             "X_train = Xy_train[['a', 'b']]\ny_train = Xy_train['item']\nX_test = Xy_test[['a', 'b']]\ny_test = Xy_test['item']\n"
             "model = LinearRegression().fit(X_train, y_train)\n")


def test_head_and_tail_of_a_training_file_are_two_parts():
    assert levels(HEAD_TAIL + "print((model.predict(X_test) == y_test).sum() / len(y_test))\n", "S9") == []


def test_scoring_on_the_head_it_was_fitted_on_is_still_found():
    assert levels(HEAD_TAIL + "print(model.score(X_train, y_train))\n", "S9") == ["found"]


# ---- rows filtered with a statistic are not features selected with it

def test_outliers_removed_by_z_score_are_a_statistic_not_a_selection():
    text = ("from scipy.stats import zscore\nframe = data.fillna(data.mean())\nz = np.abs(zscore(frame))\n"
            "frame = frame[(z < 3).all(axis=1)]\nx = frame.drop(columns=['y'])\ny = frame['y']\n" + SPLIT_AND_SCORE)
    assert levels(text, "S6") == ["found"] and levels(text, "S2") == []


def test_columns_picked_by_their_correlation_with_the_target_are_a_selection():
    text = ("corr = data.corr()\nkept = data[list(corr[(corr['y'] > 0.35) | (corr['y'] < -0.35)].index)]\n"
            "x = kept.drop(columns=['y'])\ny = kept['y']\n" + SPLIT_AND_SCORE)
    assert levels(text, "S2") == ["found"]
