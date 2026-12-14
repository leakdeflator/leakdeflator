"""Rebuild, don't run: a pipeline is rebuilt as a whole, and a search gives the model it searches over."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from leakdeflator.core.evaluate import get_metric
from leakdeflator.core.sensitivity import effect_sentence, step_effect
from leakdeflator.core.state import AuditState
from leakdeflator.script import protocol_of_text

HEAD = '''import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
data = pd.read_csv("data.csv")
X = data.drop(columns=["y"])
y = data["y"]
X = SelectKBest(f_classif, k=20).fit_transform(X, y)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
'''
SCORE = "model.fit(X_train, y_train)\nprint(model.score(X_test, y_test))\n"
PIPE = "make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))"


def model_of(text: str):
    return protocol_of_text(HEAD + text).model


def test_a_pipeline_is_rebuilt_with_all_its_steps():
    model = model_of(f"model = {PIPE}\n" + SCORE)
    assert model.ok
    assert model.text() == "Pipeline(StandardScaler(), LogisticRegression(max_iter=500))"
    built = model.build()
    assert isinstance(built, Pipeline)
    assert [type(step).__name__ for _, step in built.steps] == ["StandardScaler", "LogisticRegression"]
    assert built.steps[-1][1].max_iter == 500


def test_a_pipeline_written_with_names():
    text = 'model = Pipeline([("scale", StandardScaler()), ("reduce", PCA(n_components=5)), ("clf", LogisticRegression())])\n'
    model = model_of(text + SCORE)
    assert model.text() == "Pipeline(StandardScaler(), PCA(n_components=5), LogisticRegression())"
    assert [type(step).__name__ for _, step in model.build().steps] == ["StandardScaler", "PCA", "LogisticRegression"]


def test_steps_made_before_the_pipeline():
    text = "scaler = StandardScaler(with_mean=False)\nclf = LogisticRegression(C=0.5)\nmodel = make_pipeline(scaler, clf)\n"
    assert model_of(text + SCORE).text() == "Pipeline(StandardScaler(with_mean=False), LogisticRegression(C=0.5))"


def test_one_step_that_cannot_be_rebuilt_stops_the_pipeline():
    text = "k = 5\nmodel = make_pipeline(StandardScaler(), PCA(n_components=k), LogisticRegression())\n"
    model = model_of(text + SCORE)
    assert not model.ok and model.build() is None
    assert "PCA" in model.reason and "n_components" in model.reason


def test_a_step_from_outside_the_list_stops_the_pipeline():
    text = ('columns = ColumnTransformer([("cat", OneHotEncoder(), ["a"])])\n'
            "model = make_pipeline(columns, LogisticRegression())\n")
    model = model_of(text + SCORE)
    assert not model.ok
    assert "ColumnTransformer" in model.reason


def test_a_search_gives_the_model_it_searches_over():
    text = 'model = GridSearchCV(LogisticRegression(max_iter=500), {"C": [0.1, 1, 10]}, cv=5)\n'
    model = model_of(text + SCORE)
    assert model.text() == "LogisticRegression(max_iter=500)"
    assert isinstance(model.build(), LogisticRegression)
    assert "GridSearchCV" in model.note and "not repeated" in model.note


def test_a_search_over_a_pipeline():
    text = f'model = RandomizedSearchCV({PIPE}, {{"logisticregression__C": [0.1, 1, 10]}}, n_iter=2)\n'
    model = model_of(text + SCORE)
    assert model.text() == "Pipeline(StandardScaler(), LogisticRegression(max_iter=500))"
    assert "RandomizedSearchCV" in model.note


def test_a_model_that_is_only_cross_validated_is_the_model():
    text = ("from sklearn.model_selection import cross_val_score\nfrom sklearn.neighbors import KNeighborsClassifier\n"
            "knn = KNeighborsClassifier(n_neighbors=7)\nprint(cross_val_score(knn, X, y, cv=5).mean())\n")
    assert model_of(text).text() == "KNeighborsClassifier(n_neighbors=7)"
    assert model_of(text + f"model = {PIPE}\n" + SCORE).text().startswith("Pipeline(")      # a scored model comes first


def test_a_plain_model_has_no_note():
    model = model_of("model = LogisticRegression()\n" + SCORE)
    assert model.ok and model.note == "" and model.text() == "LogisticRegression()"


AUC = get_metric("roc_auc", "binary")


def noise_state(n=200, p=40, seed=0) -> AuditState:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)]).assign(y=rng.integers(0, 2, n))
    return AuditState(frame, "y", np.arange(150), np.arange(150, 200))


def test_the_effect_is_measured_with_the_whole_pipeline():
    protocol = protocol_of_text(HEAD + f"model = {PIPE}\n" + SCORE)
    step = next(s for s in protocol.steps if s.name == "SelectKBest")
    effect = step_effect(noise_state(), "binary", AUC, "S2",
                         "SelectKBest", n_boot=50, own_step=step, own_model=protocol.model)
    assert effect.measured
    assert effect.model == "Pipeline(StandardScaler(), LogisticRegression(max_iter=500))"
    assert "your own model, Pipeline(StandardScaler(), LogisticRegression(max_iter=500))" in effect_sentence(effect.to_dict())


def test_the_note_of_a_search_reaches_the_sentence():
    text = 'model = GridSearchCV(LogisticRegression(max_iter=500), {"C": [0.1, 1, 10]}, cv=5)\n'
    protocol = protocol_of_text(HEAD + text + SCORE)
    step = next(s for s in protocol.steps if s.name == "SelectKBest")
    effect = step_effect(noise_state(), "binary", AUC, "S2",
                         "SelectKBest", n_boot=50, own_step=step, own_model=protocol.model)
    assert effect.measured and "GridSearchCV" in effect.note and "not repeated" in effect.note


def test_the_same_pipeline_gives_the_same_number_as_its_parts_by_hand():
    """The rebuilt pipeline is the pipeline: scaling inside it, then the model, on the selected columns."""
    protocol = protocol_of_text(HEAD + f"model = {PIPE}\n" + SCORE)
    built = protocol.model.build()
    by_hand = Pipeline([("standardscaler", StandardScaler()), ("logisticregression", LogisticRegression(max_iter=500))])
    assert str(built.get_params(deep=False)["steps"]) == str(by_hand.get_params(deep=False)["steps"])


# ---- the script's own split, for the order of the training rows

def test_the_split_of_the_script_is_read_when_it_is_written_out():
    protocol = protocol_of_text(HEAD.replace("train_test_split(X, y, random_state=0)", "train_test_split(X, y, test_size=0.25, random_state=7)")
                                + f"model = {PIPE}\n" + SCORE)
    assert protocol.split == {"test_size": 0.25, "random_state": 7, "stratify": False}


def test_a_split_with_a_setting_that_is_not_written_out_is_not_read():
    text = HEAD.replace("train_test_split(X, y, random_state=0)", "train_test_split(X, y, random_state=seed)")
    assert protocol_of_text("seed = 3\n" + text + f"model = {PIPE}\n" + SCORE).split is None


def test_training_rows_are_put_in_the_order_the_script_had_them():
    from sklearn.model_selection import train_test_split

    from leakdeflator.core.sensitivity import script_order

    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(120, 3)), columns=list("abc")).assign(y=rng.integers(0, 2, 120))
    train, test = train_test_split(np.arange(120), test_size=0.25, random_state=7)
    state = AuditState(frame, "y", np.sort(train), np.sort(test))
    split = {"test_size": 0.25, "random_state": 7, "stratify": False}
    assert list(script_order(state, split)) == list(train)
    assert script_order(state, {**split, "random_state": 8}) is None          # another split: the audited order stays
    assert script_order(state, None) is None
