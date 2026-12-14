"""Rebuild, don't run: a ColumnTransformer with written-out column names is rebuilt and run on those columns."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

from leakdeflator.core.evaluate import get_metric
from leakdeflator.core.sensitivity import effect_sentence, step_effect
from leakdeflator.core.state import AuditState
from leakdeflator.script import check_text, protocol_of_text

HEAD = '''import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
data = pd.read_csv("data.csv")
X = data.drop(columns=["y"])
y = data["y"]
'''
TAIL = ("X = columns.fit_transform(X)\nX_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)\n"
        "model = LogisticRegression(max_iter=500).fit(X_train, y_train)\nprint(model.score(X_test, y_test))\n")
BOTH = ('columns = ColumnTransformer([("num", StandardScaler(), ["a", "b"]), '
        '("cat", OneHotEncoder(handle_unknown="ignore"), ["c"])])\n')
AUC = get_metric("roc_auc", "binary")


def step_of(text: str):
    (found,) = [f for f in check_text(HEAD + text + TAIL, strict=True) if f.rule == "S1"]
    return found, protocol_of_text(HEAD + text + TAIL).step(found.step, found.line)


def test_a_column_transformer_is_rebuilt_with_its_columns():
    found, step = step_of(BOTH)
    assert found.level == "found" and step is not None and step.ok
    assert step.text() == "ColumnTransformer(StandardScaler() on a, b; OneHotEncoder(handle_unknown='ignore') on c)"
    built = step.build()
    assert isinstance(built, ColumnTransformer)
    assert [(type(t).__name__, cols) for _, t, cols in built.transformers] == [("StandardScaler", ["a", "b"]), ("OneHotEncoder", ["c"])]


def test_the_short_function_and_the_rest_passed_through():
    _, step = step_of('columns = make_column_transformer((StandardScaler(), ["a"]), remainder="passthrough")\n')
    assert step.ok and step.text() == "ColumnTransformer(StandardScaler() on a; the rest passed through)"
    assert step.build().remainder == "passthrough"


def test_columns_named_in_a_list_written_elsewhere():
    _, step = step_of('numbers = ["a", "b"]\ncolumns = ColumnTransformer([("num", StandardScaler(), numbers)])\n')
    assert step.ok and step.text() == "ColumnTransformer(StandardScaler() on a, b)"


def test_columns_given_by_position_are_not_rebuilt():
    _, step = step_of('columns = ColumnTransformer([("num", StandardScaler(), [0, 1])])\n')
    assert not step.ok and "position" in step.reason and step.build() is None


def test_a_transformer_that_cannot_be_rebuilt_stops_it():
    _, step = step_of('columns = ColumnTransformer([("f", FunctionTransformer(abs), ["a"]), ("s", StandardScaler(), ["b"])])\n')
    assert not step.ok and "FunctionTransformer" in step.reason


def table(n=300, seed=0) -> AuditState:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    frame = pd.DataFrame({"a": rng.normal(size=n) + 0.8 * y, "b": rng.normal(size=n) * 50, "d": rng.normal(size=n),
                          "c": rng.choice(["red", "green", "blue"], n), "y": y})
    return AuditState(frame, "y", np.arange(220), np.arange(220, n))


def test_the_effect_is_measured_with_the_scripts_own_column_transformer():
    _, step = step_of(BOTH)
    effect = step_effect(table(), "binary", AUC, "S1", "ColumnTransformer", n_boot=50, own_step=step)
    assert effect.measured, effect.reason
    assert effect.stand_in.startswith("your ColumnTransformer(StandardScaler() on a, b;")
    assert abs(effect.delta) < 0.05                      # a scaler fitted early moves little
    assert "your ColumnTransformer" in effect_sentence(effect.to_dict())


def test_columns_the_audited_file_does_not_have_are_said_so():
    _, step = step_of('columns = ColumnTransformer([("num", StandardScaler(), ["a", "zzz"])])\n')
    effect = step_effect(table(), "binary", AUC, "S1", "ColumnTransformer", n_boot=20, own_step=step)
    assert not effect.measured and "ColumnTransformer" in effect.reason


def test_without_a_rebuilt_one_there_is_nothing_to_run_in_its_place():
    _, step = step_of('columns = ColumnTransformer([("num", StandardScaler(), [0, 1])])\n')
    effect = step_effect(table(), "binary", AUC, "S1", "ColumnTransformer", n_boot=20, own_step=step)
    assert not effect.measured and "position" in effect.reason
