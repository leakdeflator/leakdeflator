"""Rebuild, don't run: the user's own steps and model are read from the script and built from an allow-list."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from compare.script_cases import example_data  # noqa: E402

from leakdeflator import Audit  # noqa: E402
from leakdeflator.core.evaluate import get_metric  # noqa: E402
from leakdeflator.core.sensitivity import effect_sentence, step_effect  # noqa: E402
from leakdeflator.core.state import AuditState  # noqa: E402
from leakdeflator.script import protocol_of_text  # noqa: E402

HEAD = '''import pandas as pd
from sklearn.model_selection import train_test_split
data = pd.read_csv("data.csv")
X = data.drop(columns=["y"])
y = data["y"]
'''
TAIL = '''X = {step}.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
model = {model}.fit(X_train, y_train)
print(model.score(X_test, y_test))
'''
SKLEARN = ("from sklearn.linear_model import LogisticRegression\nfrom sklearn.preprocessing import MinMaxScaler\n"
           "from sklearn.svm import LinearSVC\n")


def read(step="MinMaxScaler()", model="LogisticRegression(max_iter=500, tol=0.001)", imports=SKLEARN):
    return protocol_of_text(imports + HEAD + TAIL.format(step=step, model=model))


def test_the_model_and_the_step_are_read_with_their_settings():
    protocol = read(step="MinMaxScaler(feature_range=(0, 2))")
    assert protocol.model.ok and protocol.model.text() == "LogisticRegression(max_iter=500, tol=0.001)"
    built = protocol.model.build()
    assert isinstance(built, LogisticRegression) and built.tol == 0.001 and built.max_iter == 500
    (step,) = protocol.steps
    assert step.name == "MinMaxScaler" and isinstance(step.build(), MinMaxScaler) and step.build().feature_range == (0, 2)
    assert protocol.step("MinMaxScaler", step.line) is step and protocol.step("MinMaxScaler", 999) is None


def test_a_setting_that_is_not_written_out_stops_the_rebuild():
    protocol = read(model="LogisticRegression(tol=strength)")
    assert not protocol.model.ok and "tol" in protocol.model.reason and protocol.model.build() is None


def test_a_class_from_another_library_is_not_rebuilt_even_under_a_known_name():
    protocol = read(imports="from mylib import LogisticRegression, MinMaxScaler\n")
    assert not protocol.model.ok and "mylib" in protocol.model.reason
    assert all(not step.ok for step in protocol.steps)


def test_a_class_through_a_module_alias_is_found():
    text = ("import sklearn.linear_model as lm\nimport sklearn.preprocessing as pp\n" + HEAD
            + TAIL.format(step="pp.MinMaxScaler()", model="lm.LogisticRegression(tol=0.5)"))
    protocol = protocol_of_text(text)
    assert protocol.model.ok and protocol.model.build().tol == 0.5 and protocol.steps[0].ok


def test_settings_that_only_cost_time_or_print_are_left_out_and_big_ones_capped():
    forest = "from sklearn.ensemble import RandomForestClassifier\n"
    protocol = read(model="RandomForestClassifier(n_estimators=10**9)", imports=SKLEARN + forest)
    assert not protocol.model.ok          # 10**9 is arithmetic, not a written-out value
    protocol = read(model="RandomForestClassifier(n_jobs=-1, verbose=3, n_estimators=1000000000)", imports=SKLEARN + forest)
    built = protocol.model.build()
    assert built.n_jobs is None and built.verbose == 0 and built.n_estimators == 2000


def test_a_setting_the_class_does_not_have_stops_the_rebuild():
    protocol = read(model="LogisticRegression(no_such_setting=1)")
    assert protocol.model.ok is False or protocol.model.build() is None


def test_a_score_function_of_the_library_may_be_named():
    text = ("from sklearn.feature_selection import SelectKBest, f_classif\nfrom sklearn.linear_model import LogisticRegression\n"
            + HEAD + TAIL.format(step="SelectKBest(f_classif, k=3)", model="LogisticRegression()"))
    (step,) = protocol_of_text(text).steps
    built = step.build()
    assert step.ok and built.k == 3 and built.score_func.__name__ == "f_classif"


# ---- the measurement with the user's own step and model

AUC = get_metric("roc_auc", "binary")


def noise_state(n=200, p=40, seed=0) -> AuditState:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)]).assign(y=rng.integers(0, 2, n))
    return AuditState(frame, "y", np.arange(150), np.arange(150, 200))


def test_the_users_own_step_and_model_are_the_ones_measured():
    protocol = read()
    own = step_effect(noise_state(), "binary", AUC, "S1", "MinMaxScaler", n_boot=50,
                      own_step=protocol.steps[0], own_model=protocol.model)
    assert own.measured and own.stand_in == "your MinMaxScaler()"
    assert own.model == "LogisticRegression(max_iter=500, tol=0.001)" and own.note == ""
    sentence = effect_sentence(own.to_dict())
    assert "your own model, LogisticRegression(max_iter=500, tol=0.001)" in sentence and "your MinMaxScaler()" in sentence


def test_without_them_the_measurement_is_the_one_it_was():
    plain = step_effect(noise_state(), "binary", AUC, "S1", "MinMaxScaler", n_boot=50)
    assert plain.stand_in == "imputation and scaling" and plain.model == ""
    assert effect_sentence(plain.to_dict()).startswith("Measured with the tool's own model (imputation and scaling")


def test_a_model_that_gives_no_probabilities_falls_back_to_the_tools_model():
    protocol = read(model="LinearSVC()")
    effect = step_effect(noise_state(), "binary", AUC, "S1", "MinMaxScaler", n_boot=50,
                         own_step=protocol.steps[0], own_model=protocol.model)
    assert effect.measured and effect.model == "" and "LinearSVC" in effect.note


def test_a_step_that_was_not_rebuilt_falls_back_to_the_stand_in():
    protocol = read(step="MinMaxScaler(feature_range=limits)")
    effect = step_effect(noise_state(), "binary", AUC, "S1", "MinMaxScaler", n_boot=50,
                         own_step=protocol.steps[0], own_model=protocol.model)
    assert effect.measured and effect.stand_in == "imputation and scaling" and "feature_range" in effect.note
    assert effect.model == "LogisticRegression(max_iter=500, tol=0.001)"


def test_an_audit_uses_the_rebuilt_step_and_model(tmp_path):
    data = example_data(n=400)
    data["split"] = np.where(np.random.default_rng(5).uniform(size=len(data)) < 0.75, "train", "test")
    data.to_csv(tmp_path / "data.csv", index=False)
    script = tmp_path / "work.py"
    script.write_text(SKLEARN + HEAD.replace('X = data.drop(columns=["y"])', 'X = data[["f0", "f1", "f2", "f3"]]')
                      + TAIL.format(step="MinMaxScaler()", model="LogisticRegression(max_iter=500, tol=0.001)"), encoding="utf-8")
    audit = Audit.from_files(tmp_path / "data.csv", split="split", target="y", script=script)
    audit.detect()
    result = audit.quantify(n_boot=50)
    (effect,) = [e for e in audit.script_effects if e.rule == "S1"]
    assert effect.measured and effect.stand_in == "your MinMaxScaler()" and effect.model.startswith("LogisticRegression(")
    assert "your own model" in result.summary()


def test_the_users_own_step_sees_the_raw_columns_when_they_need_no_preparation():
    from leakdeflator.core.sensitivity import columns_for_own_step

    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [100.0, 300.0, 200.0, 400.0]})
    raw, as_written = columns_for_own_step(frame, prepare=lambda: pytest.fail("no preparation is needed"))
    assert as_written and np.array_equal(raw, frame.to_numpy())

    prepared = np.zeros((4, 3))
    gaps = frame.assign(a=[1.0, np.nan, 3.0, 4.0])
    assert columns_for_own_step(gaps, prepare=lambda: prepared) == (prepared, False) or \
        columns_for_own_step(gaps, prepare=lambda: prepared)[1] is False
    words = frame.assign(city=["x", "y", "x", "y"])
    assert columns_for_own_step(words, prepare=lambda: prepared)[1] is False
