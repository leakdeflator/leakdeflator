"""What choosing on the test set was worth: the script's candidates are rebuilt, and the test rows drawn again."""
import numpy as np
import pandas as pd

from leakdeflator.core.evaluate import get_metric
from leakdeflator.core.sensitivity import effect_sentence, selection_effect
from leakdeflator.core.state import AuditState
from leakdeflator.script import protocol_of_text

HEAD = '''import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
data = pd.read_csv("data.csv")
X = data.drop(columns=["y"])
y = data["y"]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
'''
LOOP = ("best = 0\nfor k in range(1, 16, 2):\n    knn = KNeighborsClassifier(n_neighbors=k)\n    knn.fit(X_train, y_train)\n"
        "    acc = knn.score(X_test, y_test)\n    if acc > best:\n        best = acc\nprint(best)\n")
ACCURACY = get_metric("accuracy", "binary")


def candidates(text: str) -> list[str]:
    return [c.text() for c in protocol_of_text(HEAD + text).candidates]


def noise_state(n=400, p=8, seed=0) -> AuditState:
    """Features that say nothing about the labels: every model is at chance, and the best of many only looks better."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)]).assign(y=rng.integers(0, 2, n))
    return AuditState(frame, "y", np.arange(200), np.arange(200, n))


# ---- which candidates the script has

def test_one_model_tried_with_a_range_of_a_setting():
    assert candidates(LOOP) == [f"KNeighborsClassifier(n_neighbors={k})" for k in range(1, 16, 2)]


def test_a_written_out_list_of_values():
    text = ("for depth in [2, 4, 8]:\n    tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_train, y_train)\n"
            "    print(depth, tree.score(X_test, y_test))\n")
    assert candidates(text) == [f"DecisionTreeClassifier(max_depth={d}, random_state=0)" for d in (2, 4, 8)]


def test_several_models_each_scored_on_the_test_rows():
    text = ("a = LogisticRegression(max_iter=500).fit(X_train, y_train)\nb = RandomForestClassifier(n_estimators=50).fit(X_train, y_train)\n"
            "print(max(a.score(X_test, y_test), b.score(X_test, y_test)))\n")
    assert candidates(text) == ["LogisticRegression(max_iter=500)", "RandomForestClassifier(n_estimators=50)"]


def test_a_list_of_models_gone_through_in_a_loop():
    text = ("models = [LogisticRegression(), KNeighborsClassifier(n_neighbors=3), DecisionTreeClassifier(max_depth=3)]\n"
            "for model in models:\n    model.fit(X_train, y_train)\n    print(model.score(X_test, y_test))\n")
    assert candidates(text) == ["LogisticRegression()", "KNeighborsClassifier(n_neighbors=3)", "DecisionTreeClassifier(max_depth=3)"]


def test_one_model_scored_once_has_no_candidates_to_choose_from():
    text = "model = LogisticRegression().fit(X_train, y_train)\nprint(model.score(X_test, y_test))\n"
    assert len(candidates(text)) <= 1


def test_a_range_that_is_not_written_out_is_not_expanded():
    text = LOOP.replace("range(1, 16, 2)", "range(1, limit)")
    (only,) = protocol_of_text(HEAD + "limit = 9\n" + text).candidates
    assert not only.ok and "n_neighbors" in only.reason


# ---- the measurement

def test_on_noise_the_winner_looks_better_on_the_half_it_was_picked_on():
    protocol = protocol_of_text(HEAD + LOOP)
    effect = selection_effect(noise_state(), "binary", ACCURACY, protocol.candidates, n_boot=40)
    assert effect.measured and effect.rule == "S11"
    assert effect.delta > 0.01                              # picking among eight models at chance pays
    assert effect.leaky > effect.correct and abs(effect.correct - 0.5) < 0.08
    assert effect.delta_ci[0] < effect.delta_ci[1] and effect.delta_ci[1] > 0
    assert "8 candidates" in effect.stand_in
    sentence = effect_sentence(effect.to_dict())
    assert "picked on the test rows" in sentence and "without the luck of the pick" in sentence


def test_one_candidate_far_ahead_owes_nothing_to_the_pick():
    """With real signal and one model that uses it, the same model wins in every draw: no optimism."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(rng.normal(size=(400, 4)), columns=list("abcd"))
    frame["y"] = (frame["a"] + frame["b"] > 0).astype(int)
    state = AuditState(frame, "y", np.arange(200), np.arange(200, 400))
    text = ("from sklearn.dummy import DummyClassifier\n"
            "for model in [LogisticRegression(), DecisionTreeClassifier(max_depth=1, random_state=0)]:\n"
            "    model.fit(X_train, y_train)\n    print(model.score(X_test, y_test))\n")
    effect = selection_effect(state, "binary", ACCURACY, protocol_of_text(HEAD + text).candidates, n_boot=20)
    assert effect.measured and abs(effect.delta) < 0.005


def test_the_same_seed_gives_the_same_number():
    protocol = protocol_of_text(HEAD + LOOP)
    first = selection_effect(noise_state(), "binary", ACCURACY, protocol.candidates, n_boot=20)
    again = selection_effect(noise_state(), "binary", ACCURACY, protocol.candidates, n_boot=20)
    assert first.delta == again.delta and first.delta_ci == again.delta_ci


def test_with_one_candidate_nothing_is_measured():
    protocol = protocol_of_text(HEAD + "model = LogisticRegression().fit(X_train, y_train)\nprint(model.score(X_test, y_test))\n")
    effect = selection_effect(noise_state(), "binary", ACCURACY, protocol.candidates)
    assert not effect.measured and "two" in effect.reason


def test_a_candidate_that_cannot_be_rebuilt_is_left_out_and_named():
    text = ("from mylib import Odd\nfor model in [LogisticRegression(), KNeighborsClassifier(n_neighbors=3), Odd()]:\n"
            "    model.fit(X_train, y_train)\n    print(model.score(X_test, y_test))\n")
    protocol = protocol_of_text(HEAD + text)
    effect = selection_effect(noise_state(), "binary", ACCURACY, protocol.candidates, n_boot=20)
    assert effect.measured and "2 candidates" in effect.stand_in and "Odd" in effect.note
