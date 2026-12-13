"""Test rows used more than once: when the script check says "found" and when only "possible"."""
from leakdeflator.script import check_text

HEAD = '''import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

df = pd.read_csv("data.csv")
X = df.drop(columns=["y"])
y = df["y"]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
'''
TWO = ("a = LogisticRegression().fit(X_train, y_train)\nb = RandomForestClassifier().fit(X_train, y_train)\n"
       "acc_a = accuracy_score(y_test, a.predict(X_test))\nacc_b = b.score(X_test, y_test)\n")
KERAS = ("from tensorflow import keras\nnet = keras.Sequential([keras.layers.Dense(1)])\n"
         'net.compile("adam", "mse")\n')


def levels(text: str) -> list:
    return sorted(f.level for f in check_text(HEAD + text, strict=True) if f.rule == "S11")


def test_two_models_scored_on_the_test_rows_and_nothing_more_is_possible():
    assert levels(TWO + "print(acc_a)\nprint(acc_b)\n") == ["possible"]


def test_a_maximum_taken_somewhere_else_does_not_make_it_found():
    assert levels('top = df["age"].max()\n' + TWO + "print(acc_a)\nprint(acc_b)\n") == ["possible"]


def test_the_better_of_two_test_scores_is_taken():
    assert levels(TWO + "best = max(acc_a, acc_b)\n") == ["found"]


def test_two_test_scores_are_compared():
    assert levels(TWO + "winner = a if acc_a > acc_b else b\n") == ["found"]


def test_test_scores_gathered_in_a_table():
    assert levels(TWO + 'results = pd.DataFrame({"model": ["logistic", "forest"], "accuracy": [acc_a, acc_b]})\n') == ["found"]


def test_test_scores_gathered_one_by_one():
    text = ("scores = {}\na = LogisticRegression().fit(X_train, y_train)\nscores[\"logistic\"] = a.score(X_test, y_test)\n"
            "b = RandomForestClassifier().fit(X_train, y_train)\nscores[\"forest\"] = b.score(X_test, y_test)\n")
    assert levels(text) == ["found"]
    appended = text.replace("scores = {}", "scores = []").replace('scores["logistic"] = a.score(X_test, y_test)',
                                                                 "scores.append(a.score(X_test, y_test))")
    appended = appended.replace('scores["forest"] = b.score(X_test, y_test)', "scores.append(b.score(X_test, y_test))")
    assert levels(appended) == ["found"]


def test_the_same_kind_of_model_tried_twice_without_a_comparison_stays_possible():
    text = ("a = KNeighborsClassifier(n_neighbors=3).fit(X_train, y_train)\nprint(a.score(X_test, y_test))\n"
            "b = KNeighborsClassifier(n_neighbors=7).fit(X_train, y_train)\nprint(b.score(X_test, y_test))\n")
    assert levels(text) == ["possible"]


def test_choosing_on_a_validation_part_and_testing_once_is_clean():
    text = ("X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, random_state=0)\n"
            "a = LogisticRegression().fit(X_fit, y_fit)\nb = RandomForestClassifier().fit(X_fit, y_fit)\n"
            "best = a if a.score(X_val, y_val) > b.score(X_val, y_val) else b\nprint(best.score(X_test, y_test))\n")
    assert levels(text) == []


def test_choosing_by_cross_validation_and_testing_once_is_clean():
    text = ("scores = {}\nfor name, model in [(\"a\", LogisticRegression()), (\"b\", RandomForestClassifier())]:\n"
            "    scores[name] = cross_val_score(model, X_train, y_train).mean()\n"
            "final = LogisticRegression().fit(X_train, y_train)\nprint(final.score(X_test, y_test))\n")
    assert levels(text) == []


def test_a_network_watched_on_the_test_rows_is_possible_until_the_code_lets_them_decide():
    once = KERAS + "net.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test))\nprint(net.evaluate(X_test, y_test))\n"
    assert levels(once) == ["possible"]
    tried = KERAS + ("for rounds in [5, 10, 20]:\n"
                     "    net.fit(X_train, y_train, epochs=rounds, validation_data=(X_test, y_test))\n")
    assert levels(tried) == ["found"]


def test_a_network_watched_on_a_validation_part_is_clean():
    text = ("X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, random_state=0)\n" + KERAS
            + "net.fit(X_fit, y_fit, epochs=20, validation_data=(X_val, y_val))\nprint(net.evaluate(X_test, y_test))\n")
    assert levels(text) == []
