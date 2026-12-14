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


# Since WP15 the rule follows Yang et al.'s definition, which the labels of the 99 notebooks use: test rows
# that two different models are scored on are no longer an untouched test, whether or not the code compares
# the scores (decision G4 was "possible" here).

def test_two_models_scored_on_the_test_rows_is_found():
    assert levels(TWO + "print(acc_a)\nprint(acc_b)\n") == ["found"]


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


def test_the_same_kind_of_model_tried_twice_is_found():
    text = ("a = KNeighborsClassifier(n_neighbors=3).fit(X_train, y_train)\nprint(a.score(X_test, y_test))\n"
            "b = KNeighborsClassifier(n_neighbors=7).fit(X_train, y_train)\nprint(b.score(X_test, y_test))\n")
    assert levels(text) == ["found"]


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
    once = KERAS + "net.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test))\nnet.save('m.h5')\n"
    assert levels(once) == ["possible"]         # watched, never reported (reported: found since WP15)
    tried = KERAS + ("for rounds in [5, 10, 20]:\n"
                     "    net.fit(X_train, y_train, epochs=rounds, validation_data=(X_test, y_test))\n")
    assert levels(tried) == ["found"]


def test_a_network_watched_on_a_validation_part_is_clean():
    text = ("X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, random_state=0)\n" + KERAS
            + "net.fit(X_fit, y_fit, epochs=20, validation_data=(X_val, y_val))\nprint(net.evaluate(X_test, y_test))\n")
    assert levels(text) == []


# ---- what is not several models

def test_one_model_scored_with_several_metrics_is_clean():
    text = ("from sklearn.metrics import f1_score, roc_auc_score\nm = LogisticRegression().fit(X_train, y_train)\n"
            "p = m.predict(X_test)\nprint(accuracy_score(y_test, p), f1_score(y_test, p), roc_auc_score(y_test, p))\n")
    assert levels(text) == []


def test_a_wrapper_around_the_model_is_the_same_model():
    text = ("from yellowbrick.classifier import ConfusionMatrix\nm = LogisticRegression().fit(X_train, y_train)\n"
            "print(accuracy_score(y_test, m.predict(X_test)))\ncm = ConfusionMatrix(m)\ncm.fit(X_train, y_train)\n"
            "cm.score(X_test, y_test)\n")
    assert levels(text) == []


def test_two_models_each_on_its_own_data_are_clean():
    text = ('other = pd.read_csv("other.csv")\nXo = other.drop(columns=["y"])\nyo = other["y"]\n'
            "Xo_train, Xo_test, yo_train, yo_test = train_test_split(Xo, yo, random_state=0)\n"
            "a = LogisticRegression().fit(X_train, y_train)\nprint(a.score(X_test, y_test))\n"
            "b = LogisticRegression().fit(Xo_train, yo_train)\nprint(b.score(Xo_test, yo_test))\n")
    assert levels(text) == []


def test_a_model_retrained_on_all_training_rows_after_choosing_on_validation_is_clean():
    text = ("X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, random_state=0)\n"
            "a = LogisticRegression().fit(X_fit, y_fit)\nb = RandomForestClassifier().fit(X_fit, y_fit)\n"
            "best = a if a.score(X_val, y_val) > b.score(X_val, y_val) else b\nbest.fit(X_train, y_train)\n"
            "print(best.score(X_test, y_test))\n")
    assert levels(text) == []


# ---- the test rows watched during training, then reported

def test_watched_as_validation_data_and_then_reported_is_found():
    watched = KERAS + "net.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=5)\n"
    assert levels(watched + "print(net.evaluate(X_test, y_test))\n") == ["found"]
    assert levels(watched + "pred = net.predict(X_test)\nprint(accuracy_score(y_test, pred > 0.5))\n") == ["found"]


def test_watched_as_validation_data_and_never_reported_stays_possible():
    watched = KERAS + "net.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=5)\n"
    assert levels(watched + "net.save('model.h5')\n") == ["possible"]


# ---- a new model in every round, tried on the test rows

def test_predictions_on_the_test_rows_for_a_new_model_each_round_are_found():
    text = ("from sklearn.model_selection import GridSearchCV\n"
            "for name, model in {'lr': LogisticRegression(), 'rf': RandomForestClassifier()}.items():\n"
            "    grid = GridSearchCV(model, {}, cv=3)\n    grid.fit(X_train, y_train)\n    ypred = grid.predict(X_test)\n")
    assert levels(text) == ["found"]


def test_predicting_the_test_rows_once_in_a_loop_over_columns_is_clean():
    text = ("m = LogisticRegression().fit(X_train, y_train)\npred = m.predict(X_test)\n"
            "for column in X_test.columns:\n    print(column, X_test[column].mean())\n")
    assert levels(text) == []


def test_watched_as_validation_data_and_then_predicted_is_found():
    text = KERAS + ("net.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=5)\n"
                    "y_pred = net.predict(X_test)\nplt.plot(y_pred)\n")
    assert levels(text) == ["found"]
