"""What kind of target a column is: a number or categories (M3 of the main bugs plan, 14 December 2026).

In Mahdi's PC test the Student data's grade `G3` (0 to 20, 18 values) was read as 18 categories and scored with
ROC AUC, so no score could be computed. Whole numbers with more than 10 values that run in steps of 1 are now a
number, and the user can say which it is: `task=` in Python, `--task` on the command line, "What the target is"
under Advanced options in the window.
"""
import numpy as np
import pandas as pd
import pytest

from leakdeflator.cli import main
from leakdeflator.core.audit import Audit
from leakdeflator.core.errors import InputError
from leakdeflator.core.evaluate import detect_task, resolve_task, runs_in_order
from leakdeflator.gui import controller as ctl


def grades(n=200, seed=0) -> pd.DataFrame:
    """Made up to look like the Student data: two earlier grades and a final grade from 0 to 20."""
    rng = np.random.default_rng(seed)
    ability = rng.normal(11, 3.5, n)
    final = np.clip(np.round(ability + rng.normal(0, 1.2, n)), 0, 20).astype(int)
    final[rng.random(n) < 0.05] = 0                  # dropped out: a grade of 0, as in the real data
    return pd.DataFrame({"G1": np.round(ability + rng.normal(0, 1.5, n)).astype(int),
                         "studytime": rng.integers(1, 5, n), "G3": final})


@pytest.mark.parametrize(("values", "expected"), [
    (list(range(0, 21)) * 3, "regression"),               # grades 0 to 20
    ([0] + list(range(4, 21)), "regression"),              # the Student data's 18 values: 0, then 4 to 20
    (list(range(11)) * 2, "regression"),                   # 11 values one apart
    (list(range(10)) * 2, "multiclass"),                   # 10 values stay categories (digits 0 to 9)
    ([3, 4, 5, 6, 7, 8] * 5, "multiclass"),                # the Wine data's quality
    ([10 * k for k in range(1, 16)] * 2, "multiclass"),    # 15 class codes far apart
    (["a", "b"] * 3, "binary"),
])
def test_whole_numbers_in_steps_of_one_are_a_number(values, expected):
    assert detect_task(pd.Series(values)) == expected


def test_runs_in_order_asks_for_most_steps_to_be_one():
    assert runs_in_order([1, 2, 3, 5]) and not runs_in_order([1, 3, 5, 7]) and not runs_in_order([4])


def test_the_users_choice_wins_over_the_guess():
    many = pd.Series(list(range(15)) * 2, name="score")
    assert resolve_task(many, None) == resolve_task(many, "auto") == "regression"
    assert resolve_task(many, "categories") == "multiclass"
    assert resolve_task(pd.Series([0, 1, 0, 1]), "categories") == "binary"
    assert resolve_task(pd.Series([0, 1, 2, 1]), "number") == "regression"
    assert resolve_task(many, "binary") == "binary"                 # code that knows its task keeps it


@pytest.mark.parametrize(("values", "choice", "message"), [
    (["low", "high", "low"], "number", "cannot be scored as a number"),
    ([True, False, True], "number", "cannot be scored as a number"),
    (list(np.linspace(0, 1, 150)), "categories", "too many to score as categories"),
    ([1, 2, 3], "ordinal", "Unknown kind of target"),
    ([5, 5, 5], "number", "only one distinct value"),
])
def test_a_choice_that_cannot_work_gets_a_plain_message(values, choice, message):
    with pytest.raises(InputError, match=message):
        resolve_task(pd.Series(values, name="y"), choice)


def test_an_audit_scores_a_grade_as_a_number_unless_told_otherwise():
    data = grades()
    split = np.where(np.random.default_rng(1).random(len(data)) < 0.25, "test", "train")
    assert Audit.from_files(data, split=split, target="G3", seed=0).task == "regression"
    told = Audit.from_files(data, split=split, target="G3", seed=0, task="categories")
    assert told.task == "multiclass" and told.sources["task"] == "multiclass"


def test_the_command_line_takes_the_kind_of_target(tmp_path, capsys):
    data = grades()
    data["part"] = np.where(np.random.default_rng(1).random(len(data)) < 0.25, "test", "train")
    data.to_csv(tmp_path / "grades.csv", index=False)
    base = [str(tmp_path / "grades.csv"), "--split", "part", "--target", "G3", "--n-boot", "0", "--repeats", "0"]
    assert main(base) == 0
    assert "task: regression" in capsys.readouterr().out
    assert main([*base, "--task", "categories", "--metric", "accuracy"]) == 0
    assert "task: multiclass" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([*base, "--task", "ordinal"])


def test_the_window_offers_the_choice_and_says_what_it_used(tmp_path):
    data = grades()
    data["part"] = np.where(np.random.default_rng(1).random(len(data)) < 0.25, "test", "train")
    path = tmp_path / "grades.csv"
    data.to_csv(path, index=False)
    assert [ctl.choice_label("task", code) for code in ctl.TASK_CHOICES] == [
        "Chosen for me (default)", "A number (grade, count, price)", "Categories (classes, yes/no)"]
    request = ctl.AuditRequest(data_path=str(path), target="G3", split_column="part", task="sometimes")
    assert request.problem()[0] == "options"

    guessed = ctl.build_audit(ctl.AuditRequest(data_path=str(path), target="G3", split_column="part"))
    assert guessed.task == "regression"
    assert ctl.task_note(guessed) == ("'G3' is read as a number, guessed from its values. If it is categories, "
                                      "change \"What the target is\" under Advanced options on the first step.")
    chosen = ctl.build_audit(ctl.AuditRequest(data_path=str(path), target="G3", split_column="part",
                                              task="categories"))
    n_values = data["G3"].nunique()
    assert ctl.task_note(chosen, "categories") == (f"'G3' is read as {n_values} categories, as you chose under "
                                                   f"Advanced options.")
