"""Saying why a score is missing, and a fix that takes away most of the test rows (M4 and M5 of the main bugs
plan, 14 December 2026).

In Mahdi's PC test the Student data's answer page showed "–", "n/a" and "nan", with a warning about "too few test
rows", when the real cause was ROC AUC meeting test rows without some of the 18 grades. The page now says why in
plain words and what to try; a card whose fix takes away (or moves) more than half of the test rows says so before
anything is measured; and a warning about more than two classes names the smallest one.
"""
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from test_target_kind import grades

from leakdeflator.core.audit import Audit, small_test_warnings, unscored_warning
from leakdeflator.core.findings import Finding
from leakdeflator.core.state import AuditState
from leakdeflator.gui import controller as ctl


def grades_with_rare_ends(seed=0):
    """Grades where 0 and 20 are only in the training rows, so ROC AUC over the grades cannot be computed."""
    data = grades(seed=seed)
    rng = np.random.default_rng(seed + 1)
    split = np.where(rng.random(len(data)) < 0.25, "test", "train")
    split[data["G3"].isin([0, 20]).to_numpy()] = "train"
    return data, split


def test_a_grade_scored_as_categories_says_why_nothing_was_computed():
    data, split = grades_with_rare_ends()
    audit = Audit.from_files(data, split=split, target="G3", seed=0, task="categories")
    audit.detect()
    result = audit.quantify(n_boot=0, n_repeats=0)
    assert np.isnan(result.leaky)
    assert result.unscored["why"] == "missing_category" and "20" in result.unscored["categories"]
    key, _ = ctl.key_warnings(result.warnings)
    assert any(w.startswith("ROC AUC needs test rows of every category") for w in key)
    assert not any("too few test rows" in w for w in result.warnings)
    assert ctl.answer_lead(result).startswith("No score could be computed: ROC AUC needs test rows of every "
                                              "category")
    assert "choose \"A number\" under \"What the target is\"" in ctl.answer_lead(result)
    assert "nan" not in result.summary() and "n/a" not in result.summary()
    assert "not computed" in result.summary()


def test_scored_as_a_number_the_same_data_gets_its_scores():
    data, split = grades_with_rare_ends()
    audit = Audit.from_files(data, split=split, target="G3", seed=0)
    audit.detect()
    result = audit.quantify(n_boot=0, n_repeats=0)
    assert result.task == "regression" and not np.isnan(result.leaky) and result.unscored is None
    assert ctl.unscored_line(result) == ""


def test_the_warning_names_one_category_or_counts_the_rest():
    one = unscored_warning({"why": "missing_category", "categories": ["20"]})
    many = unscored_warning({"why": "missing_category", "categories": ["0", "19", "20"]})
    assert "none of '20'," in one and "none of '0' and 2 more," in many
    assert unscored_warning({"why": "too_few_rows"}).startswith("Some combinations of fixes left too few")


def test_the_lead_line_keeps_the_score_that_could_be_computed():
    result = SimpleNamespace(unscored={"why": "no_rows"}, leaky=0.91, corrected=float("nan"), review=None,
                             estimand="own_work", mode="retrain", metric="roc_auc", shapley={"exact_duplicates": 0})
    assert ctl.answer_lead(result) == ("The model looked like ROC AUC 0.910. The score with the leaks fixed could "
                                       "not be computed: the fixes leave no test rows to score.")
    review = SimpleNamespace(unscored={"why": "missing_category", "categories": ["2"]}, leaky=float("nan"),
                             corrected=float("nan"), review=object())
    assert "accuracy" not in ctl.unscored_line(review)      # a review keeps the metric the paper reported


def _card_case(n_affected, mode="retrain", kind="resplit", leak="hidden_groups", n_test=79):
    finding = Finding(leak, True, n_affected, n_affected / n_test, "…",
                      {"key_columns": ["absences", "G1"]} if leak == "hidden_groups" else {})
    audit = SimpleNamespace(state=SimpleNamespace(test_idx=np.arange(n_test)), mode=mode,
                            detectors={leak: SimpleNamespace(kind=kind)})
    return finding, audit


def test_a_card_warns_when_its_fix_takes_away_most_of_the_test_rows():
    finding, audit = _card_case(61)
    assert ctl.removal_warning(finding, audit) == (
        "61 of 79 test rows (77%) have the same 'absences' + 'G1' as a training row, so the fix makes a new split "
        "by it. Check that 'absences' + 'G1' really names one person or thing before measuring.")
    finding, audit = _card_case(61, mode="predictions")
    assert ctl.removal_warning(finding, audit).startswith("This fix removes 61 of 79 test rows (77%), so the "
                                                          "score with the leaks fixed rests on the 18 that are left.")
    finding, audit = _card_case(50, kind="test_filter", leak="exact_duplicates", n_test=80)
    assert ctl.removal_warning(finding, audit) == ("This fix removes 50 of 80 test rows (62%), so the score with "
                                                   "the leaks fixed rests on the 30 that are left.")


def test_a_card_stays_quiet_otherwise():
    assert ctl.removal_warning(*_card_case(39)) == ""                                   # half or less
    assert ctl.removal_warning(*_card_case(61, leak="group_leakage")) == ""             # the user's own groups
    assert ctl.removal_warning(*_card_case(3, leak="target_proxy", kind="feature_drop", n_test=4)) == ""
    finding, _ = _card_case(61)
    assert ctl.removal_warning(finding, None) == ""
    assert ctl.finding_cards([finding])[0].warning == ""                                # no audit, no warning


def test_more_than_two_classes_name_the_smallest():
    data = pd.DataFrame({"x": range(9), "y": ["a", "a", "a", "b", "b", "b", "c", "c", "c"]})
    state = AuditState(data, "y", np.arange(6), np.arange(6, 9))
    assert "smallest class" in small_test_warnings(state, "multiclass", np.arange(6, 9), grouped=True)[0]
    two = AuditState(data.assign(y=["a", "b"] * 4 + ["a"]), "y", np.arange(6), np.arange(6, 9))
    assert "smaller class" in small_test_warnings(two, "binary", np.arange(6, 9), grouped=True)[0]


def test_the_benchmark_tables_fill_empty_columns_without_a_pandas_warning():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from leakbench.report import planted_leaks

    runs = pd.DataFrame({"planted_dup": [np.nan, np.nan], "caught_by_dup": [np.nan, np.nan]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not planted_leaks(runs).any()
