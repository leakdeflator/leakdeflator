"""The replay check: scripts run for real, leaky and repaired, against what the audit replays."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import run_replay_check as check  # noqa: E402


def test_selection_on_all_rows_is_real_and_the_replay_sees_it():
    runs = check.run(seeds=1, pairs=["select_logistic"])
    (row,) = runs.to_dict("records")
    assert row["named"] and row["real_delta"] > 0.05            # the leak is found, and it does raise the score
    assert row["rebuilt_step"].startswith("your SelectKBest(") and row["rebuilt_model"].startswith("LogisticRegression(")
    assert row["stand_in_step"].startswith("SelectKBest keeping") and row["stand_in_model"] == "the tool's own"
    assert row["rebuilt_delta"] > 0.05
    summary = check.summarise(runs)
    assert "| select_logistic | 1 |" in summary and "named in 1 of 1 runs" in summary


def test_a_pipeline_as_the_model_is_replayed_whole():
    runs = check.run(seeds=1, pairs=["select_scaled_neighbours"])
    (row,) = runs.to_dict("records")
    assert row["named"]
    assert row["rebuilt_model"] == "Pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=15))"
    assert abs(row["rebuilt_delta"] - row["real_delta"]) < 0.01


def test_choosing_on_the_test_rows_is_replayed_with_the_candidates_of_the_script():
    runs = check.run(seeds=1, pairs=["pick_neighbours"])
    (row,) = runs.to_dict("records")
    assert row["rule"] == "S11" and row["named"]
    assert row["rebuilt_step"] == "the script's own 8 candidates"
    assert row["real_leaky"] >= row["real_repaired"] - 0.2 and row["rebuilt_delta"] > 0
    summary = check.summarise(runs)
    assert "| pick_neighbours | 1 |" in summary and "named in 1 of 1 runs" in summary


def test_a_forest_is_replayed_exactly_once_its_rows_come_in_the_scripts_order():
    runs = check.run(seeds=1, pairs=["select_forest"])
    (row,) = runs.to_dict("records")
    assert row["rebuilt_model"].startswith("RandomForestClassifier(")
    assert abs(row["rebuilt_delta"] - row["real_delta"]) < 1e-6


def test_a_column_transformer_is_replayed_with_the_scripts_own():
    runs = check.run(seeds=1, pairs=["columns_neighbours"])
    (row,) = runs.to_dict("records")
    assert row["named"] and row["rebuilt_step"].startswith("your ColumnTransformer(StandardScaler() on f0, f1, f2;")
    assert abs(row["rebuilt_delta"] - row["real_delta"]) < 1e-6
