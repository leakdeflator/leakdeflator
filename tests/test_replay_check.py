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
