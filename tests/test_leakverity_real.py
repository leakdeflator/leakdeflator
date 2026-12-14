"""LeakVerity on the real notebooks: the real effect taken from the accepted repair, and the table."""
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import run_leakverity_real as compare  # noqa: E402


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_the_real_effect_is_the_last_score_against_the_first_accepted_repair(tmp_path):
    for version, verdict in (("E1", "FALSE"), ("E2", "TRUE"), ("E3", "TRUE")):
        write(tmp_path / "exp" / version / "Experiment results.csv", [{"notebook_id": "nb", "Fully acceptable": verdict}])
    pair = {"notebook": "nb", "position": 0, "score": "accuracy_score", "original": 0.9, "repaired": 0.8, "noise": 0,
            "rows_original": 10, "rows_repaired": 10}
    write(tmp_path / "pairs.csv", [{**pair, "version": "E1", "inflation": 0.10},
                                    {**pair, "version": "E2", "position": 0, "inflation": 0.05},
                                    {**pair, "version": "E2", "position": 1, "inflation": 0.03},
                                    {**pair, "version": "E3", "inflation": 0.01}])
    assert compare.real_effects(tmp_path / "pairs.csv", tmp_path / "exp") == {
        "nb": {"version": "E2", "score": "accuracy_score", "original": 0.9, "effect": 0.03}}


def test_the_table_says_when_a_tool_gives_no_number():
    row = {"notebook": "nb", "in_scope": True, "real": 0.008, "score": "accuracy_score", "lv_ran": True, "lv_fixes": "",
           "lv_effect": float("nan"), "lv_verdict": "Insufficient evidence", "ours": {"preprocessing": "possible",
           "overlap": "no", "multi-test": "no"}, "our_effect": float("nan")}
    table = compare.summarise([row])
    assert ("| nb | yes | +0.008 (accuracy_score) | nothing | no number | Insufficient evidence | "
            "preprocessing possible | no number |") in table
    assert math.isnan(row["lv_effect"])
