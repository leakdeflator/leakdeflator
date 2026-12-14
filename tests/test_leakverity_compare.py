"""The head-to-head with LeakVerity: its output is read as data, and the three numbers are set side by side."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import run_leakverity_compare as compare  # noqa: E402


def test_the_numbers_of_an_audit_are_read(tmp_path):
    (tmp_path / "out.json").write_text(json.dumps({
        "reported": 0.83, "corrected": 0.62, "inflation": 0.21, "inflation_by_split": [0.25, 0.2, 0.18],
        "fixes": ["preprocessing"], "verdict": "Overstated", "fidelity_ok": True, "reason": "a\nb"}), encoding="utf-8")
    assert compare.read_result(tmp_path / "out.json") == {
        "ran": True, "reported": 0.83, "same_split": 0.25, "headline": 0.21, "fixes": "preprocessing", "verdict": "Overstated",
        "reason": "a b"}


def test_anything_else_in_the_file_is_not_taken(tmp_path):
    (tmp_path / "out.json").write_text(json.dumps({"reported": "0.9", "inflation": True, "inflation_by_split": "x",
                                                   "fixes": "rm -rf", "verdict": ["a"] * 100}), encoding="utf-8")
    read = compare.read_result(tmp_path / "out.json")
    assert read["ran"] and math.isnan(read["reported"]) and math.isnan(read["headline"]) and math.isnan(read["same_split"])
    assert read["fixes"] == "" and len(read["verdict"]) <= 40
    (tmp_path / "bad.json").write_text("not json", encoding="utf-8")
    assert compare.read_result(tmp_path / "bad.json")["ran"] is False
    assert compare.read_result(tmp_path / "missing.json")["ran"] is False


def test_the_summary_sets_the_three_side_by_side():
    rows = [{"pair": "a", "seed": 0, "real": 0.10, "ours": 0.10, "same_split": 0.10, "headline": 0.06},
            {"pair": "a", "seed": 1, "real": 0.20, "ours": 0.18, "same_split": float("nan"), "headline": float("nan")},
            {"pair": "b", "seed": 0, "real": 0.00, "ours": 0.01, "same_split": 0.00, "headline": 0.02}]
    summary = compare.summarise(rows)
    assert "| a | 2 | +0.150 | +0.100 | 0.000 | +0.060 | 0.040 | +0.140 | 0.010 | 1 of 2 |" in summary
    assert "| all | 3 | +0.100 |" in summary and "2 of 3 |" in summary
