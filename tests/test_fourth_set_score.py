"""The fourth set's counts (rules.md, point 8): hits at found and at found or possible, false alarms at found,
"unsure" left out by name, and a notebook missing from the output counted as nothing named."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from score_fourth_set import read_labels, read_output, report, score  # noqa: E402

HEADER = ("id,notebook,preprocessing (yes/no/unsure),lines,overlap (yes/no/unsure),lines,"
          "test set used to choose (yes/no/unsure),lines,comment\n")


def test_the_counts_follow_rule_8(tmp_path):
    (tmp_path / "labels.csv").write_text(HEADER + "a,x,yes,,no,,yes,,\nb,x,no,,yes,,no,,\n"
                                                  "c,x,yes,,no,,unsure,,\nd,x,no,,no,,no,,\n", encoding="utf-8")
    (tmp_path / "out.csv").write_text("id,read,preprocessing,overlap,multi,rules\n"
                                      "a,True,found,no,possible,\nb,True,found,no,found,\n"
                                      "c,True,possible,no,found,\n", encoding="utf-8")
    table = score(read_labels(tmp_path / "labels.csv"), read_output(tmp_path / "out.csv"))
    pre, ovl, sel = table["preprocessing"], table["overlap"], table["test set used to choose"]
    assert pre["found"] == ["a"] and pre["found or possible"] == ["a", "c"] and pre["false alarms (found)"] == ["b"]
    assert ovl["missed"] == ["b"] and ovl["false alarms (found)"] == []          # d is not in the output: "no"
    assert sel["found"] == [] and sel["found or possible"] == ["a"] and sel["false alarms (found)"] == ["b"]
    assert sel["unsure (left out)"] == ["c"] and "c" not in sel["labelled no"]
    assert "| preprocessing | 2 | 1 of 2 | 2 of 2 | 1 of 2 | 0 |" in report(table)


def test_the_committed_labels_and_frozen_output_are_read_whole():
    folder = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "script_checks" / "fourth_set"
    labels, output = read_labels(folder / "labels.csv"), read_output(folder / "frozen_output.csv")
    assert len(labels) == len(output) == 30 and set(labels) == set(output)
    assert all(value in ("yes", "no", "unsure") for row in labels.values() for value in row.values())
