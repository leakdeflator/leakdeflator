"""The label review: which notebooks are disputed, and a sheet that does not give them away."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import label_review as review  # noqa: E402

from leakdeflator.script import check  # noqa: E402

KINDS = ("preprocessing", "overlap", "multi")


def made_up():
    scripts, says = [], {}
    for i in range(30):
        name = f"nb_{i}"
        scripts.append({"name": name, "preprocessing": i % 3 == 0, "overlap": False, "multi": i % 5 == 0})
        says[name] = {"preprocessing": i % 3 == 0, "overlap": False, "multi": i % 5 == 0}
    says["nb_1"]["preprocessing"] = True        # the tool says a leak, the label says none
    says["nb_2"]["multi"] = True
    says["nb_3"]["preprocessing"] = False       # a miss is not a dispute to review here
    return scripts, says


def test_a_notebook_is_disputed_when_the_tool_says_a_leak_and_the_label_none():
    assert review.disputed(*made_up()) == [("preprocessing", "nb_1"), ("multi", "nb_2")]


def test_the_sheet_mixes_disputed_and_agreed_notebooks_and_does_not_say_which():
    rows, key = review.sheet(*made_up(), seed=1)
    assert len(rows) == len(key) == 2 + 4 * review.CONTROLS       # two kinds are disputed, overlap is not asked
    assert set(rows[0]) == {"number", "notebook", "question", "answer (yes/no)", "lines that show it", "comment"}
    assert all(row["answer (yes/no)"] == "" for row in rows)
    assert not any("disputed" in str(value) or "tool" in str(value) for row in rows for value in row.values())
    assert sorted(row["sort"] for row in key).count("disputed") == 2
    assert [row["notebook"] for row in rows] == [row["notebook"] for row in key]
    places = [row["number"] for row in key if row["sort"] == "disputed"]
    assert places != [1, 2]                                         # shuffled, not listed first
    assert review.sheet(*made_up(), seed=1) == (rows, key)          # the same seed gives the same sheet


def test_the_evidence_quotes_the_lines_of_each_finding(tmp_path):
    script = tmp_path / "nb.py"
    script.write_text("import pandas as pd\nfrom sklearn.model_selection import train_test_split\n"
                      "from sklearn.preprocessing import StandardScaler\nX = pd.read_csv('d.csv')\n"
                      "X = StandardScaler().fit_transform(X)\na, b = train_test_split(X)\n", encoding="utf-8")
    text = "\n".join(review.evidence("nb", script, "preprocessing", {"S1"}, check))
    assert "S1, line 5." in text and "5: X = StandardScaler().fit_transform(X)" in text
    assert "6: a, b = train_test_split(X)" in text
