"""Real notebooks both ways: reading a notebook's cells, laying out its files, recording scores, pairing runs."""
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import run_real_notebooks as real  # noqa: E402


def notebook(path: Path, *cells) -> Path:
    body = [{"cell_type": "markdown", "source": ["# a title"]}]
    body += [{"cell_type": "code", "source": cell.splitlines(keepends=True)} for cell in cells]
    path.write_text(json.dumps({"cells": body}), encoding="utf-8")
    return path


def plain(python: str, folder: Path) -> list[str]:
    """The driver without the sandbox, for our own cells."""
    env = ["env", f"LEAK_RECORD={folder / 'record.jsonl'}", "MPLBACKEND=Agg"]
    return [*env, python, str(folder / "driver.py"), str(folder / "cells.json")]


FIT = ("import numpy as np\nfrom sklearn.linear_model import LogisticRegression\n"
       "from sklearn.metrics import accuracy_score, f1_score, mean_squared_error\n"
       "from sklearn.model_selection import GridSearchCV, cross_val_score\n"
       "rng = np.random.default_rng(0)\nX = rng.normal(size=(120, 3))\ny = (X[:, 0] > 0).astype(int)\n"
       "model = LogisticRegression().fit(X[:80], y[:80])\n")

needs_env = pytest.mark.skipif(os.name != "posix" or not shutil.which("env"), reason="runs the driver through env")


# ---- cells

def test_lines_only_jupyter_understands_are_taken_out(tmp_path):
    cells = real.cells_of(notebook(tmp_path / "n.ipynb", "%matplotlib inline\nimport os\n!pip install x\nif True:\n    %time x = 1\n",
                                   "%%time\ny = 2\n", "%%bash\nls\n", "df.head?\nz = 3\n"))
    assert cells == ["pass\nimport os\npass\nif True:\n    pass", "y = 2", "pass\nz = 3"]
    for cell in cells:
        compile(cell, "<cell>", "exec")


def test_the_dockerfile_says_where_the_files_go():
    text = ('FROM python:3.11-slim\nWORKDIR /kaggle\nRUN mkdir -p /kaggle/working /kaggle/input\n'
            'COPY ["Original dockerfiles/nb/requirements.txt", "."]\nRUN pip install -r requirements.txt\n'
            'COPY ["Original notebooks/nb.ipynb", "/kaggle/working/"]\nCOPY ["Original dockerfiles/nb/train.csv", "/kaggle/input/"]\n')
    workdir, copies, folders = real.layout(text)
    assert workdir == "/kaggle" and folders == ["/kaggle/working", "/kaggle/input"]
    assert copies == [("Original notebooks/nb.ipynb", "/kaggle/working/"), ("Original dockerfiles/nb/train.csv", "/kaggle/input/")]


def package(tmp_path: Path, dockerfile: str) -> Path:
    root = tmp_path / "package"
    (root / "Original dockerfiles" / "nb").mkdir(parents=True)
    (root / "Original notebooks").mkdir()
    (root / "Original dockerfiles" / "nb" / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    (root / "Original dockerfiles" / "nb" / "train.csv").write_text("a,y\n1,0\n", encoding="utf-8")
    notebook(root / "Original notebooks" / "nb.ipynb", "x = 1\n")
    return root


def test_files_are_laid_out_under_the_sandbox(tmp_path):
    text = ('WORKDIR /kaggle\nRUN mkdir -p /kaggle/working /kaggle/input\nCOPY ["Original notebooks/nb.ipynb", "/kaggle/working/"]\n'
            'COPY ["Original dockerfiles/nb/train.csv", "/kaggle/input/"]\nCOPY ["Original dockerfiles/nb/big.csv", "/kaggle/input/"]\n')
    root = tmp_path / "root"
    root.mkdir()
    home, missing = real.set_up(package(tmp_path, text), "nb", root)
    assert home == (root / "kaggle" / "working").resolve() and missing == ["big.csv"]
    assert (root / "kaggle" / "input" / "train.csv").read_text(encoding="utf-8") == "a,y\n1,0\n"
    cells = real.moved(['pd.read_csv("/kaggle/input/train.csv")', "pd.read_csv('../input/train.csv')", 'os.walk("/kaggle")'], root)
    assert cells == [f'pd.read_csv("{root}/kaggle/input/train.csv")', "pd.read_csv('../input/train.csv')", f'os.walk("{root}/kaggle")']


@pytest.mark.parametrize("line", ['COPY ["Original dockerfiles/nb/train.csv", "../../outside/"]',
                                  'COPY ["../secret.txt", "."]'])
def test_a_path_that_leaves_the_sandbox_or_the_package_is_refused(tmp_path, line):
    (tmp_path / "secret.txt").write_text("no", encoding="utf-8")
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ValueError):
        real.set_up(package(tmp_path, f"WORKDIR /work\n{line}\n"), "nb", root)


# ---- the recorder

@needs_env
def test_scores_are_recorded_once_each(tmp_path):
    cells = [FIT, "print(accuracy_score(y[80:], model.predict(X[80:])))\nprint(model.score(X[80:], y[80:]))\n",
             "print(f1_score(y[80:], model.predict(X[80:])))\nprint(cross_val_score(LogisticRegression(), X, y, cv=3).mean())\n",
             "search = GridSearchCV(LogisticRegression(), {'C': [0.1, 1]}, cv=3).fit(X[:80], y[:80])\n"
             "print(mean_squared_error(y[80:], search.predict(X[80:])))\n"]
    result = real.run_cells(cells, tmp_path, tmp_path, sys.executable, 120, command=plain)
    assert result["outcome"] == "ran" and result["error"] == ""
    assert [s["name"] for s in result["scores"]] == ["accuracy_score", "score", "f1_score", "cross_val_score", "mean_squared_error"]
    assert [s["cell"] for s in result["scores"]] == [2, 2, 3, 3, 4]
    assert result["scores"][0]["value"] == result["scores"][1]["value"] and result["scores"][0]["rows"] == 40


@needs_env
def test_the_first_cell_that_fails_ends_the_run(tmp_path):
    cells = [FIT + "print(model.score(X, y))\n", "undefined_name + 1\n", "print(model.score(X, y))\n"]
    result = real.run_cells(cells, tmp_path, tmp_path, sys.executable, 120, command=plain)
    assert result["outcome"] == "error" and result["error"].startswith("cell 2: NameError")
    assert len(result["scores"]) == 1


@needs_env
def test_a_confusion_matrix_counts_only_when_there_is_no_other_score(tmp_path):
    matrix = "from sklearn.metrics import confusion_matrix\nprint(confusion_matrix(y[80:], model.predict(X[80:])))\n"
    alone = real.run_cells([FIT, matrix], tmp_path, tmp_path, sys.executable, 120, command=plain)
    assert [s["name"] for s in alone["scores"]] == [real.FROM_MATRIX] and 0.5 < alone["scores"][0]["value"] <= 1
    (tmp_path / "record.jsonl").unlink()
    both = real.run_cells([FIT, matrix + "print(model.score(X[80:], y[80:]))\n"], tmp_path, tmp_path, sys.executable, 120, command=plain)
    assert [s["name"] for s in both["scores"]] == ["score"]


@needs_env
def test_an_error_is_told_in_one_plain_line(tmp_path):
    result = real.run_cells(["raise ValueError('first line\\n\\x1b[1msecond\\x1b[0m line')\n"], tmp_path, tmp_path,
                            sys.executable, 120, command=plain)
    assert result["error"] == "cell 1: ValueError: first line second line"


def test_rows_of_an_earlier_run_are_kept_for_the_other_notebooks(tmp_path):
    rows = [{"notebook": "a", "version": "E1", "position": 0, "score": "score", "original": 0.9, "repaired": 0.8,
             "inflation": 0.1, "noise": float("nan"), "rows_original": 10, "rows_repaired": 10},
            {"notebook": "b", "version": "E1", "position": 0, "score": "score", "original": 0.7, "repaired": 0.7,
             "inflation": 0.0, "noise": 0.01, "rows_original": 10, "rows_repaired": 10}]
    real.write(rows, tmp_path / "pairs.csv")
    (back,) = real.kept(tmp_path / "pairs.csv", {"b"})
    assert back["notebook"] == "a" and back["inflation"] == 0.1 and back["position"] == 0 and back["noise"] != back["noise"]
    assert real.kept(tmp_path / "none.csv", set()) == []


def test_a_record_written_by_the_notebook_itself_is_cleaned(tmp_path):
    lines = ['{"kind": "score", "name": "score", "value": 0.5, "cell": 1, "rows": 10}', "not json", '["a list"]',
             '{"kind": "score", "name": "score", "value": "0.9"}', '{"kind": "shell", "run": "rm"}', '{"kind": "done"}']
    (tmp_path / "record.jsonl").write_text("\n".join(lines), encoding="utf-8")
    assert real.read_record(tmp_path / "record.jsonl") == [
        {"kind": "score", "name": "score", "value": 0.5, "cell": 1, "rows": 10}, {"kind": "done"}]


@pytest.mark.skipif(os.name != "posix" or getattr(os, "geteuid", lambda: 1)() != 0 or not shutil.which("unshare")
                    or not shutil.which("setpriv") or not os.access(sys.executable, os.X_OK | os.R_OK)
                    or "/root/" in os.path.realpath(sys.executable), reason="needs root, unshare and an interpreter nobody can run")
def test_the_sandbox_has_no_network_and_is_not_root(tmp_path):
    cells = ["import os, socket\nassert os.getuid() != 0\nassert not os.environ.get('HTTPS_PROXY')\n"
             "try:\n    socket.create_connection(('1.1.1.1', 443), timeout=3)\n    reached = True\n"
             "except OSError:\n    reached = False\nassert not reached\n"]
    os.chmod(tmp_path, 0o755)
    result = real.run_cells(cells, tmp_path, tmp_path, sys.executable, 60)
    assert result["outcome"] == "ran", result["error"]


# ---- pairing

def score(name, value, rows=40):
    return {"kind": "score", "name": name, "value": value, "cell": 1, "rows": rows}


def test_the_same_calls_pair_one_to_one():
    a = [score("accuracy_score", 0.9), score("accuracy_score", 0.8), score("f1_score", 0.7)]
    b = [score("accuracy_score", 0.85), score("accuracy_score", 0.8), score("f1_score", 0.6)]
    assert [(x["value"], y["value"]) for x, y in real.pairs_of(a, b)] == [(0.9, 0.85), (0.8, 0.8), (0.7, 0.6)]


def test_different_calls_pair_by_name_on_the_last_number():
    a = [score("accuracy_score", 0.9), score("accuracy_score", 0.8), score("f1_score", 0.7)]
    b = [score("accuracy_score", 0.75), score("roc_auc_score", 0.6)]
    assert [(x["name"], x["value"], y["value"]) for x, y in real.pairs_of(a, b)] == [("accuracy_score", 0.8, 0.75)]


def test_for_an_error_lower_is_better():
    assert real.inflation("accuracy_score", 0.9, 0.8) == pytest.approx(0.1)
    assert real.inflation("mean_squared_error", 2.0, 2.5) == pytest.approx(0.5)


def test_the_comparison_and_its_summary():
    runs = {"original": {"outcome": "ran", "scores": [score("accuracy_score", 0.90)]},
            "original_again": {"outcome": "ran", "scores": [score("accuracy_score", 0.89)]},
            "E1": {"outcome": "ran", "scores": [score("accuracy_score", 0.80)]},
            "E2": {"outcome": "error", "scores": []},
            "E3": {"outcome": "ran", "scores": [score("f1_score", 0.5)]}}
    rows = real.compare(runs)
    assert len(rows) == 1 and rows[0]["version"] == "E1"
    assert rows[0]["inflation"] == pytest.approx(0.10) and rows[0]["noise"] == pytest.approx(0.01)
    table = [{"notebook": "nb", "version": v, "outcome": r["outcome"], "seconds": 1, "scores": len(r["scores"]), "error": ""}
             for v, r in runs.items()]
    summary = real.summarise(table, [{"notebook": "nb", **rows[0]}], {("nb", "E1"): {"their_run": "TRUE", "their_verdict": "TRUE"}})
    assert "The original ran to its end for 1." in summary
    assert "| nb | ran | ran | error | ran |" in summary
    assert "| nb | E1 | 1 | accuracy_score | 0.900 | 0.800 | +0.100 | 0.010 | +0.100 to +0.100 | TRUE |" in summary


def test_the_wine_notebook_is_replayed_without_running_it(tmp_path):
    """A stand-in for the package's notebook: a scaler fitted on all rows of the wine table, then cross-validation."""
    cell = ("from sklearn.datasets import load_wine\nfrom sklearn.model_selection import cross_val_score\n"
            "from sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.preprocessing import StandardScaler\n"
            "import pandas as pd\nwine = load_wine()\ndata = pd.DataFrame(wine.data, columns=wine.feature_names)\n"
            "data['Target'] = wine.target\nx = data.drop('Target', axis=1)\ny = data['Target']\n"
            "x_scaled = StandardScaler().fit_transform(x)\nknn = KNeighborsClassifier(n_neighbors=5)\n"
            "print(cross_val_score(knn, x_scaled, y, cv=5).mean())\nraise SystemExit('never run')\n")
    (tmp_path / "Original notebooks").mkdir()
    notebook(tmp_path / "Original notebooks" / f"{real.WINE}.ipynb", cell)
    rows = real.replay_on_wine(tmp_path, seeds=1, n_boot=20)
    assert [row["seed"] for row in rows] == [0]
    assert rows[0]["step"] == "your StandardScaler()" and rows[0]["model"] == "KNeighborsClassifier(n_neighbors=5)"
    assert all(abs(row["delta"]) < 0.05 for row in rows)
