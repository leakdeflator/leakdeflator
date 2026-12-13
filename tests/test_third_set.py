"""The third outside set of the script check: reading its labels, the leave-out rule and the counts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import run_third_set as third  # noqa: E402
from compare import script_cases  # noqa: E402

HEADER = "notebook_id,#pairs,pairs,#sources,overlap GT (detection),overlap GT (ToCorrect),preproc GT,reason\n"


def package(folder: Path, rows: str, notebooks: dict) -> Path:
    (folder / "Experiments" / "E1").mkdir(parents=True)
    (folder / "Experiments" / "E1" / "Experiment results.csv").write_text(HEADER + rows, encoding="utf-8")
    (folder / "Original notebooks").mkdir()
    for name, text in notebooks.items():
        (folder / "Original notebooks" / f"{name}.py").write_text(text, encoding="utf-8")
    return folder


def test_a_notebook_is_leaky_when_one_of_its_pairs_is(tmp_path):
    rows = ("nb_1,2,p1,1,0,0,0,x\n"
            ",,p2,1,1,1,1,y\n"          # the second pair of nb_1: the name is on the first row only
            "nb_2,1,p1,0,0,0,0,\n")
    labels = third.labels(package(tmp_path, rows, {}))
    assert labels == {"nb_1": {"preprocessing": True, "overlap": True},
                      "nb_2": {"preprocessing": False, "overlap": False}}


def test_overlap_follows_the_detection_label_not_the_one_to_correct(tmp_path):
    labels = third.labels(package(tmp_path, "nb_1,1,p1,1,1,0,0,fit check\n", {}))
    assert labels["nb_1"]["overlap"] is True


def test_a_notebook_of_an_earlier_set_is_left_out(tmp_path):
    earlier = tmp_path / "runs.csv"
    earlier.write_text("set,name\nsample,2021-09-09-nb_1731\nyang,nb_299\nours,S1_leaky\n", encoding="utf-8")
    assert third.seen_before(earlier) == {"2021-09-09-nb_1731", "nb_299"}


def test_counts_hits_and_false_alarms_at_both_levels(tmp_path):
    leaky = script_cases.cases("S1", "leaky")[0].text
    clean = script_cases.cases("S1", "clean")[0].text
    rows = "leaky,1,p,1,0,0,1,\nclean,1,p,0,0,0,0,\ngone,1,p,1,0,0,1,\n"
    folder = package(tmp_path, rows, {"leaky": leaky, "clean": clean, "gone": leaky})
    runs = third.run(folder, leave_out={"gone"})
    assert list(runs["name"]) == ["clean", "leaky"]
    summary = third.summarise(runs, left_out=["gone"])
    assert "| Found | 1 of 1 | 0 of 1 | 0 of 0 | 0 of 2 |" in summary
    assert "gone" in summary


def test_a_file_that_cannot_be_read_counts_as_nothing_named(tmp_path):
    folder = package(tmp_path, "bad,1,p,1,0,0,1,\n", {"bad": "def broken(:\n"})
    runs = third.run(folder, leave_out=set())
    assert bool(runs.loc[0, "failed"]) and not bool(runs.loc[0, "says_preprocessing"])
