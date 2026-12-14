"""Where the script check and the hand labels of the 99 notebooks disagree: the evidence, and a blind sheet.

    python benchmarks/label_review.py --sample <clone of GitHubAPI-Crawler>

For every notebook where LeakDeflator names a leak at the "found" level and Yang et al.'s label says there is
none, `label_review.md` quotes the lines the finding rests on. That is our reading, and we wrote the tool, so
it settles nothing by itself. `label_review_sheet.csv` is for a second person: the disputed notebooks mixed
with notebooks where the label and the tool agree, in a random order, with one yes-or-no question each and
no hint of who said what. `label_review_key.csv` says which is which and is opened after the sheet is filled.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

QUESTIONS = {
    "preprocessing": "Is a preprocessing or feature-selection step fitted on rows that are later used as test or validation rows?",
    "overlap": "Is a model scored on rows it was trained on, or are rows resampled or copied before the split?",
    "multi": "Do the test rows help to choose a model, a setting or when training stops?",
}
CONTROLS = 4        # agreed notebooks of each sort added for every kind of leak
HOW_TO = """# Label review: how to fill the sheet

For the second reader. Please do it in this order.

1. Open only `label_review_sheet.csv`. Do not open the other two files yet.
2. The notebooks are in `evaluation_materials/sample-notebooks.zip` of github.com/malusamayo/GitHubAPI-Crawler,
   under the names in the sheet.
3. For each row, read the notebook and answer the question with yes or no. Give the line numbers that made
   you decide, and a comment when it is not clear-cut. Some rows have a leak and some do not.
4. When every row is answered, send the sheet back. Only then open `label_review_key.csv` (which rows were
   disputed, and what the label and the tool said) and `label_review.md` (the tool's own reading).

The sheet mixes the disputed notebooks with notebooks where the label and the tool agree, in a random order,
so that an answer is not steered by knowing who said what.
"""


def disputed(scripts: list[dict], says: dict) -> list[tuple[str, str]]:
    """(kind, notebook) where the tool says found and the label says no leak."""
    return [(kind, s["name"]) for s in scripts for kind in QUESTIONS if says[s["name"]][kind] and not s[kind]]


def sheet(scripts: list[dict], says: dict, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """The blind sheet and its key: the disputed notebooks and, for each kind, some agreed ones."""
    rng = random.Random(seed)
    key = [{"kind": kind, "notebook": name, "label": "no", "tool": "yes", "sort": "disputed"}
           for kind, name in disputed(scripts, says)]
    for kind in QUESTIONS:
        if not any(row["kind"] == kind for row in key):
            continue
        both_yes = sorted(s["name"] for s in scripts if s[kind] and says[s["name"]][kind])
        both_no = sorted(s["name"] for s in scripts if not s[kind] and not says[s["name"]][kind])
        for names, answer in ((both_yes, "yes"), (both_no, "no")):
            for name in rng.sample(names, min(CONTROLS, len(names))):
                key.append({"kind": kind, "notebook": name, "label": answer, "tool": answer, "sort": "agreed"})
    rng.shuffle(key)
    rows = [{"number": i + 1, "notebook": row["notebook"], "question": QUESTIONS[row["kind"]], "answer (yes/no)": "",
             "lines that show it": "", "comment": ""} for i, row in enumerate(key)]
    return rows, [{"number": i + 1, **row} for i, row in enumerate(key)]


def evidence(name: str, path: Path, kind: str, rules: set, check) -> list[str]:
    """Our reading of one disputed notebook: each finding with the lines of code around it."""
    lines = path.read_text(encoding="utf-8").splitlines()
    out = [f"### {name} ({kind})", ""]
    for found in check(path):
        if found.rule not in rules or found.level != "found":
            continue
        out += [f"- **{found.rule}, line {found.line}.** {found.message}", "", "  ```python"]
        out += [f"  {number + 1}: {lines[number].rstrip()[:150]}"
                for number in range(max(0, found.line - 2), min(len(lines), found.line + 1))]
        out += ["  ```", ""]
    return out


def write(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    import run_script_compare as compare
    from compare.script_tools import MULTI_TEST, OVERLAP, PREPROCESSING, flags, names

    from leakdeflator.script import check

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sample", required=True, help="a clone of github.com/malusamayo/GitHubAPI-Crawler")
    parser.add_argument("--work", default="benchmarks/results/script_checks/work")
    parser.add_argument("--out", default="benchmarks/results/script_checks/label_review")
    parser.add_argument("--leave-out", nargs="*", default=["2021-09-29-nb_1147"])
    args = parser.parse_args(argv)
    rules = {"preprocessing": PREPROCESSING, "overlap": OVERLAP, "multi": MULTI_TEST}
    scripts = [s for s in compare.sample_scripts(Path(args.sample), Path(args.work)) if s["name"] not in args.leave_out]
    says = {}
    for script in scripts:
        found = flags("leakdeflator", script["path"]) or []
        says[script["name"]] = {kind: names(found, rules[kind], "found") for kind in rules}
    paths = {s["name"]: s["path"] for s in scripts}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = disputed(scripts, says)
    text = ["# Where the script check and the labels disagree", "",
            f"{len(scripts)} notebooks. LeakDeflator names a leak at the \"found\" level where the label says none in "
            f"{len(cases)} cases. Below are the lines each finding rests on. This is our own reading of our own "
            f"tool's output; the blind sheet next to this file is for a second person.", ""]
    for kind, name in cases:
        text += evidence(name, paths[name], kind, rules[kind], check)
    (out / "label_review.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    rows, key = sheet(scripts, says)
    if rows:
        write(rows, out / "label_review_sheet.csv")
        write(key, out / "label_review_key.csv")
    (out / "README.md").write_text(HOW_TO, encoding="utf-8")
    print(f"{len(cases)} disputed, {len(rows)} rows on the sheet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
