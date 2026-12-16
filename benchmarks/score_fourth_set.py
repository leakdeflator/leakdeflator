"""Score a reader's output on the fourth set against the labels (rules.md, point 8).

    python benchmarks/score_fourth_set.py                                  # the frozen output
    python benchmarks/score_fourth_set.py --output candidate_wp15_output.csv

For each kind of leak: the notebooks labelled yes that the reader names at "found", and at "found or possible";
the notebooks labelled no that it names at "found" (false alarms); "unsure" labels are left out, by name.
A notebook the reader could not read counts as nothing named (it says "no").
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent / "results" / "script_checks" / "fourth_set"
# The labels' columns (labelling_sheet.csv) and the reader's columns (frozen_output.csv), kind by kind.
KINDS = {"preprocessing": (2, "preprocessing"), "overlap": (4, "overlap"),
         "test set used to choose": (6, "multi")}


def read_labels(path: Path) -> dict[str, dict[str, str]]:
    """{id: {kind: "yes" / "no" / "unsure"}}. The sheet repeats the header "lines", so columns go by position."""
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    return {row[0]: {kind: row[col].strip().lower() for kind, (col, _) in KINDS.items()} for row in rows if row}


def read_output(path: Path) -> dict[str, dict[str, str]]:
    """{id: {kind: "found" / "possible" / "no"}}."""
    with open(path, encoding="utf-8", newline="") as handle:
        return {row["id"]: {kind: row[column] for kind, (_, column) in KINDS.items()} for row in csv.DictReader(handle)}


def score(labels: dict, output: dict) -> dict[str, dict]:
    """The counts of rules.md, point 8, with the notebooks behind each."""
    table = {}
    for kind in KINDS:
        said = {i: output.get(i, {}).get(kind, "no") for i in labels}
        yes = sorted(i for i in labels if labels[i][kind] == "yes")
        no = sorted(i for i in labels if labels[i][kind] == "no")
        table[kind] = {
            "labelled yes": yes,
            "found": [i for i in yes if said[i] == "found"],
            "found or possible": [i for i in yes if said[i] in ("found", "possible")],
            "missed": [i for i in yes if said[i] == "no"],
            "labelled no": no,
            "false alarms (found)": [i for i in no if said[i] == "found"],
            "possible on a no": [i for i in no if said[i] == "possible"],
            "unsure (left out)": sorted(i for i in labels if labels[i][kind] == "unsure"),
        }
    return table


def report(table: dict) -> str:
    lines = ["| Kind | Labelled yes | Found | Found or possible | False alarms (found) | Possible on a no |",
             "| --- | --- | --- | --- | --- | --- |"]
    for kind, t in table.items():
        n_yes, n_no = len(t["labelled yes"]), len(t["labelled no"])
        lines.append(f"| {kind} | {n_yes} | {len(t['found'])} of {n_yes} | {len(t['found or possible'])} of {n_yes} | "
                     f"{len(t['false alarms (found)'])} of {n_no} | {len(t['possible on a no'])} |")
    lines.append("")
    for kind, t in table.items():
        lines.append(f"- {kind}: missed {', '.join(t['missed']) or 'none'}; false alarms "
                     f"{', '.join(t['false alarms (found)']) or 'none'}; possible on a no "
                     f"{', '.join(t['possible on a no']) or 'none'}"
                     + (f"; unsure {', '.join(t['unsure (left out)'])}" if t["unsure (left out)"] else ""))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--labels", default="labels.csv", help="labels file in the fourth set's folder")
    parser.add_argument("--output", default="frozen_output.csv", help="a reader's output in the same folder")
    args = parser.parse_args(argv)
    print(report(score(read_labels(HERE / args.labels), read_output(HERE / args.output))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
