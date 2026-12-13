"""The third outside set of the script check: 19 notebooks labelled by other researchers.

    python benchmarks/run_third_set.py --package /path/to/LeakageRepairPackage --label before

The notebooks and their labels are those of github.com/tahh1/LeakageRepairPackage (commit 9f88908). Only the
label columns of its results table are read; no notebook is opened by a person. The rules are in
benchmarks/results/script_checks/third_set_rules.md and were fixed before the reader was changed.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare.script_tools import OVERLAP, PREPROCESSING, flags, names  # noqa: E402

KINDS = {"preprocessing": PREPROCESSING, "overlap": OVERLAP}
COLUMNS = {"preprocessing": "preproc GT", "overlap": "overlap GT (detection)"}
EARLIER = Path(__file__).resolve().parent / "results" / "script_checks" / "final_run" / "script_compare_runs.csv"


def labels(package: Path) -> dict[str, dict]:
    """name -> preprocessing, overlap. A notebook is leaky for a kind when one of its model pairs is."""
    table = package / "Experiments" / "E1" / "Experiment results.csv"
    out: dict[str, dict] = {}
    name = None
    with table.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            name = (row.get("notebook_id") or "").strip() or name      # the name is on a notebook's first row only
            if name is None:
                continue
            entry = out.setdefault(name, {kind: False for kind in KINDS})
            for kind, column in COLUMNS.items():
                entry[kind] = entry[kind] or (row.get(column) or "").strip() == "1"
    return out


def seen_before(runs: Path = EARLIER) -> set[str]:
    """The names of the notebooks of the two earlier outside sets, which are development material."""
    if not Path(runs).exists():
        return set()
    table = pd.read_csv(runs, usecols=["set", "name"])
    return set(table.loc[table["set"].isin(["sample", "yang"]), "name"])


def run(package: Path, leave_out: set[str]) -> pd.DataFrame:
    rows = []
    folder = package / "Original notebooks"
    for name, label in sorted(labels(package).items()):
        if name in leave_out:
            continue
        path = next((p for p in (folder / f"{name}.ipynb", folder / f"{name}.py") if p.exists()), None)
        found = flags("leakdeflator", path) if path is not None else None
        row = {"name": name, **label, "failed": found is None,
               "found": " ".join(sorted({f.code for f in found or [] if f.level == "found"})),
               "possible": " ".join(sorted({f.code for f in found or [] if f.level != "found"}))}
        for kind, rules in KINDS.items():
            row[f"says_{kind}"] = names(found or [], rules)
            row[f"says_{kind}_any"] = names(found or [], rules, "any")
        rows.append(row)
    return pd.DataFrame(rows)


def share(mask) -> str:
    return f"{int(mask.sum())} of {len(mask)}"


def summarise(runs: pd.DataFrame, left_out: list[str], label: str = "") -> str:
    lines = [f"## {label or 'Run'}", "",
             "| Level | Preprocessing: hits | false alarms | Overlap: hits | false alarms |",
             "| --- | --- | --- | --- | --- |"]
    for level, suffix in (("Found", ""), ("Found or possible", "_any")):
        cells = []
        for kind in KINDS:
            says = runs[f"says_{kind}{suffix}"].astype(bool)
            leaky = runs[kind].astype(bool)
            cells += [share(says[leaky]), share(says[~leaky])]
        lines.append(f"| {level} | " + " | ".join(cells) + " |")
    lines += ["", f"Notebooks counted: {len(runs)}. Could not be read: {int(runs['failed'].sum())}."]
    if left_out:
        lines.append("Left out because an earlier set has a notebook of the same name: " + ", ".join(sorted(left_out)) + ".")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--package", required=True, help="a clone of github.com/tahh1/LeakageRepairPackage")
    parser.add_argument("--label", default="before", help="the name of this run: before or after")
    parser.add_argument("--out", default="benchmarks/results/script_checks/third_set")
    args = parser.parse_args(argv)
    package = Path(args.package)
    left_out = sorted(set(labels(package)) & seen_before())
    runs = run(package, set(left_out))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / f"{args.label}_runs.csv", index=False)
    title = f"The reader {args.label} the changes of WP11" if args.label in ("before", "after") else f"Run {args.label}"
    summary = summarise(runs, left_out, title)
    (out / f"{args.label}_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
