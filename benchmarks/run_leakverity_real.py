"""LeakVerity and LeakDeflator on the real notebooks of LeakageRepairPackage, against the real effect.

    sudo python benchmarks/run_leakverity_real.py --package <clone> --leakverity <clone> --python <its interpreter>

The real effect of each notebook's leak was measured in WP13 (`run_real_notebooks.py`): the notebook was run as
written and as repaired, and the scores compared (`results/script_checks/real_notebooks/real_pairs.csv`). Here
the same notebooks, as written, are given to LeakVerity, which runs them in its sandbox, repairs them and runs
them again, and to LeakDeflator's script check, which reads them. Only the notebooks that ran to their end in
WP13 are used. LeakVerity supports tabular binary classification with a hold-out split; the notebooks outside
that are run as well, and what it does with them is reported.

Each LeakVerity audit is a process of an unprivileged user without a network (see run_leakverity_compare.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# notebook -> (data file in its Dockerfile folder, target column as LeakVerity sees the raw file, in LeakVerity's scope)
NOTEBOOKS = {
    "2021-09-12-nb_677": ("weatherAUS.csv", "RainTomorrow", True),
    "2021-09-23-nb_2646": ("hypothyroid.data", "hypothyroid", True),
    "nb_1215": ("spamham.csv", "spam", True),
    "nb_224": ("bank.csv", "", True),                  # read with sep=";"; LeakVerity is left to find the target
    "nb_225": ("car.data", "", False),                 # four classes
    "bbose71_kings-county-housing-done-in-class": ("kc_house_data.csv", "price", False),     # regression, no split
    "svetlanaiyshanina_kernel7cdcd87b5c": ("", "Target", False),   # scikit-learn's wine table, cross-validation
}
VERSIONS = ("E1", "E2", "E3")


def real_effects(pairs_csv: Path, results_dir: Path) -> dict:
    """The real effect of each notebook's leak: the last shared score, against the first repair its authors accept."""
    accepted = {}
    for version in VERSIONS:
        path = results_dir / version / "Experiment results.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if (row.get("Fully acceptable") or "").strip().upper() == "TRUE":
                    accepted.setdefault(row["notebook_id"].strip(), version)
    with pairs_csv.open(encoding="utf-8", newline="") as handle:
        pairs = list(csv.DictReader(handle))
    out = {}
    for name, version in accepted.items():
        rows = [p for p in pairs if p["notebook"] == name and p["version"] == version]
        if rows:
            last = rows[-1]
            out[name] = {"version": version, "score": last["score"], "original": float(last["original"]),
                         "effect": float(last["inflation"])}
    return out


def our_reading(notebook: Path, leakdeflator_replay: Path | None) -> dict:
    """What the script check names, and the effect it measured where it measured one."""
    from compare.script_tools import MULTI_TEST, OVERLAP, PREPROCESSING

    from leakdeflator.script import check

    found = check(notebook)
    kinds = {"preprocessing": PREPROCESSING, "overlap": OVERLAP, "multi-test": MULTI_TEST}
    named = {kind: ("found" if any(f.rule in rules and f.level == "found" for f in found) else
                    "possible" if any(f.rule in rules for f in found) else "no") for kind, rules in kinds.items()}
    effect = float("nan")
    if leakdeflator_replay is not None and leakdeflator_replay.exists():
        with leakdeflator_replay.open(encoding="utf-8", newline="") as handle:
            deltas = [float(r["delta"]) for r in csv.DictReader(handle)]
        effect = sum(deltas) / len(deltas) if deltas else float("nan")
    return {"named": named, "rules": " ".join(sorted({f"{f.rule}:{f.level}" for f in found})), "effect": effect}


def wine_csv() -> bytes:
    from sklearn.datasets import load_wine

    wine = load_wine(as_frame=True)
    return wine.data.assign(Target=wine.target).to_csv(index=False).encode()


def signed(value: float) -> str:
    return "no number" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:+.3f}"


def summarise(rows: list[dict]) -> str:
    lines = ["| Notebook | In LeakVerity's scope | Real effect | LeakVerity: found | LeakVerity: effect | LeakVerity: verdict | "
             "LeakDeflator: named | LeakDeflator: effect |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        ours = ", ".join(f"{k} {v}" for k, v in r["ours"].items() if v != "no") or "nothing"
        lines.append(f"| {r['notebook']} | {'yes' if r['in_scope'] else 'no'} | {signed(r['real'])} ({r['score']}) | "
                     f"{r['lv_fixes'] or ('nothing' if r['lv_ran'] else 'did not finish')} | {signed(r['lv_effect'])} | "
                     f"{r['lv_verdict'] or '–'} | {ours} | {signed(r['our_effect'])} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    import run_leakverity_compare as lv
    import run_real_notebooks as real

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--package", required=True, help="a clone of github.com/tahh1/LeakageRepairPackage")
    parser.add_argument("--leakverity", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--pairs", default="benchmarks/results/script_checks/real_notebooks/real_pairs.csv")
    parser.add_argument("--replay", default="benchmarks/results/script_checks/real_notebooks/real_replay.csv",
                        help="LeakDeflator's replay of the wine notebook (run_real_notebooks.py --replay)")
    parser.add_argument("--out", default="benchmarks/results/script_checks/leakverity_real")
    parser.add_argument("--seconds", type=int, default=900, help="limit of one of LeakVerity's own runs")
    args = parser.parse_args(argv)
    if os.name != "posix" or os.geteuid() != 0 or not shutil.which("unshare") or not shutil.which("setpriv"):
        parser.error("the sandbox needs Linux, root, unshare and setpriv")
    package = Path(args.package).resolve()
    truth = real_effects(Path(args.pairs), package / "Experiments")
    rows = []
    for name, (data_file, target, in_scope) in NOTEBOOKS.items():
        notebook = package / "Original notebooks" / f"{name}.ipynb"
        code = "\n\n".join(real.cells_of(notebook))
        if data_file:
            data = (package / "Original dockerfiles" / name / data_file).read_bytes()
        else:
            data, data_file = wine_csv(), "wine.csv"
        result = lv.audit_in_sandbox(code, data, Path(args.leakverity).resolve(), args.python, seconds=args.seconds,
                                     data_name=data_file, target=target)
        ours = our_reading(notebook, Path(args.replay) if name == "svetlanaiyshanina_kernel7cdcd87b5c" else None)
        known = truth.get(name, {})
        rows.append({"notebook": name, "in_scope": in_scope, "real": known.get("effect", float("nan")),
                     "score": known.get("score", ""), "repair": known.get("version", ""),
                     "lv_ran": result["ran"], "lv_fixes": result["fixes"], "lv_reported": result["reported"],
                     "lv_effect": result["same_split"], "lv_headline": result["headline"], "lv_verdict": result["verdict"], "lv_reason": result["reason"],
                     "ours": ours["named"], "our_rules": ours["rules"], "our_effect": ours["effect"]})
        print(name, json.dumps({k: rows[-1][k] for k in ("lv_ran", "lv_fixes", "lv_effect", "lv_verdict", "lv_reason")}), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "leakverity_real_runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[k for k in rows[0] if k != "ours"] + ["preprocessing", "overlap", "multi-test"])
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k: v for k, v in r.items() if k != "ours"}, **r["ours"]})
    summary = summarise(rows)
    (out / "leakverity_real_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
