"""Real notebooks both ways: the notebooks of LeakageRepairPackage run as written and as repaired.

    sudo python benchmarks/run_real_notebooks.py --package <clone> --python <interpreter>

`--package` is a clone of github.com/tahh1/LeakageRepairPackage, `--python` an interpreter that has the
libraries the notebooks use. Each notebook is run cell by cell, twice as its author wrote it and once for
each repaired version in the package (E1, E2, E3). A recorder notes every score a run computes. Where the
original and a repaired version compute the same scores, the difference is what the leak was worth in that
notebook, and the difference between the two original runs says how much of that could be chance.

The notebooks are other people's code and the repairs were written by a coding agent, so nothing here is
trusted. Every run is a process of an unprivileged user, in a network namespace without a network, with an
empty environment, a time limit and a folder of its own. That needs Linux and root (unshare, setpriv).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

VERSIONS = ("original", "original_again", "E1", "E2", "E3")
NOBODY = 65534
LOWER_IS_BETTER = ("_error", "_loss", "_deviance")
FROM_MATRIX = "accuracy_from_confusion_matrix"
SKIPPED_CELLS = ("%%bash", "%%sh", "%%writefile", "%%html", "%%javascript", "%%latex", "%%markdown")

# ---- from a notebook to cells that can be run


def cells_of(notebook: Path) -> list[str]:
    """The code cells of a notebook, without the lines only Jupyter understands (%magic, !command, name?)."""
    cells = []
    for cell in json.loads(notebook.read_text(encoding="utf-8")).get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        lines = ("".join(source) if isinstance(source, list) else source).splitlines()
        if lines and lines[0].strip().startswith(SKIPPED_CELLS):
            continue
        if lines and lines[0].strip().startswith("%%"):         # %%time and the like: the rest is plain code
            lines = lines[1:]
        kept = []
        for line in lines:
            bare = line.strip()
            jupyter_only = bare.startswith(("%", "!")) or bare.endswith("?") or "get_ipython()" in bare
            kept.append(line[:len(line) - len(line.lstrip())] + "pass" if jupyter_only else line)
        cells.append("\n".join(kept))
    return cells


def layout(dockerfile: str) -> tuple[str, list[tuple[str, str]], list[str]]:
    """What a Dockerfile of the package sets up: the working folder, the files copied in, the folders made."""
    workdir, copies, folders = "/", [], []
    for line in dockerfile.splitlines():
        words = line.split(None, 1)
        if len(words) < 2:
            continue
        if words[0] == "WORKDIR":
            workdir = words[1].strip()
        elif words[0] == "COPY" and words[1].lstrip().startswith("["):
            source, target = json.loads(words[1])
            if not source.endswith("requirements.txt"):
                copies.append((source, target))
        elif words[0] == "RUN" and words[1].startswith("mkdir"):
            folders += [word for word in words[1].split()[1:] if not word.startswith("-")]
    return workdir, copies, folders


def inside(root: Path, path: str, workdir: str) -> Path:
    """A path of the container as a path under `root`. A path that climbs out of it is refused."""
    absolute = path if path.startswith("/") else f"{workdir.rstrip('/')}/{path}"
    placed = (root / absolute.lstrip("/")).resolve()
    if not placed.is_relative_to(root.resolve()):
        raise ValueError(f"{path} leaves the sandbox")
    return placed


def set_up(package: Path, name: str, root: Path) -> tuple[Path, list[str]]:
    """Lay out one notebook's files under `root` as its Dockerfile does. Returns its folder and the files missing."""
    workdir, copies, folders = layout((package / "Original dockerfiles" / name / "Dockerfile").read_text(encoding="utf-8"))
    home, missing = inside(root, ".", workdir), []
    home.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        inside(root, folder, workdir).mkdir(parents=True, exist_ok=True)
    for source, target in copies:
        given = (package / source).resolve()
        if not given.is_relative_to(package.resolve()):
            raise ValueError(f"{source} is outside the package")
        placed = inside(root, target, workdir)
        if target.endswith("/") or target == "." or (placed.is_dir() and given.is_file()):
            placed = placed / given.name
        if given.suffix == ".ipynb":
            home = placed.parent
            home.mkdir(parents=True, exist_ok=True)
            continue
        if not given.exists():
            missing.append(given.name)
            continue
        placed.parent.mkdir(parents=True, exist_ok=True)
        if given.is_dir():
            shutil.copytree(given, placed, dirs_exist_ok=True)
        else:
            shutil.copy(given, placed)
    return home, missing


def moved(cells: list[str], root: Path) -> list[str]:
    """Paths written out in the code ("/kaggle/input/...") are pointed at the sandbox."""
    tops = sorted({p.name for p in root.iterdir() if p.is_dir()})
    out = []
    for cell in cells:
        for top in tops:
            cell = re.sub(rf"""(?<=['"])/{re.escape(top)}(?=[/'"])""", lambda found, top=top: f"{root}/{top}", cell)
        out.append(cell)
    return out


# ---- the run itself: this text is the program that runs inside the sandbox

DRIVER = r'''
import functools, inspect, json, os, sys

RECORD = os.environ["LEAK_RECORD"]
state = {"cell": 0, "depth": 0}


def note(**what):
    with open(RECORD, "a", encoding="utf-8") as out:
        out.write(json.dumps(what) + "\n")


def recorded(function, name, quiet=False):
    """Note the number a scoring function gives back. Scores computed inside another one are not noted."""
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        state["depth"] += 1
        try:
            result = function(*args, **kwargs)
        finally:
            state["depth"] -= 1
        if state["depth"] == 0 and not quiet:
            try:
                value = float(result.mean()) if name == "cross_val_score" else float(result)
                rows = next((len(a) for a in args if hasattr(a, "__len__") and not isinstance(a, str)), 0)
                note(kind="score", name=name, value=value, cell=state["cell"], rows=rows)
            except Exception:
                pass            # a table of scores, not one number
        return result
    return wrapper


def install():
    import sklearn.base, sklearn.metrics, sklearn.model_selection
    from sklearn.model_selection._search import BaseSearchCV
    for name in dir(sklearn.metrics):
        function = getattr(sklearn.metrics, name)
        if inspect.isfunction(function) and (name.endswith(("_score", "_error", "_loss", "_deviance")) or name == "auc"):
            setattr(sklearn.metrics, name, recorded(function, name))
    for mixin in (sklearn.base.ClassifierMixin, sklearn.base.RegressorMixin):
        mixin.score = recorded(mixin.score, "score")
    sklearn.model_selection.cross_val_score = recorded(sklearn.model_selection.cross_val_score, "cross_val_score")
    for name in ("cross_validate", "cross_val_predict", "learning_curve", "validation_curve"):
        setattr(sklearn.model_selection, name, recorded(getattr(sklearn.model_selection, name), name, quiet=True))
    BaseSearchCV.fit = recorded(BaseSearchCV.fit, "search", quiet=True)      # the scores inside a search are its own
    matrix = sklearn.metrics.confusion_matrix

    @functools.wraps(matrix)
    def confusion_matrix(*args, **kwargs):
        result = matrix(*args, **kwargs)
        if state["depth"] == 0 and not kwargs.get("normalize"):
            try:
                note(kind="score", name="accuracy_from_confusion_matrix", value=float(result.trace() / result.sum()),
                     cell=state["cell"], rows=int(result.sum()))
            except Exception:
                pass
        return result

    sklearn.metrics.confusion_matrix = confusion_matrix


def install_keras():
    """model.evaluate gives the loss and then the metrics the model was compiled with."""
    import keras

    def evaluate(self, *args, **kwargs):
        state["depth"] += 1
        try:
            result = original(self, *args, **kwargs)
        finally:
            state["depth"] -= 1
        if state["depth"] == 0 and not kwargs.get("return_dict"):
            values = result if isinstance(result, (list, tuple)) else [result]
            rows = len(args[0]) if args and hasattr(args[0], "__len__") else 0
            for position, value in enumerate(values):
                name = "keras_loss" if position == 0 else f"keras_metric_{position}"
                note(kind="score", name=name, value=float(value), cell=state["cell"], rows=rows)
        return result

    original = keras.Model.evaluate
    keras.Model.evaluate = evaluate
    keras.Model.fit = recorded(keras.Model.fit, "fit", quiet=True)       # the scores during training are its own


install()
cells = json.load(open(sys.argv[1], encoding="utf-8"))
if any("keras" in source or "tensorflow" in source for source in cells):
    try:
        install_keras()
    except ImportError:
        pass                # the first cell that imports it will say so
names = {"__name__": "__main__", "display": lambda *a, **k: None}
for number, source in enumerate(cells, start=1):
    state["cell"] = number
    try:
        exec(compile(source, f"<cell {number}>", "exec"), names)
    except BaseException as error:          # like "Run all": the first cell that fails ends the run
        note(kind="error", cell=number, error=type(error).__name__, message=str(error)[:300])
        sys.exit(1)
note(kind="done")
'''


def read_record(path: Path) -> list[dict]:
    """The lines the run wrote. They come from untrusted code: anything that is not a plain record is dropped."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[:100000]:
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if not isinstance(item, dict) or item.get("kind") not in ("score", "error", "done"):
            continue
        if item["kind"] == "score":
            if not isinstance(item.get("name"), str) or not isinstance(item.get("value"), (int, float)):
                continue
            item = {"kind": "score", "name": item["name"][:60], "value": float(item["value"]),
                    "cell": int(item.get("cell", 0)), "rows": int(item.get("rows", 0))}
        out.append(item)
    return out


def sandboxed(python: str, folder: Path) -> list[str]:
    """The command that runs the driver with no network, as nobody, with an empty environment."""
    return ["unshare", "--net", "setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups",
            "env", "-i", "PATH=/usr/bin:/bin", f"HOME={folder}", "MPLBACKEND=Agg", "OMP_NUM_THREADS=2",
            f"LEAK_RECORD={folder / 'record.jsonl'}", python, "-I", str(folder / "driver.py"), str(folder / "cells.json")]


def run_cells(cells: list[str], folder: Path, home: Path, python: str, seconds: int, command=sandboxed) -> dict:
    """Run the cells in `home` and read back what was recorded."""
    (folder / "driver.py").write_text(DRIVER, encoding="utf-8")
    (folder / "cells.json").write_text(json.dumps(cells), encoding="utf-8")
    if command is sandboxed:
        for path in [folder, *folder.rglob("*")]:
            os.chown(path, NOBODY, NOBODY)
    started = time.time()
    process = subprocess.Popen(command(python, folder), cwd=home, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               start_new_session=True)
    try:
        process.wait(timeout=seconds)
        timed_out = False
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        timed_out = True
    record = read_record(folder / "record.jsonl")
    error = next((r for r in record if r["kind"] == "error"), None)
    outcome = "timeout" if timed_out else "ran" if any(r["kind"] == "done" for r in record) else "error"
    scores = [r for r in record if r["kind"] == "score"]
    # a confusion matrix stands in for a score only in a run that computes no other one
    scores = [s for s in scores if s["name"] != FROM_MATRIX] or scores
    why = f"cell {error.get('cell')}: {error.get('error')}: {error.get('message')}" if error else ""
    why = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", why).split())[:200]         # one plain line
    return {"outcome": outcome, "seconds": round(time.time() - started, 1), "scores": scores, "error": why}


# ---- the two runs side by side


def pairs_of(original: list[dict], repaired: list[dict]) -> list[tuple[dict, dict]]:
    """The scores both runs computed. The same calls in the same order pair up one to one; otherwise, for each
    scoring function both used, the last number of each run."""
    if [s["name"] for s in original] == [s["name"] for s in repaired]:
        return list(zip(original, repaired))
    last = {s["name"]: s for s in repaired}
    return [(s, last[s["name"]]) for s in {s["name"]: s for s in original}.values() if s["name"] in last]


def inflation(name: str, original: float, repaired: float) -> float:
    """How much better the notebook looked as written than repaired. For an error, lower is better."""
    return repaired - original if name.endswith(LOWER_IS_BETTER) else original - repaired


def compare(runs: dict) -> list[dict]:
    """One row for each score the original and a repaired version share."""
    rows = []
    again = runs.get("original_again", {"scores": [], "outcome": ""})
    noise = {(a["name"], i): abs(a["value"] - b["value"])
             for i, (a, b) in enumerate(pairs_of(runs["original"]["scores"], again["scores"]))} if again["outcome"] == "ran" else {}
    for version in ("E1", "E2", "E3"):
        if runs["original"]["outcome"] != "ran" or runs.get(version, {}).get("outcome") != "ran":
            continue
        for position, (a, b) in enumerate(pairs_of(runs["original"]["scores"], runs[version]["scores"])):
            rows.append({"version": version, "position": position, "score": a["name"], "original": a["value"],
                         "repaired": b["value"], "inflation": inflation(a["name"], a["value"], b["value"]),
                         "noise": noise.get((a["name"], position), float("nan")),
                         "rows_original": a["rows"], "rows_repaired": b["rows"]})
    return rows


def assessments(package: Path) -> dict:
    """What the package's authors say of each repair: does it run, is it fully acceptable."""
    out = {}
    for version in ("E1", "E2", "E3"):
        path = package / "Experiments" / version / "Experiment results.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                out[(row.get("notebook_id", "").strip(), version)] = {
                    "their_run": (row.get("notebook executes?") or "").strip().upper()[:5],
                    "their_verdict": (row.get("Fully acceptable") or "").strip().upper()[:5]}
    return out


def run_notebook(package: Path, name: str, python: str, seconds: int, versions=VERSIONS) -> tuple[list[dict], list[dict]]:
    runs, rows = {}, []
    for version in versions:
        if version.startswith("original"):
            notebook = package / "Original notebooks" / f"{name}.ipynb"
        else:
            notebook = package / "Experiments" / version / "Fixed notebooks" / f"{name}.ipynb"
        with tempfile.TemporaryDirectory(prefix="realnb_") as tmp:
            folder = Path(tmp)
            os.chmod(folder, 0o755)
            root = folder / "root"
            root.mkdir()
            if runs.get("original", {"outcome": "ran"})["outcome"] != "ran":
                result = {"outcome": "not run", "seconds": 0, "scores": [], "error": ""}     # nothing to compare with
            elif not notebook.exists():
                result = {"outcome": "no notebook", "seconds": 0, "scores": [], "error": ""}
            else:
                home, missing = set_up(package, name, root)
                if missing:
                    result = {"outcome": "no data", "seconds": 0, "scores": [], "error": ", ".join(missing)}
                else:
                    result = run_cells(moved(cells_of(notebook), root), folder, home, python, seconds)
        runs[version] = result
        rows.append({"notebook": name, "version": version, "outcome": result["outcome"], "seconds": result["seconds"],
                     "scores": len(result["scores"]), "error": result["error"]})
    return rows, [{"notebook": name, **row} for row in compare(runs)]


def summarise(runs: list[dict], pairs: list[dict], theirs: dict) -> str:
    names = list(dict.fromkeys(r["notebook"] for r in runs))
    outcome = {(r["notebook"], r["version"]): r["outcome"] for r in runs}
    ran = [n for n in names if outcome.get((n, "original")) == "ran"]
    both = sorted({p["notebook"] for p in pairs})
    lines = [f"Notebooks: {len(names)}. The original ran to its end for {len(ran)}. The original and at least one "
             f"repaired version ran and share a score for {len(both)}.", "",
             "| Notebook | Original | E1 | E2 | E3 | Why the original stopped |", "| --- | --- | --- | --- | --- | --- |"]
    why = {r["notebook"]: r["error"] for r in runs if r["version"] == "original"}
    for name in names:
        cells = [outcome.get((name, v), "") for v in ("original", "E1", "E2", "E3")]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {why.get(name, '')[:90].replace('|', '/')} |")
    lines += ["", "## What the repair changed in the scores", "",
              "For each notebook and repaired version: the last score both runs computed. Inflation is how much "
              "better the notebook looked as written (for an error, how much lower). Noise is the same difference "
              "between two runs of the original. Range is the smallest and largest inflation over all the shared "
              "scores computed with the same function as the last one. The verdict is the package authors': is the "
              "repair fully acceptable.", "",
              "| Notebook | Version | Shared scores | Last score | Original | Repaired | Inflation | Noise | Range | "
              "Their verdict |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name in both:
        for version in ("E1", "E2", "E3"):
            part = [p for p in pairs if p["notebook"] == name and p["version"] == version]
            if not part:
                continue
            last = part[-1]
            same = [p["inflation"] for p in part if p["score"] == last["score"]]
            verdict = theirs.get((name, version), {}).get("their_verdict", "")
            noise = "" if last["noise"] != last["noise"] else f"{last['noise']:.3f}"
            lines.append(f"| {name} | {version} | {len(part)} | {last['score']} | {last['original']:.3f} | "
                         f"{last['repaired']:.3f} | {last['inflation']:+.3f} | {noise} | {min(same):+.3f} to {max(same):+.3f} | "
                         f"{verdict} |")
    return "\n".join(lines) + "\n"


WINE = "svetlanaiyshanina_kernel7cdcd87b5c"


def replay_on_wine(package: Path, seeds: int = 5, n_boot: int = 200) -> list[dict]:
    """The one notebook whose leak the audit can measure and whose data needs no file: a scaler fitted before
    cross-validation on scikit-learn's wine table. The audit reads the notebook (it does not run it) and
    replays the scaler both ways with the notebook's own scaler and model."""
    import warnings

    import numpy as np
    from sklearn.datasets import load_wine
    from sklearn.model_selection import train_test_split

    from leakdeflator import Audit

    wine = load_wine(as_frame=True)
    data = wine.data.assign(Target=wine.target)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        script = folder / "notebook.py"
        script.write_text("\n\n".join(cells_of(package / "Original notebooks" / f"{WINE}.ipynb")), encoding="utf-8")
        for seed in range(seeds):
            _, test = train_test_split(np.arange(len(data)), test_size=0.2, random_state=seed, stratify=data["Target"])
            data.assign(part=np.where(np.isin(np.arange(len(data)), test), "test", "train")).to_csv(folder / "wine.csv", index=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                audit = Audit.from_files(folder / "wine.csv", split="part", target="Target", script=script, seed=seed)
                audit.detect()
                effects = [e for e in audit.measure_script_leaks(metric="accuracy", n_boot=n_boot) if e.rule == "S3" and e.measured]
            for effect in effects:
                rows.append({"seed": seed, "step": effect.stand_in, "model": effect.model or "the tool's own",
                             "leaky": effect.leaky, "correct": effect.correct, "delta": effect.delta})
    return rows


def write(rows: list[dict], path: Path) -> None:
    if rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def kept(path: Path, without: set[str]) -> list[dict]:
    """The rows of an earlier run for the notebooks that are not run again now."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["notebook"] not in without]
    for row in rows:
        for key in ("original", "repaired", "inflation", "noise", "seconds"):
            if key in row:
                row[key] = float(row[key]) if row[key] != "" else float("nan")
        for key in ("position", "rows_original", "rows_repaired", "scores"):
            if key in row:
                row[key] = int(row[key])
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--package", required=True, help="a clone of github.com/tahh1/LeakageRepairPackage")
    parser.add_argument("--python", required=True, help="an interpreter with the notebooks' libraries, readable by nobody")
    parser.add_argument("--out", default="benchmarks/results/script_checks/real_notebooks")
    parser.add_argument("--seconds", type=int, default=600, help="time limit of one run")
    parser.add_argument("--only", nargs="*", help="run only these notebooks again and keep the others' earlier rows")
    parser.add_argument("--replay", action="store_true", help="also replay the wine notebook with the audit")
    args = parser.parse_args(argv)
    if os.name != "posix" or os.geteuid() != 0 or not shutil.which("unshare") or not shutil.which("setpriv"):
        parser.error("the sandbox needs Linux, root, unshare and setpriv")
    package = Path(args.package).resolve()
    names = sorted(p.name for p in (package / "Original dockerfiles").iterdir() if p.is_dir())
    runs, pairs = [], []
    for name in names:
        if args.only and name not in args.only:
            continue
        print(name, flush=True)
        rows, shared = run_notebook(package, name, args.python, args.seconds)
        runs += rows
        pairs += shared
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.only:
        again = set(args.only)
        runs = sorted(kept(out / "real_runs.csv", again) + runs, key=lambda row: names.index(row["notebook"]))
        pairs = sorted(kept(out / "real_pairs.csv", again) + pairs, key=lambda row: names.index(row["notebook"]))
    write(runs, out / "real_runs.csv")
    write(pairs, out / "real_pairs.csv")
    summary = summarise(runs, pairs, assessments(package))
    if args.replay:
        replayed = replay_on_wine(package)
        write(replayed, out / "real_replay.csv")
        deltas = [row["delta"] for row in replayed]
        ours = [p for p in pairs if p["notebook"] == WINE and p["score"] == "cross_val_score"]
        last = [[p["inflation"] for p in ours if p["version"] == v][-1] for v in ("E1", "E2", "E3")
                if any(p["version"] == v for p in ours)]
        if replayed:
            summary += ("\n## The audit's replay against the real runs\n\n"
                        f"`{WINE}` fits a scaler on all rows and then cross-validates. The audit read the notebook "
                        f"without running it and replayed the scaler both ways, with {replayed[0]['step']} and "
                        f"{replayed[0]['model']}, on {len(replayed)} random splits of the wine table: "
                        f"{min(deltas):+.3f} to {max(deltas):+.3f} accuracy, {sum(deltas) / len(deltas):+.3f} on average.")
            if last:
                every = [p["inflation"] for p in ours]
                summary += (f" Run for real, the last cross-validation of the repaired versions differs from the "
                            f"original's by {min(last):+.3f} to {max(last):+.3f}, and all {len(every)} shared "
                            f"cross-validations (the notebook tries many settings) by {min(every):+.3f} to {max(every):+.3f}.")
            summary += "\n"
    (out / "real_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
