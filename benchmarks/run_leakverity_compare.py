"""Head to head with LeakVerity on the replay pairs: what each tool says a leak was worth, against the truth.

    sudo python benchmarks/run_leakverity_compare.py --leakverity <clone> --python <its interpreter>

LeakVerity (github.com/Israt76/leakverity-ai) runs the notebook, repairs it and runs it again. LeakDeflator
reads the script and replays the leak without running it. Both are given the leaky scripts of the replay
check (`run_replay_check.py`), whose real effect is known: the leaky and the repaired script were both run.
This script runs LeakVerity only; the real effects and LeakDeflator's replay are read from
`results/script_checks/replay_check/replay_runs.csv`, pair by pair and seed by seed.

LeakVerity is other people's code, so each audit is a process of an unprivileged user in a network namespace
without a network, with an empty environment and a time limit. `--leakverity` and `--python` must be
readable by that user. Needs Linux and root.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

NOBODY = 65534

# the program that runs inside the sandbox: one audit, and the few numbers that are compared
DRIVER = r'''
import json, sys
sys.path.insert(0, sys.argv[4])
from leakverity.pipeline import Options, audit

import os
result = audit("script.py", open(sys.argv[1], "rb").read(), os.path.basename(sys.argv[2]), open(sys.argv[2], "rb").read(),
               Options(target=sys.argv[5] or None, n_seeds=3, run_survival=False, timeout=int(sys.argv[6])))
replay = result.get("replay") or {}
inflation = replay.get("inflation") or {}
json.dump({"reported": (result.get("protocol") or {}).get("reported"),
           "corrected": (replay.get("corrected") or {}).get("mean"),
           "inflation": inflation.get("mean"), "inflation_by_split": inflation.get("values"),
           "fixes": sorted({str(f.get("fix")) for f in result.get("findings", []) if f.get("fix")}),
           "verdict": (result.get("verdict") or {}).get("verdict"), "fidelity_ok": replay.get("fidelity_ok"),
           "reason": (result.get("protocol") or {}).get("reason") or (result.get("verdict") or {}).get("reason")},
          open(sys.argv[3], "w"))
'''


def number(value) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else float("nan")


def read_result(path: Path) -> dict:
    """What the audit wrote, taken as data: numbers, a short list of words, nothing else."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        raw = None
    if not isinstance(raw, dict):
        return {"ran": False, "reported": float("nan"), "same_split": float("nan"), "headline": float("nan"),
                "fixes": "", "verdict": "", "reason": ""}
    by_split = raw.get("inflation_by_split")
    first = number(by_split[0]) if isinstance(by_split, list) and by_split else float("nan")
    fixes = raw.get("fixes") if isinstance(raw.get("fixes"), list) else []
    return {"ran": True, "reported": number(raw.get("reported")), "same_split": first, "headline": number(raw.get("inflation")),
            "fixes": " ".join(str(f)[:30] for f in fixes[:8]), "verdict": str(raw.get("verdict") or "")[:40],
            "reason": " ".join(str(raw.get("reason") or "").split())[:160]}


def audit_in_sandbox(script: str, data_csv, leakverity: Path, python: str, seconds: int = 300,
                     data_name: str = "data.csv", target: str = "y") -> dict:
    """One LeakVerity audit. `data_csv` is the data file's text or bytes, saved under `data_name`, the name the
    script reads it by. `seconds` limits each of LeakVerity's own runs of the script; the audit as a whole gets
    ten times that."""
    with tempfile.TemporaryDirectory(prefix="lvcompare_") as tmp:
        folder = Path(tmp)
        os.chmod(folder, 0o755)
        (folder / "script.py").write_text(script, encoding="utf-8")
        data_path = folder / Path(data_name).name
        if isinstance(data_csv, bytes):
            data_path.write_bytes(data_csv)
        else:
            data_path.write_text(data_csv, encoding="utf-8")
        (folder / "driver.py").write_text(DRIVER, encoding="utf-8")
        for path in [folder, *folder.iterdir()]:
            os.chown(path, NOBODY, NOBODY)
        command = ["unshare", "--net", "setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups",
                   "env", "-i", "PATH=/usr/bin:/bin", f"HOME={folder}", f"TMPDIR={folder}", "MPLBACKEND=Agg", "OMP_NUM_THREADS=2",
                   python, "-I", str(folder / "driver.py"), str(folder / "script.py"), str(data_path),
                   str(folder / "out.json"), str(leakverity), target, str(seconds)]
        process = subprocess.Popen(command, cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            process.wait(timeout=seconds * 10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        return read_result(folder / "out.json")


def off(rows: list[dict], key: str) -> str:
    values = [abs(r[key] - r["real"]) for r in rows if not math.isnan(r[key])]
    return f"{sum(values) / len(values):.3f}" if values else "no number"


def mean(rows: list[dict], key: str) -> str:
    values = [r[key] for r in rows if not math.isnan(r[key])]
    return f"{sum(values) / len(values):+.3f}" if values else "no number"


def summarise(rows: list[dict]) -> str:
    lines = ["Each row: one pair of scripts, the same seeds for every column. \"off by\" is the mean absolute "
             "difference from the real effect, run by run. LeakVerity gives two numbers: on the script's own split, "
             "and its headline, the mean over three splits.", "",
             "| Pair | Runs | Real effect | LeakVerity, same split | off by | LeakVerity, headline | off by | LeakDeflator | off by | "
             "LeakVerity gave a number |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    names = list(dict.fromkeys(r["pair"] for r in rows))
    for name, part in [*[(n, [r for r in rows if r["pair"] == n]) for n in names], ("all", rows)]:
        answered = sum(not math.isnan(r["same_split"]) for r in part)
        lines.append(f"| {name} | {len(part)} | {mean(part, 'real')} | {mean(part, 'same_split')} | {off(part, 'same_split')} | "
                     f"{mean(part, 'headline')} | {off(part, 'headline')} | {mean(part, 'ours')} | {off(part, 'ours')} | "
                     f"{answered} of {len(part)} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    import run_replay_check as replay

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--leakverity", required=True, help="a clone of github.com/Israt76/leakverity-ai, readable by nobody")
    parser.add_argument("--python", required=True, help="an interpreter with LeakVerity's pinned libraries, readable by nobody")
    parser.add_argument("--replay", default="benchmarks/results/script_checks/replay_check/replay_runs.csv")
    parser.add_argument("--out", default="benchmarks/results/script_checks/leakverity_compare")
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args(argv)
    if os.name != "posix" or os.geteuid() != 0 or not shutil.which("unshare") or not shutil.which("setpriv"):
        parser.error("the sandbox needs Linux, root, unshare and setpriv")
    with open(args.replay, encoding="utf-8", newline="") as handle:
        known = {(r["pair"], int(r["seed"])): r for r in csv.DictReader(handle)}
    rows = []
    for name in [*replay.PAIRS, *replay.PICKS]:
        _, leaky, _ = replay.scripts_of(name)
        for seed in range(args.seeds):
            if (name, seed) not in known:
                continue
            result = audit_in_sandbox(leaky, replay.made_up(seed).to_csv(index=False), Path(args.leakverity).resolve(), args.python)
            ours = known[(name, seed)]
            rows.append({"pair": name, "seed": seed, "real": float(ours["real_delta"]), "ours": float(ours["rebuilt_delta"]),
                         "real_leaky": float(ours["real_leaky"]), **result})
        print(name, flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "leakverity_runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows)
    (out / "leakverity_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
