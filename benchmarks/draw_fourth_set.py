"""The fourth set: fresh notebooks from public GitHub, drawn by fixed rules, for a person to label blind.

    python benchmarks/draw_fourth_set.py draw          # search, pick, write manifest.csv (needs `gh`)
    python benchmarks/draw_fourth_set.py fetch         # download the picked notebooks at their commit
    python benchmarks/draw_fourth_set.py run           # the frozen reader, once; writes frozen_output.csv
    python benchmarks/draw_fourth_set.py run --output candidate_wp15_output.csv    # a later reader, kept apart

Rules are in `results/script_checks/fourth_set/rules.md`. The notebooks are other people's files: they are
read by the reader, never run, kept outside the repository, and only their addresses are committed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

QUERIES = [            # one per kind of code the labels cover; written before any search was made
    "train_test_split StandardScaler extension:ipynb",
    "train_test_split SelectKBest extension:ipynb",
    "train_test_split SMOTE extension:ipynb",
    "cross_val_score GridSearchCV extension:ipynb",
    "DataLoader torch.no_grad accuracy extension:ipynb",
    "model.fit validation_data EarlyStopping extension:ipynb",
]
PER_QUERY = 100         # the first hits of each query that the pick is drawn from
PICK = 30
SEED = 20261214
OUT = Path("benchmarks/results/script_checks/fourth_set")
KNOWN = ("malusamayo/", "tahh1/LeakageRepairPackage", "leakdeflator/")      # sets we have used already


def search(query: str) -> list[dict]:
    hits = []
    for page in range(1, PER_QUERY // 100 + 1):
        done = subprocess.run(["gh", "api", "-X", "GET", "search/code", "-f", f"q={query}", "-f", "per_page=100",
                               "-f", f"page={page}"], capture_output=True, text=True, check=True)
        for item in json.loads(done.stdout).get("items", []):
            hits.append({"repo": item["repository"]["full_name"], "path": item["path"], "blob": item["sha"]})
    return hits


def pick(hits_by_query: dict[str, list[dict]], seed: int = SEED, count: int = PICK) -> list[dict]:
    """Five from each query (one notebook per repository, none from a set used before), in a fixed random way."""
    rng = random.Random(seed)
    chosen, repos = [], set()
    each = count // len(hits_by_query)
    for query in sorted(hits_by_query):
        pool = [{**h, "query": query} for h in hits_by_query[query]
                if not h["repo"].startswith(KNOWN) and h["path"].endswith(".ipynb")]
        pool = sorted(pool, key=lambda h: h["blob"])          # a search returns them in no fixed order
        rng.shuffle(pool)
        taken = 0
        for hit in pool:
            if hit["repo"] in repos or any(hit["blob"] == c["blob"] for c in chosen):
                continue
            chosen.append(hit)
            repos.add(hit["repo"])
            taken += 1
            if taken == each:
                break
    for number, hit in enumerate(chosen, start=1):
        hit["id"] = f"f{number:02d}"
    return chosen


def write(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["draw", "fetch", "run"])
    parser.add_argument("--files", default="/tmp/fourth_set", help="where the downloaded notebooks are kept")
    parser.add_argument("--output", default="frozen_output.csv",
                        help="file name for `run`; a later reader writes its own file, never over the frozen one")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    files = Path(args.files)
    if args.step == "draw":
        chosen = pick({query: search(query) for query in QUERIES})
        write([{k: h[k] for k in ("id", "repo", "path", "blob", "query")} for h in chosen], OUT / "manifest.csv")
        print(f"{len(chosen)} notebooks in manifest.csv")
    elif args.step == "fetch":
        files.mkdir(parents=True, exist_ok=True)
        clones = files / "clones"
        clones.mkdir(exist_ok=True)
        for row in read(OUT / "manifest.csv"):
            # a shallow clone without files, then the one blob: nothing of the repository is checked out or run
            place = clones / row["id"]
            if not place.exists():
                subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout",
                                f"https://github.com/{row['repo']}", str(place)], capture_output=True, check=False, timeout=300)
            done = subprocess.run(["git", "-C", str(place), "cat-file", "blob", row["blob"]], capture_output=True, check=False)
            if done.returncode == 0:
                (files / f"{row['id']}.ipynb").write_bytes(done.stdout)
            print(row["id"], "ok" if done.returncode == 0 else "not fetched", flush=True)
    else:
        from compare.script_tools import MULTI_TEST, OVERLAP, PREPROCESSING

        from leakdeflator.script import check

        kinds = {"preprocessing": PREPROCESSING, "overlap": OVERLAP, "multi": MULTI_TEST}
        rows = []
        for row in read(OUT / "manifest.csv"):
            path = files / f"{row['id']}.ipynb"
            try:
                found = check(path) if path.exists() else None
            except Exception:
                found = None                # a notebook the reader cannot read counts as nothing named (rule 6)
            out = {"id": row["id"], "read": found is not None}
            for kind, rules in kinds.items():
                levels = {f.level for f in found or [] if f.rule in rules}
                out[kind] = "found" if "found" in levels else "possible" if levels else "no"
            out["rules"] = " ".join(sorted({f"{f.rule}:{f.level}:{f.line}" for f in found or []}))
            rows.append(out)
        write(rows, OUT / args.output)
        digest = hashlib.sha256((OUT / args.output).read_bytes()).hexdigest()
        print(f"{args.output} sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
