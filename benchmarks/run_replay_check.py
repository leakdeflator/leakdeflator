"""The replay check: is the effect LeakDeflator reports for a script's leak the one the script really has?

    python benchmarks/run_replay_check.py --seeds 10

For each pair of scripts (one with a step fitted before the split, one repaired) and each seed, both scripts
are run for real and their scores compared: that difference is the truth. LeakDeflator then reads the leaky
script without running it and replays the step both ways, once with the script's own step and model rebuilt
from the code (WP11, ticket 6) and once with its stand-in. The scripts are written here, on made-up data with
many noise columns, so that selection on all rows matters. They are our own files, not a user's.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HEAD = """import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

data = pd.read_csv("data.csv")
X = data.drop(columns=["y"])
y = data["y"]
"""
LEAKY = HEAD + """X = {step}.fit_transform(X, y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
model = {model}.fit(X_train, y_train)
print(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
"""
REPAIRED = HEAD + """X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
step = {step}.fit(X_train, y_train)
model = {model}.fit(step.transform(X_train), y_train)
print(roc_auc_score(y_test, model.predict_proba(step.transform(X_test))[:, 1]))
"""
PAIRS = {       # name -> (rule, step, model)
    "select_logistic": ("S2", "SelectKBest(f_classif, k=10)", "LogisticRegression(max_iter=1000)"),
    "select_forest": ("S2", "SelectKBest(f_classif, k=20)", "RandomForestClassifier(n_estimators=100, random_state=0)"),
    "select_naive_bayes": ("S2", "SelectKBest(f_classif, k=5)", "GaussianNB()"),
    "scale_neighbours": ("S1", "StandardScaler()", "KNeighborsClassifier(n_neighbors=15)"),
    "minmax_logistic": ("S1", "MinMaxScaler()", "LogisticRegression(max_iter=1000)"),
    "pca_logistic": ("S1", "PCA(n_components=10)", "LogisticRegression(max_iter=1000)"),
    # WP13: the model is a pipeline, rebuilt whole, or a search, of which only the model is rebuilt
    "select_scaled_neighbours": ("S2", "SelectKBest(f_classif, k=10)",
                                 "make_pipeline(MinMaxScaler(), KNeighborsClassifier(n_neighbors=15))"),
    "select_pca_naive_bayes": ("S2", "SelectKBest(f_classif, k=20)", "make_pipeline(PCA(n_components=5), GaussianNB())"),
    "select_searched_logistic": ("S2", "SelectKBest(f_classif, k=10)",
                                 'GridSearchCV(LogisticRegression(max_iter=1000), {"C": [0.001, 1.0]}, cv=3)'),
    # WP14: a ColumnTransformer with its columns written out, rebuilt and run on those columns
    "columns_neighbours": ("S1", 'ColumnTransformer([("scale", StandardScaler(), ["f0", "f1", "f2"])], remainder="passthrough")',
                           "KNeighborsClassifier(n_neighbors=15)"),
}


# WP14: the test rows used to choose. The leaky script keeps the best test score of its candidates; the
# repaired one chooses on a validation part cut from the training rows and scores the chosen model once.
PICK_LEAKY = HEAD + """X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
best = 0
for value in {values}:
    model = {model}.fit(X_train, y_train)
    score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    if score > best:
        best = score
print(best)
"""
PICK_REPAIRED = HEAD + """X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=0)
best, chosen = 0, None
for value in {values}:
    model = {model}.fit(X_fit, y_fit)
    score = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    if score > best:
        best, chosen = score, value
value = chosen
model = {model}.fit(X_train, y_train)
print(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
"""
PICKS = {       # name -> (the values tried, the model with `value` as its setting)
    "pick_neighbours": ("[1, 3, 5, 9, 15, 25, 41, 65]", "KNeighborsClassifier(n_neighbors=value)"),
    "pick_tree_depth": ("[1, 2, 3, 4, 6, 8, 12, 16]", "DecisionTreeClassifier(max_depth=value, random_state=0)"),
    "pick_regularisation": ("[0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]", "LogisticRegression(C=value, max_iter=1000)"),
}


def scripts_of(name: str) -> tuple[str, str, str]:
    """The rule a pair is about, its leaky script and its repaired one."""
    if name in PICKS:
        values, model = PICKS[name]
        return "S11", PICK_LEAKY.format(values=values, model=model), PICK_REPAIRED.format(values=values, model=model)
    rule, step, model = PAIRS[name]
    return rule, LEAKY.format(step=step, model=model), REPAIRED.format(step=step, model=model)


def made_up(seed: int, rows: int = 300, noise: int = 200) -> pd.DataFrame:
    """Three columns that carry a little signal and many that carry none: selection on all rows pays here."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.normal(size=(rows, noise + 3)), columns=[f"f{i}" for i in range(noise + 3)])
    data["y"] = (data["f0"] + 0.5 * data["f1"] - 0.5 * data["f2"] + rng.normal(scale=2.0, size=rows) > 0).astype(int)
    return data


def run_script(text: str, folder: Path) -> float:
    """Run one of the scripts above in a process of its own and read the score it prints."""
    path = folder / "script.py"
    path.write_text(text, encoding="utf-8")
    done = subprocess.run([sys.executable, "-W", "ignore", str(path)], cwd=folder, capture_output=True, text=True,
                          timeout=600, check=True)
    return float(done.stdout.strip().splitlines()[-1])


def replay(folder: Path, data: pd.DataFrame, rule: str) -> dict:
    """What LeakDeflator reports for the leaky script: with the rebuilt step and model, and with its stand-in."""
    from leakdeflator import Audit

    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=0)      # the script's split
    audited = data.assign(part=np.where(np.isin(np.arange(len(data)), test), "test", "train"))
    audited.to_csv(folder / "audited.csv", index=False)
    audit = Audit.from_files(folder / "audited.csv", split="part", target="y", script=folder / "leaky.py", seed=0)
    audit.detect()
    out = {"named": any(f.finding.rule == rule and f.finding.level == "found" for f in audit.script_findings)}
    for label in ("rebuilt", "stand_in"):
        if label == "stand_in":
            audit.script_protocol = None        # as before ticket 6: the tool's own step and model
        effects = [e for e in audit.measure_script_leaks(metric="roc_auc", n_boot=200) if e.rule == rule and e.measured]
        effect = effects[0] if effects else None
        out[f"{label}_delta"] = effect.delta if effect else np.nan
        out[f"{label}_low"], out[f"{label}_high"] = effect.delta_ci if effect and effect.delta_ci else (np.nan, np.nan)
        out[f"{label}_step"] = effect.stand_in if effect else ""
        out[f"{label}_model"] = (effect.model or "the tool's own") if effect else ""
    return out


def run(seeds: int, pairs=None) -> pd.DataFrame:
    rows = []
    for name in [*PAIRS, *PICKS]:
        if pairs and name not in pairs:
            continue
        rule, leaky, repaired = scripts_of(name)
        for seed in range(seeds):
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                data = made_up(seed)
                data.to_csv(folder / "data.csv", index=False)
                (folder / "leaky.py").write_text(leaky, encoding="utf-8")
                real_leaky, real_repaired = run_script(leaky, folder), run_script(repaired, folder)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    replayed = replay(folder, data, rule)
            rows.append({"pair": name, "rule": rule, "seed": seed, "real_leaky": real_leaky,
                         "real_repaired": real_repaired, "real_delta": real_leaky - real_repaired, **replayed})
    return pd.DataFrame(rows)


def summarise(runs: pd.DataFrame) -> str:
    steps, picks = runs[runs["rule"] != "S11"], runs[runs["rule"] == "S11"]
    lines = []
    if len(steps):
        lines += ["| Pair | Runs | Real effect | Replayed, rebuilt | off by | Replayed, stand-in | off by |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, part in [*steps.groupby("pair", sort=False), ("all", steps)]:
            lines.append(f"| {name} | {len(part)} | {part['real_delta'].mean():+.3f} | {part['rebuilt_delta'].mean():+.3f} | "
                         f"{(part['rebuilt_delta'] - part['real_delta']).abs().mean():.3f} | "
                         f"{part['stand_in_delta'].mean():+.3f} | {(part['stand_in_delta'] - part['real_delta']).abs().mean():.3f} |")
        inside = ((steps["rebuilt_low"] <= steps["real_delta"]) & (steps["real_delta"] <= steps["rebuilt_high"])).mean()
        lines += ["", '"off by" is the mean absolute difference between the replayed and the real effect, run by run.',
                  f"The real effect lies inside the replayed 95% interval (rebuilt) in {inside:.0%} of the runs.", ""]
    if len(picks):
        lines += ["Choosing on the test rows. The real effect is the best test score of the candidates minus the test "
                  "score of the candidate chosen on a validation part. In one run it is mostly chance, so the means "
                  "over the seeds are what can be compared. The replay picks on halves of the test rows.", "",
                  "| Pair | Runs | Real effect, mean | Replayed, mean | Difference of the means | off by, run by run |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for name, part in [*picks.groupby("pair", sort=False), ("all picks", picks)]:
            real, replayed = part["real_delta"].mean(), part["rebuilt_delta"].mean()
            lines.append(f"| {name} | {len(part)} | {real:+.3f} | {replayed:+.3f} | {replayed - real:+.3f} | "
                         f"{(part['rebuilt_delta'] - part['real_delta']).abs().mean():.3f} |")
        lines.append("")
    lines.append(f"The leak was named in {int(runs['named'].sum())} of {len(runs)} runs.")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--out", default="benchmarks/results/script_checks/replay_check")
    parser.add_argument("--pairs", nargs="*", help="only these pairs (default: all)")
    args = parser.parse_args(argv)
    runs = run(args.seeds, args.pairs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "replay_runs.csv", index=False)
    (out / "replay_summary.md").write_text(summarise(runs), encoding="utf-8")
    print(summarise(runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
