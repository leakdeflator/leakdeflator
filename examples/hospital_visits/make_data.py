"""Build the hospital-visits demo: a made-up hospital data set with three leaks we put in on purpose.

Because we made the data, we know the right answer. The same patients are also written out without any leak,
so the score a leak-free model really gets can be measured, and compared with what LeakDeflator says.

Run from this folder:  python make_data.py            (about 30 s; the same files every time)
                       python make_data.py --no-truth  (skip measuring the truth, a second or two)
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SEED = 7
N_PATIENTS = 450
TEST_SHARE = 0.25
N_COPIES = 90            # training visits copied into the test part (leak 2)
PROXY_AGREES = 0.88      # how often the follow-up column matches the outcome (leak 3)

here = Path(__file__).parent


def make_visits(rng: np.random.Generator) -> pd.DataFrame:
    """Every patient comes several times. Part of the risk belongs to the patient and is not in any column,
    which is what makes a split by row (instead of by patient) look better than it is."""
    rows = []
    for p in range(N_PATIENTS):
        n_visits = rng.integers(3, 10)
        age = int(rng.integers(25, 90))
        sex = rng.choice(["F", "M"])
        height = round(float(rng.normal(168, 9)), 1)
        weight = round(float(rng.normal(78, 14)), 1)
        chronic = int(rng.poisson(1.5))
        hidden_risk = rng.normal(0, 1.3)                     # never written to the file
        for _ in range(n_visits):
            stay = int(rng.integers(1, 15))
            meds = int(rng.poisson(4 + chronic))
            glucose = round(float(rng.normal(110, 25)), 0)
            systolic = round(float(rng.normal(130, 15)), 0)
            emergency = int(rng.random() < 0.35)
            logit = (-1.4 + 0.035 * (age - 55) + 0.45 * chronic + 0.10 * stay
                     + 0.018 * (glucose - 110) + 0.9 * emergency + hidden_risk)
            readmitted = int(rng.random() < 1 / (1 + np.exp(-logit)))
            rows.append(dict(patient_id=f"P{p + 1:04d}", age=age, sex=sex, height_cm=height,
                             weight_kg=weight, chronic_conditions=chronic, length_of_stay=stay,
                             medications=meds, glucose=glucose, systolic_bp=systolic,
                             emergency_admission=emergency, readmitted=readmitted))
    return pd.DataFrame(rows)


def followup_column(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Leak 3: a follow-up call is booked after the patient is readmitted, so this column is written once the
    outcome is known. It agrees with the outcome most of the time."""
    agree = rng.random(len(y)) < PROXY_AGREES
    return np.where(agree, y, 1 - y)


def build(visits: pd.DataFrame, rng: np.random.Generator, group: bool, copies: bool, proxy: bool):
    """The data and split with any mix of the three leaks. Returns (data, split labels)."""
    data = visits.copy()
    if group:                                             # leak 1: split by visit, not by patient
        test = rng.random(len(data)) < TEST_SHARE
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SHARE, random_state=int(rng.integers(1 << 31)))
        _, test_pos = next(gss.split(data, groups=data["patient_id"]))
        test = np.zeros(len(data), bool)
        test[test_pos] = True
    labels = np.where(test, "test", "train")
    if proxy:
        data.insert(len(data.columns) - 1, "followup_call_booked",
                    followup_column(data["readmitted"].to_numpy(), rng))
    if copies:
        # Leak 2: the export repeated some training visits, and the repeats were put in the test part. They are
        # copied after the follow-up column exists, so each copy is exact. A copy only leaks when it sits on the
        # other side from its original: with a split by patient it follows its patient into training.
        picked = rng.choice(np.flatnonzero(~test), N_COPIES, replace=False)
        data = pd.concat([data, data.iloc[picked]], ignore_index=True)
        labels = np.concatenate([labels, np.full(N_COPIES, "test" if group else "train")])
    return data, labels


def score(data: pd.DataFrame, labels: np.ndarray, seed: int) -> float:
    """AUC of LeakDeflator's own reference model, so the truth and the audit use the same model."""
    from sklearn.metrics import roc_auc_score
    from leakdeflator.core.evaluate import build_pipeline

    X = data.drop(columns=["patient_id", "readmitted"])
    y = data["readmitted"].to_numpy()
    train = labels == "train"
    model = build_pipeline(X, "binary", "boosting", seed=seed).fit(X[train], y[train])
    return float(roc_auc_score(y[~train], model.predict_proba(X[~train])[:, 1]))


def measure_truth(visits: pd.DataFrame, n_rounds: int = 20) -> dict:
    """The score with every mix of leaks, averaged over fresh splits. From these 8 numbers the exact Shapley
    share of each leak follows, so the audit's shares can be checked against them."""
    names = ("group", "copies", "proxy")
    mean = {}
    for mix in itertools.product([False, True], repeat=3):
        runs = []
        for r in range(n_rounds):
            rng = np.random.default_rng([SEED, 100 + r])
            data, labels = build(visits, rng, *mix)
            runs.append(score(data, labels, seed=r))
        mean[mix] = float(np.mean(runs))
    full, clean = mean[(True,) * 3], mean[(False,) * 3]
    shares = {}
    for i, name in enumerate(names):
        total = 0.0
        for mix in itertools.product([False, True], repeat=3):
            if mix[i]:
                continue
            k = sum(mix)
            weight = 1 / 3 if k in (0, 2) else 1 / 6          # 3-player Shapley weights: 1/3, 1/6, 1/6, 1/3
            with_i = tuple(True if j == i else m for j, m in enumerate(mix))
            total += weight * (mean[with_i] - mean[mix])
        shares[name] = round(total, 3)
    alone = {name: round(mean[tuple(j == i for j in range(3))] - clean, 3) for i, name in enumerate(names)}
    return {"auc_with_all_leaks": round(full, 3), "auc_without_leaks": round(clean, 3),
            "inflation": round(full - clean, 3), "shapley_shares": shares, "each_leak_alone": alone,
            "rounds": n_rounds}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-truth", action="store_true", help="write the files only")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    visits = make_visits(rng)
    data, labels = build(visits, rng, group=True, copies=True, proxy=True)
    data["split"] = labels                                # the split is a column of the same file
    data.to_csv(here / "visits.csv", index=False)

    planted = {
        "group_leakage": f"{visits['patient_id'].nunique()} patients, split by visit: most patients have "
                         "visits on both sides",
        "exact_duplicates": f"{N_COPIES} training visits copied into the test part (the last "
                            f"{N_COPIES} rows of the file)",
        "target_proxy": f"followup_call_booked agrees with readmitted on {PROXY_AGREES:.0%} of visits",
    }
    truth = {"planted": planted, "rows": len(data), "test_rows": int((labels == "test").sum())}
    if not args.no_truth:
        truth["truth"] = measure_truth(visits)
    (here / "truth.json").write_text(json.dumps(truth, indent=2) + "\n")
    print(json.dumps(truth, indent=2))


if __name__ == "__main__":
    main()
