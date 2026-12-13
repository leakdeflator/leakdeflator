"""The preprocessing fingerprint: a saved file shows which rows a scaler was fitted on."""
import numpy as np
import pandas as pd
import pytest

from leakdeflator import Audit
from leakdeflator.core.fingerprint import preprocessing_fingerprint
from leakdeflator.script import check_text, link

FEATURES = ["f0", "f1", "f2", "f3"]


def raw(n=600, seed=1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({name: rng.lognormal(mean=i, sigma=0.6, size=n) for i, name in enumerate(FEATURES)})
    data["flag"] = rng.integers(0, 2, n)
    data["level"] = rng.integers(0, 5, n).astype(float)
    data["y"] = (data["f0"] + rng.normal(size=n) > 1.3).astype(int)
    data["split"] = np.where(rng.uniform(size=n) < 0.75, "train", "test")
    return data


def scaled(data: pd.DataFrame, rows: str, ddof: int = 0) -> pd.DataFrame:
    out = data.copy()
    fit = out if rows == "all" else out[out["split"] == "train"]
    out[FEATURES] = (out[FEATURES] - fit[FEATURES].mean()) / fit[FEATURES].std(ddof=ddof)
    return out


def minmax(data: pd.DataFrame, rows: str) -> pd.DataFrame:
    out = data.copy()
    fit = out if rows == "all" else out[out["split"] == "train"]
    out[FEATURES] = (out[FEATURES] - fit[FEATURES].min()) / (fit[FEATURES].max() - fit[FEATURES].min())
    return out


def fingerprint(data: pd.DataFrame):
    audit = Audit.from_files(data, split="split", target="y", seed=0)
    return preprocessing_fingerprint(audit.state)


@pytest.mark.parametrize("ddof", [0, 1])
def test_columns_standardized_on_all_rows_are_found(ddof):
    found = fingerprint(scaled(raw(), "all", ddof))
    assert found.detected and found.leak_type == "preprocessing_fingerprint"
    assert found.details["fitted_on_all_rows"] == FEATURES and found.n_affected == 4
    assert "before the split" in found.message


def test_columns_standardized_on_the_training_rows_are_not_a_leak():
    found = fingerprint(scaled(raw(), "train"))
    assert not found.detected
    assert found.details["fitted_on_training_rows"] == FEATURES and found.details["fitted_on_all_rows"] == []


def test_a_raw_file_has_no_fingerprint():
    found = fingerprint(raw())
    assert not found.detected and found.n_affected == 0
    assert found.details["fitted_on_all_rows"] == [] and found.details["fitted_on_training_rows"] == []


def test_a_file_saved_with_four_decimals_still_shows_it(tmp_path):
    data = scaled(raw(), "all")
    data[FEATURES] = data[FEATURES].round(4)
    assert fingerprint(data).detected


def test_one_column_alone_is_not_enough():
    data = raw()
    data["f0"] = (data["f0"] - data["f0"].mean()) / data["f0"].std(ddof=0)
    found = fingerprint(data)
    assert not found.detected and found.details["fitted_on_all_rows"] == ["f0"]


def test_min_max_scaling_counts_only_when_test_rows_alone_reach_an_end():
    data = raw()
    test_rows = data.index[data["split"] == "test"]
    data.loc[test_rows[0], FEATURES] = data[FEATURES].max() * 2          # the largest values are in a test row
    assert fingerprint(minmax(data, "all")).detected
    hidden = raw()
    train_rows = hidden.index[hidden["split"] == "train"]
    hidden.loc[train_rows[0], FEATURES] = hidden[FEATURES].max() * 2     # the ends are reached by training rows
    hidden.loc[train_rows[1], FEATURES] = hidden[FEATURES].min() / 2
    found = fingerprint(minmax(hidden, "all"))
    assert not found.detected and found.details["cannot_tell"] == FEATURES


def test_the_audit_keeps_it_apart_from_its_checks():
    audit = Audit.from_files(scaled(raw(), "all"), split="split", target="y", seed=0)
    audit.detect()
    assert audit.fingerprint.detected
    assert "preprocessing_fingerprint" not in audit.findings
    result = audit.quantify(n_boot=50)
    assert "standardized over all rows" in result.summary()
    assert result.to_dict()["preprocessing"]["fitted_on_all_rows"] == FEATURES

    clean = Audit.from_files(raw(), split="split", target="y", seed=0)
    clean.detect()
    result = clean.quantify(n_boot=50)
    assert not clean.fingerprint.detected and "standardized" not in result.summary()
    assert "preprocessing" not in result.to_dict()


SCRIPT = '''import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
data = pd.read_csv("data.csv")
X = StandardScaler().fit_transform(data.drop(columns=["y"]))
X_train, X_test, y_train, y_test = train_test_split(X, data["y"])
print(LogisticRegression().fit(X_train, y_train).score(X_test, y_test))
'''


def test_a_scaler_fitted_before_the_split_is_seen_in_the_code_and_in_the_data():
    findings = [f for f in check_text(SCRIPT, strict=True) if f.rule == "S1"]
    in_the_file = Audit.from_files(scaled(raw(), "all"), split="split", target="y", seed=0)
    in_the_file.detect()
    (linked,) = link(findings, in_the_file)
    assert linked.evidence == "code and data" and "standardized over all rows" in linked.note

    not_in_the_file = Audit.from_files(raw(), split="split", target="y", seed=0)
    not_in_the_file.detect()
    (linked,) = link(findings, not_in_the_file)
    assert linked.evidence == "code only"
