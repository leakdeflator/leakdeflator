"""Text columns with empty cells, under pandas 2 and 3 (found with Titanic in Mahdi's PC test, 14 December 2026).

pandas 3 keeps a missing value missing in astype(str), which broke the hidden-groups search on a text column with
empty cells ("TypeError: sequence item 0: expected str instance, float found")."""
import numpy as np
import pandas as pd

from leakdeflator.core.audit import Audit
from leakdeflator.core.state import as_text


def test_as_text_writes_a_missing_value_as_nan():
    frame = pd.DataFrame({"cabin": ["C85", None, "E46"], "age": [22.0, np.nan, 3.0]})
    assert as_text(frame["cabin"]).tolist() == ["C85", "nan", "E46"]
    assert as_text(frame).agg("|".join, axis=1).tolist() == ["C85|22.0", "nan|nan", "E46|3.0"]


def test_an_audit_runs_with_empty_cells_in_a_text_column():
    rng = np.random.default_rng(0)
    n = 300
    data = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n),
                         "cabin": np.where(rng.random(n) < 0.7, None, rng.choice(["A1", "B2", "C3", "D4"], n)),
                         "deck": rng.choice(["a", "b", None], n), "y": rng.integers(0, 2, n)})
    split = np.where(rng.random(n) < 0.25, "test", "train")
    audit = Audit.from_files(data, split=split, target="y", seed=0)
    findings = audit.detect()                     # used to fail on 'cabin' under pandas 3
    assert any(f.leak_type == "hidden_groups" for f in findings)
    grouped = Audit.from_files(data, split=split, target="y", group_col="deck", seed=0)
    grouped.detect()                              # a group column with empty cells
    result = grouped.quantify(n_boot=50, n_repeats=2)
    assert result.leaky is not None
