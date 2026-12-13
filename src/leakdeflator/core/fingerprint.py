"""The preprocessing fingerprint: a saved file shows which rows a scaler was fitted on.

A column that was standardized has mean 0 and standard deviation 1, to rounding, on exactly the rows the
scaler was fitted on. If that holds over all rows and not over the training rows alone, the scaling was
fitted before the split. This is reported next to the checks, not as one of them: it has no fix by rows or
columns, and what it does to a score is what the preprocessing check measures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from leakdeflator.core.findings import Finding
from leakdeflator.core.state import AuditState

NAME = "preprocessing_fingerprint"
CLOSE = 1e-4        # how near 0 and 1 the mean and the spread must be; a file saved with 4 decimals passes
APART = 10 * CLOSE  # how far the other set of rows must be from that, so the two readings cannot be confused
MIN_DISTINCT = 30   # fewer distinct values: a flag, a count or a grade, not a scaled measurement
MIN_COLUMNS = 2     # one column alone can be a published z-score


def standardized(values: np.ndarray) -> bool:
    mean = float(values.mean())
    spread = min(abs(float(values.std(ddof=0)) - 1.0), abs(float(values.std(ddof=1)) - 1.0))
    return abs(mean) <= CLOSE and spread <= CLOSE


def clearly_not(values: np.ndarray) -> bool:
    spread = min(abs(float(values.std(ddof=0)) - 1.0), abs(float(values.std(ddof=1)) - 1.0))
    return abs(float(values.mean())) > APART or spread > APART


def unit_range(values: np.ndarray) -> bool:
    return abs(float(values.min())) <= CLOSE and abs(float(values.max()) - 1.0) <= CLOSE


def preprocessing_fingerprint(state: AuditState) -> Finding:
    """Which rows the scaled columns of the file were fitted on: all rows, or the training rows only."""
    rows = np.concatenate([state.train_idx, state.test_idx])
    on_all, on_train, cannot_tell = [], [], []
    for column in state.feature_columns:
        series = state.data[column]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            continue
        everything = series.iloc[rows].to_numpy(dtype=float)
        train = series.iloc[state.train_idx].to_numpy(dtype=float)
        everything, train = everything[np.isfinite(everything)], train[np.isfinite(train)]
        if len(train) < MIN_DISTINCT or len(np.unique(everything)) < MIN_DISTINCT:
            continue
        if standardized(everything) and clearly_not(train):
            on_all.append(column)
        elif standardized(train) and clearly_not(everything):
            on_train.append(column)
        elif unit_range(everything):
            # scaled to [0, 1]: when the training rows reach both ends, a scaler fitted on them gives the same file
            (cannot_tell if unit_range(train) else on_all).append(column)
        elif unit_range(train):
            on_train.append(column)
    details = {"fitted_on_all_rows": on_all, "fitted_on_training_rows": on_train, "cannot_tell": cannot_tell}
    scaled = len(on_all) + len(on_train) + len(cannot_tell)
    share = len(on_all) / scaled if scaled else 0.0
    if len(on_all) >= MIN_COLUMNS:
        shown = ", ".join(on_all[:5]) + (f" and {len(on_all) - 5} more" if len(on_all) > 5 else "")
        message = (f"{len(on_all)} columns are standardized over all rows, not over the training rows alone "
                   f"({shown}): the scaling was fitted before the split, by the script or by whoever prepared the "
                   f"file. This usually moves a score very little; the preprocessing check measures it.")
        return Finding(NAME, True, len(on_all), share, message, details)
    if on_train:
        message = f"{len(on_train)} scaled columns were fitted on the training rows only, as they should be."
    elif on_all:
        message = f"One column ({on_all[0]}) is scaled over all rows; one column alone is not taken as a sign."
    elif cannot_tell:
        message = (f"{len(cannot_tell)} columns are scaled to the range 0 to 1, and the training rows reach both "
                   f"ends, so the file does not show which rows the scaler was fitted on.")
    else:
        message = "No column of the file looks scaled."
    return Finding(NAME, False, len(on_all), share, message, details)
