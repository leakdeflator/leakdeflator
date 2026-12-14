from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from leakdeflator.core.errors import InputError
from leakdeflator.core.state import STREAM_MODEL, STREAM_RESAMPLE, AuditState

Task = Literal["binary", "multiclass", "regression"]
ModelKind = Literal["boosting", "linear"]

MAX_CLASSES = 20
# Whole numbers with more distinct values than this, most of them one apart (grades 0 to 20, counts, ages), are
# read as a number. Fewer values, or values far apart (class codes such as 10, 20, 30), stay categories.
MANY_VALUES = 10
# What the user can choose for the target: guessed, a number (regression) or categories (classification).
TASK_CHOICES = ("auto", "number", "categories")
MAX_CHOSEN_CLASSES = 100     # more values than this cannot be scored as categories


def runs_in_order(values) -> bool:
    """True when most steps between neighbouring distinct values are 1, as in a grade or a count."""
    steps = np.diff(np.unique(np.asarray(values, dtype=float)))
    return bool(len(steps)) and bool(np.mean(steps == 1) > 0.5)


def detect_task(y: pd.Series) -> Task:
    """Guess binary, multiclass or regression from the target column.

    Text and booleans are categories. Numbers are a number when some are not whole, when there are more than
    `MAX_CLASSES` distinct values, or when there are more than `MANY_VALUES` that run in steps of 1.
    """
    y = y.dropna()
    n_unique = y.nunique()
    if n_unique < 2:
        raise InputError("The target has only one distinct value, so there is nothing to predict.")
    is_number = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    if is_number:
        values = y.to_numpy(dtype=float)
        all_whole = bool(np.all(values % 1 == 0))
        if not all_whole or n_unique > MAX_CLASSES:
            return "regression"
        if n_unique > MANY_VALUES and runs_in_order(values):
            return "regression"
    return "binary" if n_unique == 2 else "multiclass"


def resolve_task(y: pd.Series, choice: str | None = None) -> Task:
    """The task for a target column: guessed, or as the user chose it.

    `choice` is None or "auto" (guessed), "number" (regression) or "categories" (binary with two values,
    multiclass with more). "regression", "binary" and "multiclass" are taken as given, so code that already
    knows its task keeps it.
    """
    if choice in (None, "auto"):
        return detect_task(y)
    if choice in ("binary", "multiclass"):
        return choice
    if choice not in ("number", "regression", "categories"):
        raise InputError(f"Unknown kind of target '{choice}'. Choose one of: {', '.join(TASK_CHOICES)}.")
    y = y.dropna()
    n_unique = y.nunique()
    if n_unique < 2:
        raise InputError("The target has only one distinct value, so there is nothing to predict.")
    if choice in ("number", "regression"):
        if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
            raise InputError(f"The target '{y.name}' holds text or yes/no values, so it cannot be scored as a "
                             f"number. Choose categories, or let LeakDeflator choose.")
        return "regression"
    if n_unique > MAX_CHOSEN_CLASSES:
        raise InputError(f"The target '{y.name}' has {n_unique:,} different values, too many to score as "
                         f"categories. Choose a number, or let LeakDeflator choose.")
    return "binary" if n_unique == 2 else "multiclass"


@dataclass
class PredictionSet:
    """Predictions for some test rows.

    Classification uses `proba` and `classes`; regression uses `values`.
    `values` can also hold predicted labels when there are no probabilities.
    """

    rows: np.ndarray
    y_true: np.ndarray
    proba: np.ndarray | None = None
    classes: np.ndarray | None = None
    values: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def subset(self, keep) -> PredictionSet:
        """Keep the rows selected by a boolean mask or a list of positions."""
        return PredictionSet(
            rows=self.rows[keep],
            y_true=self.y_true[keep],
            proba=None if self.proba is None else self.proba[keep],
            classes=self.classes,
            values=None if self.values is None else self.values[keep],
        )

    def predicted_labels(self) -> np.ndarray:
        if self.values is not None:
            return self.values
        if self.proba is None or self.classes is None:
            raise InputError("These predictions contain neither labels nor probabilities.")
        return self.classes[np.argmax(self.proba, axis=1)]


@dataclass(frozen=True)
class Metric:
    """A scoring rule. Returns NaN when the score cannot be computed."""

    name: str
    tasks: tuple[str, ...]
    greater_is_better: bool
    needs_proba: bool
    func: Callable[[PredictionSet], float]

    def __call__(self, ps: PredictionSet) -> float:
        if len(ps) == 0:
            return float("nan")
        try:
            return float(self.func(ps))
        except ValueError:
            return float("nan")

    def gain(self, leaky: float, fixed: float) -> float:
        """How much better the leaky score looks than the fixed one."""
        if self.greater_is_better:
            return leaky - fixed
        return fixed - leaky


def _roc_auc(ps: PredictionSet) -> float:
    if ps.proba is None or ps.classes is None:
        raise InputError("ROC AUC needs predicted probabilities (a 'score' column).")
    if len(ps.classes) == 2:
        return roc_auc_score(ps.y_true == ps.classes[1], ps.proba[:, 1])
    return roc_auc_score(ps.y_true, ps.proba, multi_class="ovr", average="macro", labels=ps.classes)


def _accuracy(ps: PredictionSet) -> float:
    return accuracy_score(ps.y_true, ps.predicted_labels())


def _balanced_accuracy(ps: PredictionSet) -> float:
    return balanced_accuracy_score(ps.y_true, ps.predicted_labels())


def _f1(ps: PredictionSet) -> float:
    if ps.classes is not None and len(ps.classes) == 2:
        return f1_score(ps.y_true, ps.predicted_labels(), pos_label=ps.classes[1])
    return f1_score(ps.y_true, ps.predicted_labels(), average="macro")


def _r2(ps: PredictionSet) -> float:
    return r2_score(ps.y_true, ps.values)


def _mae(ps: PredictionSet) -> float:
    return mean_absolute_error(ps.y_true, ps.values)


def _rmse(ps: PredictionSet) -> float:
    return float(np.sqrt(mean_squared_error(ps.y_true, ps.values)))


CLASSIFICATION = ("binary", "multiclass")
REGRESSION = ("regression",)

METRICS = {
    "roc_auc": Metric("roc_auc", CLASSIFICATION, True, True, _roc_auc),
    "accuracy": Metric("accuracy", CLASSIFICATION, True, False, _accuracy),
    "balanced_accuracy": Metric("balanced_accuracy", CLASSIFICATION, True, False, _balanced_accuracy),
    "f1": Metric("f1", CLASSIFICATION, True, False, _f1),
    "r2": Metric("r2", REGRESSION, True, False, _r2),
    "mae": Metric("mae", REGRESSION, False, False, _mae),
    "rmse": Metric("rmse", REGRESSION, False, False, _rmse),
}


def weighted_scores(metric: Metric, ps: PredictionSet, weights: np.ndarray) -> np.ndarray | None:
    """Score many resamples at once.

    `weights` has one row per resample and one column per prediction; a weight of 2
    means the row was drawn twice. Returns one score per resample, or None when this
    metric has no fast version (the caller then scores each resample separately).
    """
    w = weights.astype(float)
    total = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        if metric.name == "roc_auc" and ps.proba is not None and ps.classes is not None:
            if len(ps.classes) == 2:
                return _weighted_auc(ps.proba[:, 1], ps.y_true == ps.classes[1], w)
            return _weighted_multiclass_auc(ps, w)
        if metric.name == "accuracy":
            correct = ps.predicted_labels() == ps.y_true
            return np.where(total > 0, (w * correct).sum(axis=1) / total, np.nan)
        if metric.name in ("r2", "mae", "rmse") and ps.values is not None:
            y = ps.y_true.astype(float)
            error = y - ps.values
            if metric.name == "mae":
                return np.where(total > 0, (w * np.abs(error)).sum(axis=1) / total, np.nan)
            if metric.name == "rmse":
                return np.where(total > 0, np.sqrt((w * error ** 2).sum(axis=1) / total), np.nan)
            mean = (w * y).sum(axis=1) / total
            spread = (w * (y - mean[:, None]) ** 2).sum(axis=1)
            residual = (w * error ** 2).sum(axis=1)
            return np.where(spread > 0, 1 - residual / spread, np.nan)
    return None


def _weighted_auc(score: np.ndarray, positive: np.ndarray, w: np.ndarray) -> np.ndarray:
    """ROC AUC of one score against a yes/no truth, for every row of weights at once (ties count a half)."""
    order = np.argsort(score, kind="stable")
    sorted_score = score[order]
    starts = np.flatnonzero(np.r_[True, sorted_score[1:] != sorted_score[:-1]])
    pos = np.add.reduceat(w[:, order] * positive[order], starts, axis=1)
    neg = np.add.reduceat(w[:, order] * ~positive[order], starts, axis=1)
    neg_below = np.cumsum(neg, axis=1) - neg
    pairs = pos.sum(axis=1) * neg.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = (pos * (neg_below + 0.5 * neg)).sum(axis=1) / pairs
    return np.where(pairs > 0, auc, np.nan)


def _weighted_multiclass_auc(ps: PredictionSet, w: np.ndarray) -> np.ndarray | None:
    """ROC AUC for more than two classes, each class against the rest and averaged (as `_roc_auc` asks of
    scikit-learn), for every row of weights at once. A resample is missing (NaN) where scikit-learn would refuse
    it: a class with no test row or no other row, or a label the model does not know. None (score one resample
    at a time) when the probabilities do not add up to 1 or the classes are not in order, which scikit-learn
    refuses as a whole."""
    classes = np.asarray(ps.classes)
    if ps.proba.shape[1] != len(classes) or not np.array_equal(np.unique(classes), classes):
        return None
    if not np.allclose(1, ps.proba.sum(axis=1)):
        return None
    per_class = [_weighted_auc(ps.proba[:, k], ps.y_true == label, w) for k, label in enumerate(classes)]
    auc = np.mean(per_class, axis=0)
    unknown = ~np.isin(ps.y_true, classes)
    if unknown.any():
        auc[(w[:, unknown] > 0).any(axis=1)] = np.nan
    return auc


def chance_score(metric: Metric, y_true) -> float | None:
    """The score a model with no skill would get, as a reference point."""
    y = pd.Series(y_true).dropna()
    if len(y) == 0:
        return None
    if metric.name == "roc_auc":
        return 0.5
    if metric.name == "accuracy":
        return float(y.value_counts(normalize=True).max())
    if metric.name == "balanced_accuracy":
        return 1 / y.nunique()
    if metric.name == "r2":
        return 0.0
    if metric.name == "mae":
        return float((y - y.median()).abs().mean())
    if metric.name == "rmse":
        return float(y.std(ddof=0))
    return None


def get_metric(name: str, task: Task) -> Metric:
    """Find a metric by name; "auto" means AUC for classification and R² for regression."""
    if name == "auto":
        name = "r2" if task == "regression" else "roc_auc"
    if name not in METRICS:
        raise InputError(f"Unknown metric '{name}'. Choose one of: {', '.join(METRICS)}.")
    metric = METRICS[name]
    if task not in metric.tasks:
        raise InputError(f"The metric '{name}' does not apply to a {task} task.")
    return metric


def seconds_since_epoch(stamps) -> np.ndarray:
    """Seconds since 1970-01-01 UTC, whatever the stored resolution (pandas 3 stores
    microseconds, pandas 2 nanoseconds). Dates without a time zone count as UTC."""
    stamps = pd.Series(stamps)
    if stamps.dt.tz is None:
        stamps = stamps.dt.tz_localize("UTC")
    return ((stamps - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn dates into numbers (seconds) and booleans into 0/1."""
    out = frame.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = seconds_since_epoch(out[col])
        elif pd.api.types.is_bool_dtype(out[col]):
            out[col] = out[col].astype(int)
    return out


def build_pipeline(frame: pd.DataFrame, task: Task, kind: ModelKind = "boosting", seed: int = 0) -> Pipeline:
    """The reference model: imputation, scaling and one-hot encoding, then the model."""
    numeric = frame.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in frame.columns if c not in numeric]

    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=30, sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ("num", numeric_steps, numeric),
        ("cat", categorical_steps, categorical),
    ])

    if task == "regression":
        model = Ridge() if kind == "linear" else HistGradientBoostingRegressor(random_state=seed)
    elif kind == "linear":
        model = LogisticRegression(max_iter=1000)
    else:
        model = HistGradientBoostingClassifier(random_state=seed)
    return Pipeline([("preprocess", preprocess), ("model", model)])


def fit_predict(state: AuditState, task: Task, kind: ModelKind = "boosting") -> PredictionSet:
    """Train the reference model on the training rows and predict the test rows."""
    if not state.feature_columns:
        raise InputError("There are no feature columns left to train a model on.")
    X = prepare_features(state.data[state.feature_columns])
    y = state.data[state.target].to_numpy()
    X_train, y_train = X.iloc[state.train_idx], y[state.train_idx]
    X_test, y_test = X.iloc[state.test_idx], y[state.test_idx]
    if pd.Series(y_train).nunique() < 2:
        raise InputError("The training rows contain only one target value; the model cannot learn.")

    pipeline = build_pipeline(X, task, kind, seed=state.child_seed(STREAM_MODEL))
    if state.resample and task != "regression":
        # Oversample the training rows only, after preprocessing, then fit the model.
        from leakdeflator.core.resample import smote_resample

        features = pipeline.named_steps["preprocess"].fit_transform(X_train, y_train)
        features, y_fit = smote_resample(features, y_train, state.resample["targets"],
                                         state.rng(STREAM_RESAMPLE), k=state.resample.get("k", 5))
        pipeline.named_steps["model"].fit(features, y_fit)
    else:
        pipeline.fit(X_train, y_train)

    classes = None if task == "regression" else pipeline.named_steps["model"].classes_
    if len(state.test_idx) == 0:
        # fixes can remove every test row; the score is then missing, not an error
        empty = np.empty(0)
        if task == "regression":
            return PredictionSet(rows=state.test_idx, y_true=y_test, values=empty)
        return PredictionSet(rows=state.test_idx, y_true=y_test, proba=np.empty((0, len(classes))), classes=classes)
    if task == "regression":
        return PredictionSet(rows=state.test_idx, y_true=y_test, values=pipeline.predict(X_test))
    return PredictionSet(
        rows=state.test_idx,
        y_true=y_test,
        proba=pipeline.predict_proba(X_test),
        classes=classes,
    )
