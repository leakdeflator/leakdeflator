"""Rebuild, don't run: the user's own steps and model, read from the script and built from an allow-list.

The script is never executed. A class is rebuilt only when it comes from one of the modules listed here,
which this tool imports by its own list and never by a name taken from the script, and only when every
setting is written out in the code as a plain value. Anything else is left alone, with the reason.
"""
from __future__ import annotations

import ast
import importlib
import inspect
from dataclasses import dataclass, field

from .flow import HELD_OUT, Estimator, Flow

ALLOWED = ("sklearn.linear_model", "sklearn.ensemble", "sklearn.tree", "sklearn.svm", "sklearn.neighbors",
           "sklearn.naive_bayes", "sklearn.neural_network", "sklearn.discriminant_analysis",
           "sklearn.preprocessing", "sklearn.impute", "sklearn.feature_selection", "sklearn.decomposition",
           "xgboost", "lightgbm")
SCORE_FUNCTIONS = ("f_classif", "f_regression", "chi2", "mutual_info_classif", "mutual_info_regression")
LEFT_OUT = ("n_jobs", "verbose", "verbosity", "warm_start", "memory", "nthread", "thread_count")   # time and printing
CAPS = {"n_estimators": 2000, "max_iter": 20000, "num_boost_round": 2000}      # a typo must not run for days


@dataclass
class Rebuilt:
    """One estimator of the script: its class, where it was fitted, its settings, or why it is not rebuilt."""

    name: str
    line: int
    module: str = ""
    params: dict = field(default_factory=dict)
    positional: list = field(default_factory=list)      # ("value", v) or ("function", name), in the order written
    reason: str = ""
    parts: list = field(default_factory=list)           # a pipeline: its steps, each rebuilt, in order
    note: str = ""                                      # what of the script was not repeated (a search)

    @property
    def ok(self) -> bool:
        return not self.reason

    def text(self) -> str:
        if self.parts:
            return f"Pipeline({', '.join(part.text() for part in self.parts)})"
        shown = [value if kind == "function" else repr(value) for kind, value in self.positional]
        shown += [f"{key}={value if isinstance(value, Function) else repr(value)}" for key, value in self.params.items()]
        return f"{self.name}({', '.join(shown)})"

    def build(self):
        """The estimator as an object of the real class, or None when it cannot be made."""
        if not self.ok:
            return None
        if self.parts:
            built = [part.build() for part in self.parts]
            if any(step is None for step in built):
                return None
            from sklearn.pipeline import make_pipeline
            return make_pipeline(*built)
        try:
            cls = getattr(importlib.import_module(self.module), self.name)
            names = [p for p in inspect.signature(cls).parameters]
            settings = dict(zip(names, [self.resolve(kind, value) for kind, value in self.positional]))
            settings.update({k: self.resolve("function", str(v)) if isinstance(v, Function) else v
                             for k, v in self.params.items()})
            settings = {k: min(v, CAPS[k]) if k in CAPS and isinstance(v, int) and not isinstance(v, bool) else v
                        for k, v in settings.items() if k not in LEFT_OUT}
            return cls(**settings)
        except Exception:       # a setting the class does not have, a library that is not installed
            return None

    @staticmethod
    def resolve(kind: str, value):
        if kind != "function":
            return value
        return getattr(importlib.import_module("sklearn.feature_selection"), value)


class Function(str):
    """The name of a score function of scikit-learn given as a setting (f_classif, chi2)."""


@dataclass
class Protocol:
    """What the script trains and scores with."""

    steps: list
    model: Rebuilt | None

    def step(self, name: str | None, line: int) -> Rebuilt | None:
        return next((s for s in self.steps if s.name == name and s.line == line), None)


def module_of(qualified: str) -> str | None:
    """sklearn.linear_model._logistic.LogisticRegression -> sklearn.linear_model, if it is on the list."""
    parts = qualified.split(".")
    module = ".".join(parts[:2]) if parts[0] == "sklearn" else parts[0]
    return module if module in ALLOWED and len(parts) > 1 else None


def rebuilt(estimator: Estimator, names: dict, line: int | None = None) -> Rebuilt:
    out = Rebuilt(estimator.name, estimator.fit_line if line is None else line)
    module = module_of(estimator.qualified)
    if module is None:
        where = estimator.qualified.rsplit(".", 1)[0] if "." in estimator.qualified else "the script itself"
        out.reason = f"it comes from {where}, which is not a library this tool rebuilds"
        return out
    out.module = module
    call = estimator.call

    def read(node, label: str):
        if isinstance(node, ast.Name) and node.id in SCORE_FUNCTIONS and \
                names.get(node.id, "").startswith("sklearn.feature_selection"):
            return "function", node.id
        try:
            return "value", ast.literal_eval(node)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            out.reason = out.reason or f"its setting {label} is not a written-out value"
            return "value", None

    for position, node in enumerate(call.args if call is not None else []):
        out.positional.append(read(node, f"number {position + 1}"))
    for keyword in (call.keywords if call is not None else []):
        if keyword.arg is None:
            out.reason = out.reason or "its settings are passed as **settings"
            continue
        kind, value = read(keyword.value, keyword.arg)
        out.params[keyword.arg] = Function(value) if kind == "function" else value
    return out


def rebuilt_model(estimator: Estimator, names: dict) -> Rebuilt:
    """What the script fits and scores, as a whole: a pipeline with every step, the model a search goes over."""
    if estimator.category == "search" and estimator.inner is not None:
        out = rebuilt_model(estimator.inner, names)
        out.note = out.note or (f"The search over settings ({estimator.name}) was not repeated: the model has the "
                                f"settings written in the code.")
        return out
    if estimator.category == "pipeline" and estimator.steps:
        parts = [rebuilt_model(step, names) for step in estimator.steps]
        out = Rebuilt("Pipeline", estimator.fit_line or estimator.line, parts=parts)
        broken = next((part for part in parts if not part.ok), None)
        if broken is not None:
            out.reason = f"its step {broken.name} is not rebuilt: {broken.reason}"
        out.note = next((part.note for part in parts if part.note), "")
        return out
    return rebuilt(estimator, names)


def read_protocol(flow: Flow) -> Protocol:
    """The steps the script fits and the model it scores, from a script that has been read."""
    steps = [rebuilt(e, flow.names) for e in flow.estimators
             if e.category in ("transformer", "selector") and e.fit_line and not e.steps]
    scored = [e.estimator for e in flow.events
              if e.kind == "eval" and e.estimator is not None and e.value.role in HELD_OUT]
    fitted = [e.estimator for e in flow.events if e.kind == "fit" and e.estimator is not None
              and e.estimator.final().category in ("model", "unknown")]
    cross_validated = [e.estimator for e in flow.events if e.kind == "cv" and e.estimator is not None]
    chosen = (scored or fitted or cross_validated or [None])[-1]
    return Protocol(steps, rebuilt_model(chosen, flow.names) if chosen is not None else None)
