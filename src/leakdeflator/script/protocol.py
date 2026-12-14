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

from .flow import HELD_OUT, TEST, Estimator, Flow

ALLOWED = ("sklearn.linear_model", "sklearn.ensemble", "sklearn.tree", "sklearn.svm", "sklearn.neighbors",
           "sklearn.naive_bayes", "sklearn.neural_network", "sklearn.discriminant_analysis",
           "sklearn.preprocessing", "sklearn.impute", "sklearn.feature_selection", "sklearn.decomposition",
           "xgboost", "lightgbm")
SCORE_FUNCTIONS = ("f_classif", "f_regression", "chi2", "mutual_info_classif", "mutual_info_regression")
LEFT_OUT = ("n_jobs", "verbose", "verbosity", "warm_start", "memory", "nthread", "thread_count")   # time and printing
CAPS = {"n_estimators": 2000, "max_iter": 20000, "num_boost_round": 2000}      # a typo must not run for days
MOST_CANDIDATES = 30        # of one model tried with many values of a setting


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
    columns: list = field(default_factory=list)         # a ColumnTransformer: (rebuilt step or "passthrough", names)
    remainder: object = "drop"                          # a ColumnTransformer: what happens to the other columns
    note: str = ""                                      # what of the script was not repeated (a search)

    @property
    def ok(self) -> bool:
        return not self.reason

    def text(self) -> str:
        if self.columns:
            shown = [f"{step if isinstance(step, str) else step.text()} on {', '.join(names)}" for step, names in self.columns]
            if self.remainder != "drop":
                shown.append("the rest passed through" if self.remainder == "passthrough"
                             else f"{self.remainder.text()} on the rest")
            return f"ColumnTransformer({'; '.join(shown)})"
        if self.parts:
            return f"Pipeline({', '.join(part.text() for part in self.parts)})"
        shown = [value if kind == "function" else repr(value) for kind, value in self.positional]
        shown += [f"{key}={value if isinstance(value, Function) else repr(value)}" for key, value in self.params.items()]
        return f"{self.name}({', '.join(shown)})"

    def build(self):
        """The estimator as an object of the real class, or None when it cannot be made."""
        if not self.ok:
            return None
        if self.columns:
            from sklearn.compose import ColumnTransformer
            steps = [(step if isinstance(step, str) else step.build(), names) for step, names in self.columns]
            rest = self.remainder if isinstance(self.remainder, str) else self.remainder.build()
            if rest is None or any(step is None for step, _ in steps):
                return None
            return ColumnTransformer([(f"part{i}", step, names) for i, (step, names) in enumerate(steps)], remainder=rest)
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
    candidates: list = field(default_factory=list)      # the models scored on the test rows, to choose between
    split: dict | None = None       # the settings of the script's one train_test_split, when they are written out

    def step(self, name: str | None, line: int) -> Rebuilt | None:
        return next((s for s in self.steps if s.name == name and s.line == line), None)


def module_of(qualified: str) -> str | None:
    """sklearn.linear_model._logistic.LogisticRegression -> sklearn.linear_model, if it is on the list."""
    parts = qualified.split(".")
    module = ".".join(parts[:2]) if parts[0] == "sklearn" else parts[0]
    return module if module in ALLOWED and len(parts) > 1 else None


def rebuilt(estimator: Estimator, names: dict, line: int | None = None, known: dict | None = None) -> Rebuilt:
    """`known` gives the value of a name used as a setting: the loop variable, in one round of its loop."""
    out = Rebuilt(estimator.name, estimator.fit_line if line is None else line)
    module = module_of(estimator.qualified)
    if module is None:
        where = estimator.qualified.rsplit(".", 1)[0] if "." in estimator.qualified else "the script itself"
        out.reason = f"it comes from {where}, which is not a library this tool rebuilds"
        return out
    out.module = module
    call = estimator.call

    def read(node, label: str):
        if isinstance(node, ast.Name) and known and node.id in known:
            return "value", known[node.id]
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


def rebuilt_model(estimator: Estimator, names: dict, known: dict | None = None) -> Rebuilt:
    """What the script fits and scores, as a whole: a pipeline with every step, the model a search goes over."""
    if estimator.category == "search" and estimator.inner is not None:
        out = rebuilt_model(estimator.inner, names, known)
        out.note = out.note or (f"The search over settings ({estimator.name}) was not repeated: the model has the "
                                f"settings written in the code.")
        return out
    if estimator.category == "pipeline" and estimator.steps:
        parts = [rebuilt_model(step, names, known) for step in estimator.steps]
        out = Rebuilt("Pipeline", estimator.fit_line or estimator.line, parts=parts)
        broken = next((part for part in parts if not part.ok), None)
        if broken is not None:
            out.reason = f"its step {broken.name} is not rebuilt: {broken.reason}"
        out.note = next((part.note for part in parts if part.note), "")
        return out
    return rebuilt(estimator, names, known=known)


def rebuilt_columns(estimator: Estimator, flow: Flow) -> Rebuilt:
    """A ColumnTransformer: each transformer rebuilt, with the names of the columns it is given.

    The columns have to be names written in the code. Positions are not taken: the audited file may hold its
    columns in another order than the table the script had at that line.
    """
    out = Rebuilt(estimator.name, estimator.fit_line)
    call = estimator.call
    by_call = {id(e.call): e for e in flow.estimators if e.call is not None}
    short = estimator.name == "make_column_transformer"

    def fail(reason: str) -> None:
        out.reason = out.reason or reason

    def one(node):
        """A transformer of the list: an estimator made there or before, or the words passthrough and drop."""
        if isinstance(node, ast.Constant) and node.value in ("passthrough", "drop"):
            return node.value
        made = by_call.get(id(node))
        if made is None and isinstance(node, ast.Name):
            held = flow.env.get(node.id)
            made = held.estimator if held is not None and held.kind == "estimator" else None
        if made is None:
            fail("one of its transformers is not an estimator this tool can read")
            return "drop"
        part = rebuilt_model(made, flow.names)
        if not part.ok:
            fail(f"its {part.name} is not rebuilt: {part.reason}")
        return part

    def names_of(node) -> list[str]:
        try:
            given = ast.literal_eval(node)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            held = flow.env.get(node.id) if isinstance(node, ast.Name) else None
            given = [item.constant for item in held.items] if held is not None and held.kind == "tuple" else None
        given = [given] if isinstance(given, str) else given
        if not isinstance(given, (list, tuple)) or not given:
            fail("its columns are not written out as names")
            return []
        if not all(isinstance(name, str) for name in given):
            fail("its columns are given by position, which the audited file may order differently")
            return []
        return list(given)

    if call is None:
        fail("the call that made it was not found")
        return out
    listed = call.args if short else None
    if not short:
        first = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "transformers"), None)
        listed = first.elts if isinstance(first, (ast.List, ast.Tuple)) else None
    if not listed:
        fail("its list of transformers is not written out")
        return out
    for item in listed:
        if not isinstance(item, ast.Tuple) or len(item.elts) != (2 if short else 3):
            fail("its list of transformers is not written out")
            continue
        step_node, columns_node = item.elts[-2], item.elts[-1]
        out.columns.append((one(step_node), names_of(columns_node)))
    rest = next((k.value for k in call.keywords if k.arg == "remainder"), None)
    if rest is not None:
        out.remainder = one(rest)
    return out


def written_out(node) -> list | None:
    """The values a loop goes through, when the code states them: a list of plain values, or a range of numbers."""
    try:
        if isinstance(node, (ast.List, ast.Tuple)):
            return [ast.literal_eval(element) for element in node.elts]
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "range" and not node.keywords and 1 <= len(node.args) <= 3:
            bounds = [ast.literal_eval(argument) for argument in node.args]
            if all(isinstance(b, int) and not isinstance(b, bool) for b in bounds):
                return list(range(*bounds)[:MOST_CANDIDATES + 1])
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        pass
    return None


def variants(estimator: Estimator, flow: Flow) -> list[Rebuilt]:
    """One model made anew in every round of a loop, with the loop's value as a setting: one candidate a value."""
    used = {n.id for n in ast.walk(estimator.call) if isinstance(n, ast.Name)} if estimator.call is not None else set()
    for number in reversed(estimator.loops):
        loop = flow.loop_nodes.get(number)
        if isinstance(loop, ast.For) and isinstance(loop.target, ast.Name) and loop.target.id in used:
            values = written_out(loop.iter)
            if values is None or len(values) > MOST_CANDIDATES:
                break           # not stated in the code, or too many to run
            return [rebuilt_model(estimator, flow.names, {loop.target.id: value}) for value in values]
    return [rebuilt_model(estimator, flow.names)]


def listed_together(flow: Flow) -> list[list[Estimator]]:
    """Models written side by side in one list, tuple or dict: [LogisticRegression(), KNeighborsClassifier()]."""
    by_call = {id(e.call): e for e in flow.estimators if e.call is not None}
    groups = []
    for node in ast.walk(flow.tree):
        if not isinstance(node, (ast.List, ast.Tuple, ast.Dict)):
            continue
        inside = [by_call[id(n)] for n in ast.walk(node) if id(n) in by_call]
        models = [e for e in inside if e.category in ("pipeline", "search", "model", "unknown")
                  and not any(e in other.steps or e is other.inner for other in inside)]
        if len(models) >= 2:
            groups.append(models)
    return sorted(groups, key=len, reverse=True)


def candidates_of(flow: Flow) -> list[Rebuilt]:
    """The models the script scores on the test rows: what it can choose between there."""
    scored = []
    for event in flow.events:
        on_test = event.kind == "eval" and event.value.role == TEST and not event.value.fold
        if on_test and event.estimator is not None and event.estimator not in scored:
            scored.append(event.estimator)
    groups, out, done = listed_together(flow), [], set()
    for estimator in scored:
        group = next((g for g in groups if estimator in g), [estimator])
        for member in group:
            if id(member) not in done:
                done.add(id(member))
                out += variants(member, flow) if len(group) == 1 else [rebuilt_model(member, flow.names)]
    return out


def split_of(flow: Flow) -> dict | None:
    """test_size, train_size, random_state and shuffle of the script's only train_test_split, all written out.

    With them the training rows can be put in the order the script had them, which a model that draws at
    random from its rows (a random forest) depends on. Without a written-out random_state the order is not
    known, and neither is it when the script splits more than once.
    """
    lines = {e.line for e in flow.events if e.kind == "split" and e.detail.get("how") == "train_test_split"}
    calls = [n for n in ast.walk(flow.tree) if isinstance(n, ast.Call) and n.lineno in lines
             and getattr(n.func, "attr", getattr(n.func, "id", "")) == "train_test_split"]
    if len(lines) != 1 or len(calls) != 1:
        return None
    out = {"stratify": False}
    for keyword in calls[0].keywords:
        if keyword.arg == "stratify":
            out["stratify"] = not (isinstance(keyword.value, ast.Constant) and keyword.value.value is None)
        elif keyword.arg in ("test_size", "train_size", "random_state", "shuffle"):
            try:
                out[keyword.arg] = ast.literal_eval(keyword.value)
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                return None
        else:
            return None
    return out if isinstance(out.get("random_state"), int) else None


def read_protocol(flow: Flow) -> Protocol:
    """The steps the script fits and the model it scores, from a script that has been read."""
    steps = [rebuilt(e, flow.names) for e in flow.estimators
             if e.category in ("transformer", "selector") and e.fit_line and not e.steps]
    steps += [rebuilt_columns(e, flow) for e in flow.estimators
              if e.name in ("ColumnTransformer", "make_column_transformer") and e.fit_line]
    scored = [e.estimator for e in flow.events
              if e.kind == "eval" and e.estimator is not None and e.value.role in HELD_OUT]
    fitted = [e.estimator for e in flow.events if e.kind == "fit" and e.estimator is not None
              and e.estimator.final().category in ("model", "unknown")]
    cross_validated = [e.estimator for e in flow.events if e.kind == "cv" and e.estimator is not None]
    chosen = (scored or fitted or cross_validated or [None])[-1]
    return Protocol(steps, rebuilt_model(chosen, flow.names) if chosen is not None else None, candidates_of(flow),
                    split_of(flow))
