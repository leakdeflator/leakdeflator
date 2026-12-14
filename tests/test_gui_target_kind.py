"""The window's side of M3 and M4 (main bugs plan, 14 December 2026): "What the target is" under Advanced options,
the note on the findings page that says how the target was read, and the warning on a card whose fix takes away
most of the test rows."""
from gui_support import import_tkinter

import_tkinter(module_level=True)

import numpy as np  # noqa: E402
from test_gui_app import app, wait  # noqa: E402,F401
from test_target_kind import grades  # noqa: E402

from leakdeflator.gui import controller as ctl  # noqa: E402


def test_the_kind_of_target_is_an_advanced_option(app):
    assert app.task_combo.get() == "Chosen for me (default)"
    assert app.task_combo.cget("values")[1] == "A number (grade, count, price)"
    app.task_combo.set("Categories (classes, yes/no)")
    app.task_combo.event_generate("<<ComboboxSelected>>")
    assert app.task_choice.get() == "categories"


def test_the_findings_page_says_how_the_target_was_read(app, tmp_path):
    data = grades()
    data["split"] = np.where(np.random.default_rng(1).random(len(data)) < 0.25, "test", "train")
    data.to_csv(tmp_path / "grades.csv", index=False)
    app.data_path.set(str(tmp_path / "grades.csv"))
    app._load_columns()
    wait(app)
    app.target.set("G3")
    app.n_boot.set("0")
    app.n_repeats.set("0")
    assert app.request().task == "auto"
    app._detect()
    wait(app)
    assert app.errors == [] and app.audit.task == "regression"
    assert app.task_text.get().startswith("'G3' is read as a number, guessed from its values.")

    app.task_choice.set("categories")                # an answer the findings depend on
    assert app.request().task == "categories"
    app._detect()
    wait(app)
    assert app.audit.task == "multiclass"
    assert app.task_text.get().endswith("categories, as you chose under Advanced options.")


def test_a_card_shows_its_warning_above_everything_else(app):
    info = ctl.FindingCard("hidden_groups", "Hidden groups", "Found", "Rows sharing …", "61", "test rows",
                           warning="61 of 79 test rows (77%) have the same 'absences' + 'G1' as a training row.")
    card = app._finding_card(app.findings_scroll.body, info, [], False)
    assert card.warning.cget("text") == info.warning
    plain = app._finding_card(app.findings_scroll.body, ctl.FindingCard("exact_duplicates", "Exact duplicates",
                                                                        "Found", "…", "3", "test rows"), [], False)
    assert plain.warning is None
