"""Leftover Tk objects are collected after the window's tests, on the main thread (tests/conftest.py)."""

from conftest import collects_tk


def test_garbage_is_collected_after_a_window_test_once_tk_is_loaded():
    assert collects_tk("test_gui_theme", tk_loaded=True)
    assert collects_tk("tests.test_gui_review_medium", tk_loaded=True)


def test_nothing_is_collected_before_tk_is_loaded_or_after_other_tests():
    assert not collects_tk("test_gui_theme", tk_loaded=False)
    assert not collects_tk("test_audit", tk_loaded=True)
    assert not collects_tk("test_script_checks", tk_loaded=False)
