import gc
import sys

import numpy as np
import pandas as pd
import pytest

from leakdeflator import AuditState


def collects_tk(module_name: str, tk_loaded: bool) -> bool:
    """Whether garbage is collected after a test: after the window's tests, once Tk is loaded."""
    return tk_loaded and module_name.rpartition(".")[2].startswith("test_gui")


@pytest.fixture(autouse=True)
def _collect_tk_objects(request):
    """Free the Tk objects a window test leaves behind now, on the main thread. Left to the garbage collector,
    they can be freed later in another thread (coverage's or the test runner's), which Tcl does not allow: on
    Windows, since the tests run in parallel, the next window test's Tcl then could not read its own script files
    (palette.tcl, sv.tcl) or the worker crashed. test_gui_app's own fixture already does this for its window."""
    yield
    module = getattr(request.node, "module", None)
    if module is not None and collects_tk(module.__name__, "tkinter" in sys.modules):
        gc.collect()


@pytest.fixture
def clean_state() -> AuditState:
    """120 well-separated random rows, 90 train / 30 test, no leaks."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "x1": rng.normal(size=120),
            "x2": rng.normal(size=120),
            "x3": rng.integers(0, 1000, size=120),
            "y": rng.integers(0, 2, size=120),
        }
    )
    return AuditState(data=data, target="y", train_idx=np.arange(90), test_idx=np.arange(90, 120))


@pytest.fixture
def grouped_data() -> pd.DataFrame:
    """20 patients with 10 rows each."""
    rng = np.random.default_rng(1)
    patients = np.repeat([f"P{i:02d}" for i in range(20)], 10)
    return pd.DataFrame(
        {
            "patient_id": patients,
            "age": np.repeat(rng.integers(20, 80, size=20), 10),
            "signal": rng.normal(size=200),
            "y": rng.normal(size=200),
        }
    )
