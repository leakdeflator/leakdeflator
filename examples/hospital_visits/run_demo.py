"""The hospital-visits demo: audit the made-up hospital data and its training script, then hold the answer
next to the truth that make_data.py measured.

Run from this folder:  python run_demo.py      (about 30 s)
"""
import json
from pathlib import Path

from leakdeflator import Audit

here = Path(__file__).parent
truth = json.loads((here / "truth.json").read_text())

audit = Audit.from_files(
    here / "visits.csv",
    split="split",
    target="readmitted",
    group_col="patient_id",
    seed=42,
    script=here / "train_model.py",
)
for finding in audit.detect():
    print(finding.message)
audit.confirm_proxies(["followup_call_booked"])     # booked after the outcome, so not known in advance
result = audit.quantify()
print()
print(result.summary())
audit.export(here / "output")

if "truth" in truth:
    t = truth["truth"]
    ci = result.interval

    def interval(pair):
        return f"{pair[0]:+.3f} to {pair[1]:+.3f}" if pair else ""

    print()
    print("What we planted, next to what LeakDeflator measured (AUC points)")
    print(f"  {'':<20}{'truth':>8}{'audit':>8}   audit 95% interval")
    print(f"  {'total inflation':<20}{t['inflation']:>+8.3f}{result.inflation:>+8.3f}   "
          f"{interval(ci.inflation_ci if ci else None)}")
    for name, key in (("group", "group_leakage"), ("copies", "exact_duplicates"), ("proxy", "target_proxy")):
        share = result.shapley.get(key, 0.0)
        print(f"  {key:<20}{t['shapley_shares'][name]:>+8.3f}{share:>+8.3f}   "
              f"{interval(ci.shapley_ci.get(key) if ci else None)}")
    print(f"  The truth is the average over {t['rounds']} fresh splits of the same patients; the audit sees one.")
