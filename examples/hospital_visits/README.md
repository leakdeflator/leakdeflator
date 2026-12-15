# Case study 3: hospital visits, with leaks planted on purpose

**Data:** made up by `make_data.py`, so it can be shared freely. 450 patients and their 2,791 hospital
visits (90 of them repeated, see below). Target: `readmitted` (0 or 1). The split is the `split` column of the
same file.

The two real examples show LeakDeflator on data where nobody knows the full truth. Here we built the data
ourselves and put three leaks in on purpose, so every number the tool gives can be checked against the right
answer.

## What was planted

| Leak | How it was planted | Where it hides |
| --- | --- | --- |
| Group leakage | The visits were split one by one, not patient by patient, so 362 of the 450 patients have visits on both sides. Part of each patient's risk is in no column, and the model learns it from the patient's other visits. | Every row looks normal; only the `patient_id` column shows it |
| Exact duplicates | 90 training visits were repeated by the "export" and the repeats were put in the test part (the last 90 rows of the file). | The copies sit among 727 test rows |
| Target proxy | `followup_call_booked` is filled in after the patient comes back, so it matches `readmitted` on 88% of the visits. | It looks like an ordinary yes/no column |

`train_model.py` is the script an analyst in a hurry might write for this data. It adds two leaks in the code:
the scaler is fitted on every row before the split, and three models are compared on the test rows and the
best one is kept.

## The truth

`make_data.py` also builds the same patients with no leak at all (split by patient, no repeated visits, no
follow-up column) and with every mix of the three leaks, and scores LeakDeflator's own reference model on each,
averaged over 20 fresh splits. From those 8 scores the exact Shapley share of each leak follows. The results
are in `truth.json`.

A repeated visit only leaks when it sits on the other side of the split from its original. When the data is
split by patient, the copy follows its patient into training and does nothing, so in the truth the copies only
matter together with the group leak. LeakDeflator's fixes work the same way.

## What LeakDeflator finds

Run `python run_demo.py` (about 30 seconds). It prints the findings, the result and this table:

| AUC points | Truth | LeakDeflator | Its 95% interval |
| --- | --- | --- | --- |
| Total inflation | +0.286 | +0.266 | +0.235 to +0.382 |
| Group leakage | +0.055 | +0.040 | +0.018 to +0.115 |
| Exact duplicates | +0.012 | +0.010 | +0.008 to +0.013 |
| Target proxy | +0.220 | +0.216 | +0.193 to +0.271 |

- All three leaks are found: 362 patients on both sides, all 90 copies, and the follow-up column.
- The score goes from 0.939 to 0.673 once they are fixed. The truth, without leaks, is 0.638 on average.
- Every one of the four true numbers lies inside LeakDeflator's interval. The truth is an average over 20
  splits and the audit sees one, so they are not expected to match to the last digit.
- In the script, both code leaks are found, and both are measured at about zero: refitting the scaler on the
  training rows changes nothing for these columns, and picking the best of three models on 727 test rows
  gains little. A leak that is there is not always a leak that matters, and the tool says which is which.

`python train_model.py` shows what the analyst would have reported: AUC 0.940 for the random forest.

**In the desktop window:** choose the data file `visits.csv`, the split *In a column of the data* `split`,
`readmitted` under *The model predicts* and `patient_id` under *Rows belong to*. Click *Add predictions or the
script* and choose `train_model.py`. Click *Look for leaks*, tick `followup_call_booked`, then *Measure the
inflation*.

If `patient_id` is not chosen under *Rows belong to*, the group leak is still noticed, but as a hidden group
with a stricter key (`patient_id` and `glucose`), which covers far fewer test rows. Choose the column when
you know it.

## Make it again

`python make_data.py` writes `visits.csv` and `truth.json` again, the same every time (seed 7), in about 30
seconds. The numbers at the top of the file (`N_PATIENTS`, `N_COPIES`, `PROXY_AGREES`) set the size and
strength of the leaks; `--no-truth` skips measuring the truth.
