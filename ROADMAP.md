# LeakDeflator roadmap

The shared task list of the LeakDeflator project: what is done, what is being worked on, and what comes next,
in order. Both authors, and the AI assistants that help them, read this file first and keep it up to date.

*Last updated: 14 December 2026: #52 merged (two crashes from Mahdi's PC test); one owner per task until the
first release; M3 to M6 of the main bugs plan (what the target is, missing scores explained, fast
multi-class AUC).*

---

## First session? Start here

For an author or an AI assistant who has not worked on the project before:

1. `git switch main && git pull`, then `git status` (it must be clean) and `git log --oneline -3`.
2. Read this file to the end, then the user guide (`docs/README.md`) to see what the end user sees.
3. Install the project and run the tests (*Setting up and running*, below), then run the Parkinson's example and
   open the desktop window once.
4. Find the next task under *Remaining work*: the first one that is not done, whose *depends on* tasks are done,
   and that has no one marked on it.
5. Ask your author for the plan file of that work package. Plans live in the authors' planning folder, **not in
   this repository**. If there is no plan yet, writing it is the first step (template below).

## How to use this file

- **Read it at the start of every work session**, after `git pull`.
- **Before starting a task**, mark it `[~]` with your name and branch, and tell the other author. Work that is
  not in this file yet is added here first, so both authors always see everything under way.
- **Tick a task in the same pull request that finishes it**, with the pull-request number.
- **Plans, decisions and reports stay outside the repository**, in the authors' planning folder. This file says
  *what* and *in which order*; the plans say *how* and *why*.
- **This repository will become public.** Write only what may be read by anyone.

Status marks: `[x]` done, `[~]` in progress, `[ ]` to do, `[?]` to decide.

---

## The project in brief

LeakDeflator audits a machine-learning result for **data leakage**. It finds the leaks in the data and the
train/test split, fixes them in every combination and scores the model again, then splits the drop in the score
between the leaks with **Shapley values**, with pairwise interactions and bootstrap 95% intervals. It works from
files alone (data and split, or a predictions file), so it can audit work done in any language. A **reviewer
mode** checks a score that someone else reported. Given the user's **script or notebook**, it also reads the
code, without running it, for leaks that the data cannot show.

**Design principle:** the end user has **no technical background**. They use the **desktop window**, and
LeakDeflator does the whole job: detection, fixes, re-scoring and a plain-language explanation. Benchmarks and
tool comparisons serve the paper only.

**Authors:** Mahdi Farhat and Mohammad Hammoud (Lebanese American University). **Supervisor:** Dr. Seifedine
Kadry. **Target:** a software paper in *SoftwareX*.

---

## Where we are

The repository is `github.com/leakdeflator/leakdeflator` (moved on 10 December 2026, E1). `main` holds WP11
(#35 to #41, 13 December 2026): the second version of the script check, by Mohammad; Mahdi approved it and
its decisions G1 to G5 on 13 December. WP12 to WP14 followed (#42 to #48). Report Draft 2 went to Dr. Kadry
on 14 December. Mahdi's PC test found the bugs listed in E2b; Mahdi labels the fourth set (WP14) blind. The
release (E3) waits for the paper step.

| Pull request | Work package | Content |
| --- | --- | --- |
| #1 | WP1 | Oversampling (SMOTE) detector, robust also on rounded files; its own SMOTE; robustness benchmark |
| #2 | WP2 | BCa bootstrap intervals, stratified and whole-group resampling, one fallback rule |
| #3, #4, #7 | WP5 | Fixes, date parsing, CI (Ubuntu and Windows × Python 3.10, 3.12, 3.14), GUI tests in CI, packaging |
| #5 | WP3 | Reviewer mode; `cleaned_data.csv` and `removed_rows.csv` exports |
| #6 | Rename | The package took the name LeakDeflator |
| #8 | WP4a | LeakBench: 10 datasets, the true inflation from leak-free twins, clean-base checks, paper run |
| #9 | WP4b | Comparison with Deepchecks, Yang et al., LeakageDetector and bioLeak on 322 cases |
| #10 | WP6a | User guide with screenshots, second case study (ML-For-Beginners), taxonomy table, paper tables and figures from one command |
| #11, #17 | WP7 | Three new data detectors (ID leakage, missingness proxy, target encoding); their judged LeakBench run on held-back seeds (four built-in datasets) |
| #12–#16 | WP8 | Script checks: 16 rules (S1–S16) read a `.py` or `.ipynb` file without running it; the effect of S1–S3 on the score is measured; comparison with six script tools and Yang et al. on outside notebooks |
| #18 | Roadmap | This file |
| #19 | Fix 1 | A rebuilt target encoding is learned after the oversampling fix, from real training rows only |
| #20 | WP9 | Detection improvements: near-copy threshold by number of features, proxy rule for weak regression models, LeakBench measurements; judged on held-back seeds 200–209 |
| #21 | Window | Mohammad's new desktop window: three steps down a side bar, panels and bars, the Sun Valley theme (`sv-ttk`); the user guide and screenshots follow it |
| #22 | WP10a | The new repository address everywhere, macOS in CI, how the near-copy and hidden-group checks decide |
| #23 | Export | Mohammad: the export can be one zip with a plain-language `report.html` on top |
| #24 | Window | Mohammad: everything that can be clicked in the window is a button |
| #25 | Window | Mohammad: the seven high-severity issues of the window review (mouse wheel, typed paths, stale results, warnings, window size) |
| #26 | WP10b | The evidence for Dr. Kadry's review (test-row control, leave-one-dataset-out, a second model family, grouped cross-validation, run times, false alarms); the fix for the macOS window hang. Its merge commit's title says "#NN" by mistake |
| #27 | Window | Mohammad: the 14 medium items of the window review (layout at small sizes, worded options, progress and cancel for the checks, keyboard) |
| #28 | Window | Mohammad: the keyboard tests pass on macOS |
| #29 | Window | Mohammad: the nine low items of the window review |
| #30 | Window | Mohammad: a question's heading wraps in a narrow window |
| #31 | macOS | The macOS check blocks a merge again, now that it passes |
| #32 | WP10c | leakr and BORG in the tool comparison, and its protocol (`benchmarks/compare/PROTOCOL.md`) |
| #33 | E2 | The final run: every result of the paper again from one commit per stage, compared with the committed ones; the strict proxy rule for every tool; LeakDeflator gets the script on the script cases; tables T4 and T5 |
| #34 | WP6c | The documents brought up to `main`: architecture diagram, user guide, README; the boxes' text follows the window's scale (150% on Windows) |
| #35 | WP11, ticket 1 | Mohammad: a third outside set for the script check, fixed with its "before" run before the reader changes |
| #36 | WP11, ticket 2 | Mohammad: the script check sees splits written by hand and parts loaded from files |
| #37 | WP11, ticket 3 | Mohammad: the script check follows classes, their fields and methods |
| #38 | WP11, ticket 4 | Mohammad: test scores are followed, so a comparison of them on the test rows is found |
| #39 | WP11, ticket 5 | Mohammad: the preprocessing fingerprint, a scaler fitted on all rows seen in the saved file |
| #40 | WP11, ticket 6 | Mohammad: rebuild, don't run: the script's own step and model measure the S1 to S3 effect |
| #41 | WP11, ticket 7 | Mohammad: the script comparison after WP11 (development) and the third set's "after" run |
| #42 | WP12 | Mohammad: the replay check against scripts run for real; tables of unknown origin, the Keras tokenizer, three false-alarm causes |
| #43 | WP12 | Mohammad: the script's own step runs on the raw columns; the replay check again |
| #44 | WP13, task A | Mohammad: helpers are read through every return; scores written by hand; `fit_sample` |
| #45 | WP13, task B | Mohammad: whole pipelines rebuilt for the replay; a search gives its model; the outside set's last run |
| #46 | WP13, task C | Mohammad: the 19 notebooks of `LeakageRepairPackage` run as written and as repaired, in a sandbox |
| #47 | WP14, tasks 1 to 3 | Mohammad: the third set's misses, the false alarms and the label review, PyTorch and Keras training loops |
| #48 | WP14, tasks 4 to 7 | Mohammad: choosing on the test set measured, `ColumnTransformer`, the forest's row order, LeakVerity on the same scripts, the fourth set drawn |

---

## Remaining work, in order

*Since 8 December 2026, Mahdi (with his assistant) carries out the remaining work; Mohammad agrees with the plan
and the decisions. Steps that need the repository owner's GitHub account say so.*

The order follows one idea: **make `main` sound and agreed first, then describe it, then produce the paper's
inputs, and freeze the code before the final run.**

### Phase A: make `main` sound and organized (now)

**A1. Test `main` on the 4 local setups not yet used** — Mahdi (done)
- [x] Python 3.10 with the oldest supported libraries, 3.10 newest, 3.11 and 3.13 (8 December 2026): 684 passed,
  10 skipped on each, core coverage 96%. With Mohammad's 3.12 and CI, `main` at `d5c2b3f` is tested everywhere.
- *Done when:* the full suite passes on all 4, or each failure is reported with its cause.

**A2. Review of WP7 and WP8 after the fact** — Mahdi
- [x] (8 December 2026; *Review of WP7 and WP8 v1*: nothing to stop, two small *should fix* points.) #11–#16 were merged without a recorded review. Review what can change results or what users see: the
  changes to `core/` (`audit.py`, `detectors.py`, `game.py`, `sensitivity.py`), the script check's entry points
  and the window. Findings go to Mohammad graded *must fix / should fix / fine*.
- [x] Fix from the review (branch `fix-encoding-order`): a rebuilt target encoding is applied after the
  coalition's training-row filter (the oversampling fix), so it is learned from real training rows, not from
  synthetic ones; with a test. Only audits with both leaks change.
- [x] The committed results of `results/paper/` still reproduce: the three new detectors flag nothing in 588 runs
  over every paper scenario of all 10 datasets, and three committed rows run again are identical to 6 decimals.

**A3. WP9: detection improvements** — Mahdi, taking over Mohammad's branch `detection-improvements` (12 commits,
7 December; both authors agreed on 8 December 2026 that Mahdi finishes the remaining work)
- [x] Finish the branch (8 December 2026, plan *WP9 plan v2*): `main` merged in; the judged configuration
  `detection` run on seeds 200 to 209 and committed in `results/detection/`. It confirms the development
  results (strong regression proxies: Parkinson's 30 of 30, Appliances 18 of 20; proxies overall 78% against
  70%; coverage 97.2% when every leak is found). The branch adds: a proxy rule for a target proxy behind a weak regression model; near-copy bar raised to 0.10 with six or
  more numeric features; LeakBench measures planted rows found and the planted proxy's scores; noise sweep of
  planted near copies; a judged configuration for the new rules.
- [x] Pull request with a written review, tests on the 5 setups, 14 checks, merge.
- *Note:* these rules change existing detectors, so `results/paper/` will no longer match the code until the
  final run (Phase E). That is expected; the final run regenerates everything.

**A4. Add this roadmap** — Mahdi
- [x] `ROADMAP.md` in its own small pull request (8 December 2026; brought forward while WP9 waits).
- [ ] From then on: every pull request ticks its task here; every new task is added here before work starts.

**A5. Housekeeping** — Mahdi; the budget check needs the repository owner (Mohammad), or an organization owner after E1
- [x] Delete the merged branches on GitHub (Mahdi, 8 December 2026).
- [x] GitHub Actions: the checks of #21 ran in the organization on 10 December 2026.

### Phase B: decisions before more code (both authors)

**Agreed by both authors on 8 December 2026 (B1–B6, as recommended).** The supervisor accepts new features such
as the script checks, provided the paper's main claim and novelty stay its central idea: LeakDeflator measures
how much leakage inflated a score and attributes that inflation to each leak, from files alone, through a no-code
desktop window. No separate note to him is needed.

- [x] **B1. Feature freeze after WP9.** *Agreed:* no new detectors or script rules until the paper is
  submitted; only fixes, documents and paper inputs. *Why:* the paper needs stable code, and every change before
  the final run must be measured again. *Relaxed by B9 (10 December 2026).*
- [x] **B2. The three new leaks in the paper.** *Agreed:* report them in their own LeakBench table (the
  `new_leaks` configuration, judged seeds, all ten datasets in the final run), and add them to the tool
  comparison in WP4c so the other tools' rates appear beside LeakDeflator's. *Alternative:* fold them into the
  main LeakBench configuration (one table, but a different benchmark from the one already described).
- [x] **B3. How far to take the script checks.** *Agreed:* keep them as they are and claim modestly, as
  Mohammad's report proposes (coverage of 16 leak types, no setup, joined with the data audit, the effect of
  three leak types measured; not better than Yang et al.'s data-flow analysis). No new rounds of fixes, and no
  labelled notebook set before submission. *Alternative:* label about 200 notebooks from Yang et al.'s corpus
  (about 100 each, half held back): stronger evidence, several days of work.
- [x] **B4. `LabelEncoder`, `OrdinalEncoder`, `OneHotEncoder` fitted before the split as "possible".**
  *Agreed:* yes. They learn which categories exist, not anything about the target; the leak is real only
  in rare cases (a category seen only in test rows).
- [x] **B5. The script's score measurement runs automatically inside `quantify`.** *Agreed:* keep it
  automatic, because the end user should not need to ask for it, but show it in its own block, never mixed into
  the Shapley shares, and state its time cost in the window's progress line.
- [x] **B6. Which results are committed.** *Agreed:* `results/paper/`, `results/new_leaks/`,
  `results/script_checks/` and (WP9, W3) `results/detection/`, each regenerated by the final run; since WP10b
  also `results/lodo/`, `results/detection_linear/`, `results/runtime/` and `results/review/`; every other
  results folder is ignored by Git.
- [x] **B8. Which LeakBench seeds the paper reports** (WP9, W2, 8 December 2026). *Agreed:* WP9's rules were set
  on seeds 0 to 9, so the paper's main LeakBench table uses the held-back seeds 200 to 209 (the `detection`
  configuration), with seeds 0 to 9 beside it, labelled as development.
- [x] **B7. The supervisor** accepts the script checks and other additions as long as the main claim and novelty
  stay central (8 December 2026); no note needed.
- [x] **B9. The supervisor's review comes first** (10 December 2026). Dr. Kadry reviewed *Report Draft 1*
  ("strong idea; moderate revision"). *Agreed:* the feature freeze is no longer a rigid block; work that answers
  his comments may change what is needed, kept focused on those comments. WP10 does it in the recommended order:
  evidence and documents first, the tool's defaults unchanged (decisions W1–W4 of *WP10 plan v1*, as
  recommended).
- [x] **B10. The script check is reopened** (13 December 2026, Mohammad; approved by Mahdi on 13 December,
  together with decisions G1 to G5 and WP12; WP13 and WP14 seen by him on 14 December 2026). B3 kept the
  script check as it was. Research on 13 December (*Script check: research and improvement plan*) found a
  public tool, LeakVerity (`github.com/Israt76/leakverity-ai`, first commit 20 November 2026), that runs a
  notebook, repairs its leaks and splits the score change with Shapley values, and showed where the reader
  loses to the other script tools. WP11 answers both without any LLM. Decisions G1 to G5 of *WP11 plan v1*
  are listed in its pull requests.

### Phase C: describe what is built (WP6c) — Mahdi

*Depends on:* A3 and the decisions in B. *Done when:* every user-facing document and paper table matches `main`.
- [x] The new desktop window (Mohammad, #21, 10 December 2026), with the user guide and the screenshots.
- [x] Window fixes from the UI/UX review of 10 December 2026 — Mohammad: the seven high items (#25, *plan
  v1*), the 14 medium items (#27, *plan v2*; one optional `progress`/`cancel` pair on `Audit.detect`) and the
  nine low items (branch `window-review-low`, *plan v3*), with the user guide and the screenshots. No number
  changes. #25 and #27 were merged before the other author had reviewed them; their decisions (D1–D4, E1–E4)
  and those of the low items (F1–F3) are listed in the pull requests for Mahdi to confirm or reverse.
  *Confirmed by Mahdi on 12 December 2026: every decision is kept.*
- [x] Windows text size at 150% display scaling (U26; WP6c, this pull request): drawn at scale 1.5 on a 1920x1080
  screen. Nothing was cut off or overlapping, but the text in the boxes and drop-downs stayed at 100%: the Sun
  Valley theme sets its fonts in pixels, which Windows does not enlarge. They now take the window's scale. The
  look on a real Windows laptop is part of Mahdi's PC test (*WP6c plan v2*, section 4).
- [x] User guide (`docs/README.md`; WP6c): the three new leaks in "What each leak means" and why their columns
  are confirmed by the user; a section on the script check (what is read, "found" and "possible", reported not
  fixed); the limits rewritten from the final run.
- [x] Screenshots (WP6c): retaken on 12 December 2026; identical to those of #29 apart from a button's focus
  ring, so they are kept. The architecture diagram (and F1 of the paper assets) shows all ten checks, the
  script input and the script check; the report's own Figure 1 (TikZ) already did.
- [x] Taxonomy table (`benchmarks/compare/taxonomy.py`): LeakDeflator's cells for the code-level and new leaks
  (E2, #33).
- [x] Paper assets: tables T4 (new leaks) and T5 (script check) (E2, #33).
- [x] README, examples and `benchmarks/README.md` checked against `main` (WP6c): every command and script path
  exists; the README shows how to install from GitHub until the release.
- [ ] Mahdi's test on his PC, Windows, including 150% scaling (*WP6c plan v2*, section 4).

### Phase D: paper inputs

- [x] **D1. Manuscript skeleton** (step 6.7) — Mahdi. Done 8 December 2026, in the planning folder (`_paper/`);
  its structure follows *Report structure v2* from now on. SoftwareX *Original Software Publication* template
  (LaTeX), code metadata table, section headings pointing to the generated tables and figures; outside the
  repository until acceptance. *Depends on:* nothing; can run beside C.
- [x] **D2. WP4c: two more tools** — done in WP10c (11 December 2026, see below). leakr and BORG run on the 322
  comparison cases. The strict proxy rule for every tool (record which column each tool flags) moves to the final
  run (E2), where all seven tools run again; leakr and BORG flagged no planted proxy, so for them the strict and
  lenient counts are the same (0 of 108). The three new leaks (B2) are not in the comparison.
- [?] **D3. A second published case** — to decide. A published notebook where a leak clearly inflates the
  reported score, ideally one where the script check and the data audit both fire. *Depends on:* D2.

### Phase W: the supervisor's review (WP10) — Mahdi

Plan: *WP10 plan v1* (approved 10 December 2026). The text-only points of the review are applied at E4, to the
final numbers (*Report draft 1 review v2*).
- [x] **WP10a. Housekeeping** (#22): the new address everywhere and the old one no longer allowed by the name
  test; macOS in CI; the user guide explains how the near-copy and hidden-group checks decide.
- [x] **WP10b. Evidence** (#26; *WP10b plan v1*, decisions P1 to P3): the random-removal control
  and the clean split spread (A1); leave-one-dataset-out choice of the two tuned thresholds (A2); LeakBench with
  the linear model (A3); grouped cross-validation on the Parkinson's example (A4, B14); run times (A5); the false
  alarms on clean cases (B12). All tables in `results/review/review_tables.md`. Also the likely fix for the
  macOS window hang (Tk kept busy by pending theme work).
- [x] **macOS check** (#31): the full macOS runs on `main` after #26 (10 December 2026) and after #30
  (11 December 2026) passed, so
  the macOS check blocks a merge again, and the paper can name macOS as tested (C7).
- [x] **WP10c. Comparison** (#32; *WP10c plan v3*, decisions D1 to D5): leakr 0.1.0 and BORG 0.3.1
  run on the 322 comparison cases and added to the committed results, the other tools' rows unchanged byte for
  byte, and every case checked identical to the original run's; `benchmarks/compare/PROTOCOL.md` says how the
  cases are built, how each of the seven tools is run and what counts as found (A6, A7). leakr's `leakr_audit()`
  runs no detector in 0.1.0, so its two working detectors are run as its README shows. Results: exact copies
  leakr 37%, BORG 56% (both compare whole rows, so they miss copies whose group or time column differs, and
  leakr also misses copies in data with a text column); known groups BORG 100%;
  time leaks both 100%; near copies, hidden groups, proxies and oversampling 0% for both; no false alarm on
  clean data for either.

### Phase S: the script check, second version (WP11) — Mohammad

Plan: *WP11 plan v1* (13 December 2026). Deterministic and offline; no LLM. The reader changes after the final
run (E2), so table T5 keeps the final run's reader until Mahdi decides (G1).
- [x] **Ticket 1. A third outside set** (#35): the 19 notebooks of `github.com/tahh1/LeakageRepairPackage`,
  rules in `benchmarks/results/script_checks/third_set_rules.md`, fixed before the reader changes. 3 of the 19
  are among the 99 and are left out. The reader before WP11: preprocessing 10 of 13 found (12 with
  "possible"), overlap 3 of 5.
- [x] **Ticket 2. Splits written by hand** (#36): masks and their negation, opposite comparisons, a column
  that names the part, permutations, `train_test_split` on row numbers, `np.split`; parts loaded from a file
  take the role their names state. S9 is "possible" when two parts are picked by unrelated filters (G3).
  Development result on the 99 notebooks: overlap false alarms 1 of 91 (6 before), preprocessing 13 of 20
  (12 before); the five false alarms that went were parts loaded from files, not masks.
- [x] **Ticket 3. Classes** (#37): fields, `__init__`, methods, parent classes of the script. No change on the
  99 notebooks, which hardly use classes; before this, code in a class got no finding at all.
- [x] **Ticket 4. Test rows used more than once** (#38): S11 is found when test scores of several models are
  compared or gathered, or when `validation_data` is the test rows inside a loop over settings. Narrower than
  *plan v1*: its two other conditions (the same kind of model tried twice; `validation_data` with no other
  held-out rows) would call "found" what the code does not show, so they stay "possible" (G4). Development
  result on the 99: 9 of 32 found with 2 false alarms (8 and 2 before); the wider rule gave 16 of 32 with 5.
- [x] **Ticket 5. Preprocessing fingerprint in the data** (#39, `core/fingerprint.py`): columns standardized
  over all rows and not over the training rows alone, or scaled to 0–1 with an end reached by test rows only;
  at least two columns. Kept apart from the checks (`Audit.fingerprint`), so `findings`, the game and every
  committed result are unchanged (G2). Not yet shown in a panel of its own in the window.
- [x] **Ticket 6. Rebuild, don't run** (#40, `script/protocol.py`): the S1 to S3 effect is measured with the
  script's own step and model when they can be rebuilt from an allow-list with written-out settings; otherwise
  the tool's own, with the reason. The user's step runs on the tool's prepared columns (imputed, scaled,
  one-hot), not on the raw ones. Not done: pipelines rebuilt as a whole, the user's own split and metric, and
  the comparison of the rebuilt score with a reported one (*plan v1*, step 4).
- [x] **Ticket 7. Results and documents** (#41): the comparison with the six script tools again
  (`results/script_checks/after_wp11/`, development) and the "after" run of the third set. **Judged: no notebook
  of the third set changes** (10 of 13 and 3 of 5, before and after). Development, 99 notebooks: overlap false
  alarms 1 of 91 (6), preprocessing 13 of 20 (12), multi-test 9 of 32 (8).
- [x] **WP12** (#42, 13 December 2026): the replay check and four more reader gaps;
  `benchmarks/results/script_checks/wp12_notes.md`. Rebuilt replay off by 0.008 AUC from scripts run for real
  (stand-in 0.040) since #43, where the script's step runs on the raw columns. Development result on the 99: preprocessing 17 of 20 with 5 false alarms (Yang et al.
  15 and 0), overlap 5 of 8, multi-test 10 of 32. Third set unchanged (10 of 13, 3 of 5).
- [x] **WP13, task A** (#44, 13 December 2026): the overlap and multi-test misses on the 99 were read one by
  one. The reader now follows every `return` of a helper (before, the first one ended it), reads
  `fit_sample`, and counts a score written by hand. Development result on the 99: overlap 6 of 8 (5),
  multi-test 10 of 32 found and 22 of 32 found or possible (20), false alarms unchanged. The multi-test
  notebooks still silent are PyTorch loops or cases the narrow meaning of the rule (G4) leaves out.
  Yang et al.'s 38 test files: 23 of 27 (24). One expected leak sits in a branch the notebook's only call
  turns off (`standardize=False`), and the reader now follows the call (`wp13_notes.md`).
- [x] **WP13, task B** (#45, 13 December 2026): a pipeline the script scores is rebuilt with all its steps and
  used as the model of the replay; of a search, the model it goes over. Replay check, three new pairs with a
  pipeline or a search: off by 0.000 AUC from the scripts run for real (0.022 with the last step alone).
  The third outside set was run one last time before its notebooks are opened for task C: unchanged, 10 of
  13 and 3 of 5 (`third_set/after_wp13_*`). **From here on the third set is development material.**
- [x] **WP13, task C** (#46, 14 December 2026): the 19 notebooks of `LeakageRepairPackage` run both ways
  (`benchmarks/run_real_notebooks.py`, `results/script_checks/wp13_notes.md`). 8 of 19 run on today's
  libraries. In the 7 that share a score with an accepted repair, the leak was worth 0.008 accuracy once and
  0.002 or less otherwise. The audit's replay of the one notebook it can measure agrees with the real run
  (both about zero).
- [ ] **Could follow:** the same runs with the library versions the Dockerfiles pin (needs Docker), which
  would bring back up to eight more notebooks.
- [x] **WP14, tasks 1 to 3** (#47, 14 December 2026; plan: *WP14 plan v1*). Seen by Mahdi on 14 December 2026.
  - The third set's misses were read now that the set is open: `np.c_[...]` lost the table, an empty frame
    filled column by column lost what it learned. Development result on the third set: overlap 4 of 5 (3),
    preprocessing 13 of 13 at found or possible (12), 10 of 13 at found.
  - The five preprocessing false alarms on the 99 were read. Two were ours and are fixed (an encoder inside a
    `ColumnTransformer` is "possible" like a bare encoder; `X.loc[:, columns]` is not a part of the table). In
    the other three the code shows the step before the split and the label says none.
  - PyTorch is read: datasets, loaders, `model(batch)`, `loss.backward()`, scores written by hand. Keras
    folders, generators and `train_on_batch`.
  - Development result on the 99, found level: preprocessing 18 of 20 with 3 false alarms (17, 5), overlap 6
    of 8 with none (6, 1), multi-test 11 of 32 with 3 (10, 2); multi-test at found or possible 25 of 32 (22).
  - **Every found-level false alarm left on the 99 (six notebooks) is a disagreement with the label that a
    second reader has to settle**: `results/script_checks/label_review/` has the lines and a blind sheet.
    Until the sheet is filled, the counts above stand against the labels as they are.
- [x] **WP14, tasks 4 to 7** (#48, 14 December 2026). Seen by Mahdi on 14 December 2026. Notes: `wp14_notes.md`.
  - Choosing on the test set (S11) is measured with the script's own candidates (optimism bootstrap): +0.031
    against a real +0.042 over 30 runs, on the low side.
  - `ColumnTransformer` rebuilt; the training rows given in the script's order. Replay check: preprocessing
    leaks off by 0.000 over 100 real runs, the leak named in 130 of 130.
  - LeakVerity on the same scripts: exact on the script's own split (it runs the code), its headline off by
    0.028, no number for grid searches and `ColumnTransformer`.
- [x] **LeakVerity on real notebooks** (#51, 14 December 2026): the seven real notebooks that run today.
  LeakVerity found four leaks and gave no number (its repairs failed); LeakDeflator named seven and measured
  one. `results/script_checks/leakverity_real/notes.md`.
- [ ] **The fourth set** (`results/script_checks/fourth_set/`): 30 fresh notebooks, the reader frozen and run
  once. Labels committed on 14 December 2026: drafted by Claude without the frozen output, confirmed by Mahdi
  (how, and the rules R1 to R4, in the set's `README.md`). Scored on 14 December 2026 (`results.md`): found
  preprocessing 8 of 10 (1 false alarm of 20), overlap 3 of 4 (0 of 26), test set used to choose 2 of 5 (3 of 5
  with "possible"; 3 false alarms of 25). #53's candidate reader, scored apart: 3 of 5 with 7 false alarms; its
  merge waits for Mahdi's decision on G4. Later: a second, independent reader chosen with Dr. Kadry labels the
  same notebooks blind. The FSE 2026 request is drafted and waits to be sent.
- [ ] **Ticket 8. Code leaks as players of the Shapley game** — kept for version 0.2 (Mahdi, 14 December 2026). It
  changes a fixed decision (script findings take no share of the inflation). Evaluated in WP12: it moves no
  benchmark, and needs the replay within 0.01 on every pair first.
- **Related work the paper must add** (E4): LeakVerity; waldean's repair loop (runs the original and the
  repaired notebook); Draoui, Mkaouer and Newman (FSE 2026, slicing with LLM prompts, 568 labelled pairs);
  Roth (2026, *Which Leakage Types Matter?*: scaler leakage moves AUC by 0.005 or less, test-set peeking by
  about 0.04).

### Phase E: move, final run, release, paper

- [x] **E1. R.6: move the repository** — done 10 December 2026. Mohammad transferred the repository to the
  organization `leakdeflator` and renamed it `leakdeflator`; branches, history and pull requests came across
  (checked against the old address, which now redirects). WP10a updated the address in `pyproject.toml`,
  `CITATION.cff`, `README.md`, `docs/README.md` and this file, and removed the old-address exception from
  `tests/test_name.py`. Each author runs once:
  `git remote set-url origin https://github.com/leakdeflator/leakdeflator.git`.
- [x] **E2. Final paper run** (#33; *E2 plan v2*, decisions G1 to G4) — run on 12 December 2026
  in the assistant's workspace, about 8 hours on 2 cores. Stage 1 (LeakBench `detection`, `detection_linear`,
  `paper`, `new_leaks` on all ten datasets, leave one dataset out, run times) from `0f5c950`; stage 2 (the
  7-tool comparison, the script comparison, oversampling robustness, false alarms, grouped CV, both examples,
  the review and paper tables) from `b07eb91`; `src/` and `benchmarks/leakbench/` are the same at both.
  - **F1, strict proxy rule:** each data tool's adapter records the columns it flags; strict counts beside the
    lenient ones (T2). Target proxies, lenient and strict: LeakDeflator 81% and 79%, Deepchecks 63% and 42%,
    bioLeak 81% and 8%, leakr and BORG 0%.
  - **LeakDeflator gets the script** on the 28 script cases (decided 12 December 2026, mapping fixed before the
    run): it now finds all 9 preprocessing, selection and test-reuse leaks (0 of 9 without the script).
  - **F2, tables:** T3 and the figures from the judged run; T4 (new leaks) and T5 (script check) added.
  - **F5, against the committed results:** the judged run, `detection_linear`, leave one dataset out and the
    script comparison are identical; `new_leaks` is identical on the four built-in datasets; the `paper` run and
    LeakDeflator's comparison rows changed only where the code had changed since they were made. Table in
    `benchmarks/README.md` ("The final run").
  - **Found during the run:** Yang et al.'s analysis and LeakageDetector read a script's imports with the
    `python` on PATH; without imbalanced-learn there, both missed the oversampling scripts. Both now run with
    their own Python first on PATH (`b07eb91`), which restores the 5 December result. Deepchecks' predictive power
    score is not seeded: two runs of the same code differ on 39 of 322 cases, its rates by up to 3 points.
- [ ] **E2b. Main bugs from Mahdi's PC test** — Mahdi (*Main bugs plan v3*, decisions J1 to J4 approved
  14 December 2026). Two crashes fixed in #52. M3 to M6 in their own pull request: a whole-number target with
  more than 10 values one apart is a number, and the user can choose (`task=`, `--task`, Advanced options); a
  missing score says why and what to try; a fix that takes away more than half of the test rows is pointed
  out; "the smallest class"; pandas 4 casts in the benchmark tables; M6, ROC AUC for more than two classes
  scored for every resample at once (the planted Wine case went from about 5 minutes to seconds, same numbers).
  No number of the paper changes. Next, M1
  and M2 (a guessed hidden ID must repeat, and must not stand in for the target), then the rerun of everything
  a data check feeds (J3).
- [x] **E2c. A demo with planted leaks** — Mohammad (#57, 15 December 2026; the folder renamed to `hospital_visits`
  in #58). A third example, `examples/hospital_visits`: made-up hospital visits with three leaks planted on
  purpose (group leakage, 90 copied visits, a target proxy) and a training script with two code leaks, the
  truth measured from leak-free twins, and `run_demo.py` printing it next to the audit. No code under `src/` changes, and no number
  of the paper. Merged before Mahdi's review; he looks at it after the fact.
- [x] **E3a. Release candidate v0.1.0rc1** — Mahdi (16 December 2026; *First release plan v2*). Version
  `0.1.0rc1` in `pyproject.toml`, `__init__.py` and `CITATION.cff` (with `date-released`); the three authors,
  their emails and affiliation in both files (ORCIDs later); CHANGELOG release section; README and user guide
  install the tag; tag `v0.1.0rc1` and a GitHub release marked pre-release. No PyPI, no Zenodo: those come
  with 0.1.0. Also in it: leftover Tk objects collected after every window test, on the main thread, for the
  Windows CI failures seen since the tests run in parallel. Report Draft 3 describes this version.
- [ ] **E3. Release v0.1.0** — Mahdi. ORCIDs in `pyproject.toml` and `CITATION.cff`; final related-work check in
  the week before submission; version `0.1.0` in both files (with `date-released`), CHANGELOG release section;
  Zenodo connected **before** the tag; tag `v0.1.0` and GitHub release; DOI in `README.md` and `CITATION.cff`;
  PyPI upload by an author with their own account. *Depends on:* E1, E2 (M1, M2 and J3 included).
- [ ] **E4. Paper text and submission** — Mahdi. Written from the final numbers with every limit listed below;
  SoftwareX: a short paper (3,000-word limit) and the open-source code (GitHub only in the code metadata
  table). *Depends on:* E2, E3.

---

## How we work

1. **Plan first.** Every work package starts with a plan file (template below). No code before Mahdi
   agrees. Changes go into a new version of the plan.
2. **One owner per task until the first release.** Until version 0.1.0 is published, every task belongs to one
   author, named next to it; the authors do not work on the same task together. Shared tasks and reviewing each
   other's work start after the release (Mahdi, 14 December 2026).
3. **When something unplanned comes up**, pause and ask Mahdi with a recommendation, then continue from the
   same point. Every decision is written back into the plan.
4. **Tests first.** Write a step's tests, see them fail, then implement. After each step the full suite passes.
5. **Rules set on some data are judged on other data.** Thresholds are tuned on development seeds or files and
   reported from held-back ones; a set used to tune becomes development material.
6. **Git flow, one branch at a time per author:** branch from an up-to-date `main`; commits; push; pull request
   with **a written review before merging**; **16 green checks**; merge with
   **"Create a merge commit"** and a short extended description; delete the branch; then on each computer
   `git switch main && git pull && git branch -d <branch> && git fetch --prune`. **Never force-push `main`;
   never rewrite published history.**
7. **Test locally on 5 setups before every push:** Python 3.10 with the oldest supported libraries (numpy 1.24,
   pandas 2.0, scikit-learn 1.3, scipy 1.10, matplotlib 3.7), Python 3.10 with the newest, 3.11, 3.13 and 3.14.
   Write in the pull request which setups ran.
8. **Long runs are announced first** (over about 5 minutes), with a time estimate based on the largest case and
   a faster option.
9. **Main project first.** During a work package, fix only what blocks or breaks it; write improvements down
   here for later.
10. **Accuracy and honesty.** Fix rules before seeing results, never tune on the numbers that are reported, and
   report limits and negative results plainly.
11. **Commits** have an imperative title in plain English (about 70 characters), a blank line and a short
    paragraph on what changed and why. The author is the person who pushes. Commits and pull requests carry
    **no AI co-author line, session link or "Generated with" footer**; AI assistance is disclosed in the paper.
12. **Every pull request** adds a `CHANGELOG.md` entry under `[Unreleased]` (`### Added`, `### Changed` or
    `### Fixed`, plain English for users) and pastes its test results into the description.
13. **Stop and ask** when a test fails for a reason not understood, a change would alter the public API beyond
    the plan, anything touches Git history, or a step needs the supervisor.
14. **Planning files** (outside the repository) have versioned names: a new file starts at v1, a changed file is
    saved as the next version, an older version is never overwritten. A plan has: status; purpose; what exists
    today; design; steps with commit titles and tests; acceptance checks; time estimates; decisions with a
    recommended option and trade-offs; risks; out of scope; what is needed from the authors.
15. **Reviews** (decided 8 December 2026): Mohammad has no time to review, so a pull request is merged when
    Mahdi's assistant has reviewed it in writing (the review is pasted into the description or kept in the
    planning folder), the tests pass on the 5 local setups and the 16 CI checks are green. Mohammad may review
    any pull request after the fact.
16. **Delivery by an AI assistant:** the assistant works on its own copy of the repository and makes
    `git format-patch` files and a short command list, checked to give the same tree under `core.autocrlf` true
    and false; the author applies them with `git am --3way`, checks the tree hash and pushes. An author may also
    commit directly.

**Pull request description:**

```
## <work package>: <one-line title>
Implements <work package> of <plan file and version> (steps …; approved <date>).
### What changed
### Results            (if the work produces numbers)
### Checks
| Check | Result |
| --- | --- |
| Full tests, Python 3.10 oldest pins, GUI required | N passed, coverage X% |
| … one row per local setup … | |
```

**For AI assistants:** read this file and the plan of the current work package before acting; follow the rules
above exactly; when something here is unclear or out of date, ask your author. Never enter passwords or tokens,
and never push, merge or publish anything unless your author asks.

---

## Setting up and running

```bash
git clone https://github.com/leakdeflator/leakdeflator.git
cd leakdeflator
pip install -e ".[dev,gui]"             # Python 3.10 or newer
REQUIRE_GUI_TESTS=1 pytest --cov=src/leakdeflator/core --cov-fail-under=70 -q -rs   # Linux without a screen: xvfb-run -a first
leakdeflator-gui                        # the desktop window the end user sees
python examples/parkinsons/run_audit.py # a full audit on a real dataset
python -m leakdeflator.script train.py  # the script check alone
python benchmarks/run_leakbench.py --config quick      # about 30 seconds, synthetic data only
python benchmarks/paper_assets.py       # every paper table and figure from the committed results
```

**The 5 local test setups** (with [uv](https://docs.astral.sh/uv/); `only-managed` gives a Python with Tk on
Linux):

```bash
uv venv --python 3.10 --python-preference only-managed py310-oldest
uv pip install --python py310-oldest -e ".[dev,gui]" "numpy==1.24.*" "pandas==2.0.*" "scikit-learn==1.3.*" "scipy==1.10.*" "matplotlib==3.7.*"
uv venv --python 3.10 --python-preference only-managed py310-new && uv pip install --python py310-new -e ".[dev,gui]"
# the same for 3.11, 3.13 and 3.14; then in each: REQUIRE_GUI_TESTS=1 python -m pytest --cov=src/leakdeflator/core --cov-fail-under=70 -q -rs
```

On a 2-core machine, run the setups one after another with `OMP_NUM_THREADS=1`: two suites at once run more than
5 times slower.

- **LeakBench data:** the six UCI data files (CC BY 4.0, never committed) in the folder named by `LEAKBENCH_DATA`;
  their SHA-256 values are in `benchmarks/leakbench/datasets.py`.
- **Tool comparison:** `benchmarks/compare/setup/README.md`; environment variables `LEAKBENCH_DEEPCHECKS_PYTHON`,
  `LEAKBENCH_YANG_DIR`, `LEAKBENCH_YANG_PYTHON`, `LEAKBENCH_SOUFFLE`, `LEAKBENCH_LEAKAGEDETECTOR`,
  `LEAKBENCH_RSCRIPT`. **Script-tool comparison:** `benchmarks/run_script_compare.py` and
  `benchmarks/compare/setup/script_tools.sh`.
- **CI** (`.github/workflows/tests.yml`): Ubuntu and Windows × 3.10, 3.12, 3.14, macOS × 3.12, and a quick
  LeakBench run that checks `results/paper` is untouched: 16 checks (each job runs on push and on the pull request). Never fix a failing check by loosening a test without both
  authors' agreement.

---

## Decisions that stay fixed

Changing any of these needs Mahdi's agreement (and the supervisor where it changes the paper's claim).

- **The paper's central claim:** LeakDeflator measures how much leakage inflated a reported score and attributes
  that inflation to each leak, with intervals, from files alone, through a no-code desktop window. Every
  addition (such as the script checks) supports this claim and is never presented as the main contribution.
- **Feature freeze** (B1), relaxed by B9: work that answers the supervisor's review may change what it needs;
  other new detectors or script rules wait until after submission.

- **Shapley game:** each detected data leak is a player; a coalition's value is the score drop after its fixes.
  Exact computation, pairwise interactions; the values always add up to the total inflation.
- **Script findings** are reported, not fixed, and take no share of the inflation; the measured effect of S1–S3
  is a separate number, computed automatically and shown in its own block (B5). Encoders that only learn the
  categories (`LabelEncoder`, `OrdinalEncoder`, `OneHotEncoder`) fitted before the split are "possible" (B4).
- **Committed results** (B6): `results/paper/`, `results/new_leaks/`, `results/script_checks/` and
  `results/detection/`, each
  regenerated by the final run; every other results folder is ignored by Git.
- **Intervals:** the main interval is pooled (one split plus split-to-split variation over 5 seed repeats,
  percentile); the single-split interval (BCa) is shown beside it; a number based on fewer than 10 independent
  units gets a percentile interval and a note.
- **Oversampling fix:** remove every detected synthetic row and re-apply oversampling to the training rows only.
- **Column checks ask first:** target proxies, ID columns and missingness proxies are dropped only when the user
  confirms them; a target encoding computed with the test rows is rebuilt from training rows without asking.
- **Preprocessing** fitted on all the data is a sensitivity analysis, outside the Shapley game.
- **Estimands are named in every result:** own work, reviewer-filter, reviewer-surrogate.

---

## Results so far and known limits

Details: `benchmarks/results/paper/`, `benchmarks/results/new_leaks/`, `benchmarks/results/script_checks/`,
and for the supervisor's review `benchmarks/results/review/review_tables.md`.

- **The supervisor's review (WP10b):** removing the duplicate rows moves the score beyond what removing as many
  random rows does in 83% (exact) and 80% (near copies) of audits; the leave-one-dataset-out rule keeps the
  shipped thresholds in every fold (10 of 10, and 5 of 5 for the proxy rule); with a linear model for audit and
  truth, coverage is 99.5% when every leak is found and 91.7% over all runs (boosting: 97.2% and 89.4%), while
  the true inflation itself differs between the two models (Spearman 0.65); grouped cross-validation over all 42
  patients gives the Parkinson's corrected R² -0.498 (-1.159 to -0.058), RMSE 9.9 UPDRS points against 0.54 as
  reported; of the 6 clean cases with an alarm, 5 are possible proxies left for review (inflation 0.000) and
  one is a single near copy (+0.019); an audit with
  six leaks found (64 combinations, 16 model fits per split) took about 3 minutes in one process with the
  defaults, and one with three or fewer under 20 seconds.

- **LeakBench, judged** (WP9 rules, held-back seeds 200–209, 1,040 audits, 10 datasets): every planted exact or
  near duplicate, group leak and temporal leak found; oversampling 81%, target proxies 78%, hidden groups 50%.
  When every planted leak is found, the median error of the estimated inflation is 0.002 and the 95% interval
  contains the truth in 97.2% of runs (89.4% over all runs with a planted leak). Development (seeds 0–9, run
  again with the WP9 rules in E2): proxies 79%, oversampling 86%, coverage 96.2%.
- **New leaks** (judged run, seeds 100–109, all ten datasets, 1,400 audits, E2): strong leaks found ID 67% (with
  duplicates the proxy check flags the ID column instead), missingness 90% (Appliances missed), target encoding
  100%; weak leaks 77%, 55% and 100%; no genuine column flagged; 5 of 100 encoding controls flagged as possible
  proxies (Wine), none by the encoding check.
- **Comparison** (322 cases, 7 tools, E2): among the data tools, LeakDeflator finds the most leak types with
  the fewest false alarms on clean data besides leakr and BORG (which find far fewer leaks), and only it builds
  the corrected evaluation itself and splits the inflation between leaks; with the script it also finds the
  code-level leaks the code tools find.
- **Script checks** (99 notebooks labelled by Yang et al.; development material since the quick wins):
  preprocessing leaks 12 of 20, overlap 5 of 8, multi-test 8 of 32, against Yang et al.'s 15, 7 and 18; level
  with the other syntax-based tools.
  After WP11 (development): 13 of 20, 5 of 8 with 1 false alarm of 91 (6 before), 9 of 32. On the third outside
  set, fixed before WP11 (16 notebooks), nothing changed: 10 of 13 and 3 of 5 before and after.
- **Limits the paper must state:** LeakBench is the authors' own benchmark; near copies with noise of 2% of a
  feature's spread or more are mostly missed in tightly packed data (Abalone 6%, Bike 17% found); some groups are small; mapping each
  tool's output to a leak type uses rules fixed before the run, two of them lenient; every tool ran with default
  settings, and Deepchecks' counts move by a few points between runs (its PPS is not seeded); oversampling in
  0/1 data is not assessed; the script check follows one file only, not
  deep-learning loaders or R, and its score measurement is validated on six made-up pairs of scripts only (exact
  for five; right on average for a random forest);
  two datasets have a negative clean R²; the truth uses LeakDeflator's own reference model; the window draws
  its own controls, which screen readers cannot read (`report.html` and the command line carry every result).

---

## Repository layout

```
src/leakdeflator/   core/ (audit, detectors, game, evaluate, uncertainty, sensitivity, ...), io/ (loaders,
                    report, repro), script/ (reader, flow, rules, link), gui/ (desktop window), cli.py
benchmarks/         leakbench/ and run_leakbench.py, compare/ and run_compare.py, run_script_compare.py,
                    oversampling_robustness.py, paper_assets.py, results/ (paper/, new_leaks/, script_checks/)
docs/               the user guide, screenshots, architecture diagram
examples/           parkinsons/ (own work), ml_for_beginners/ (a review)
tests/              the test suite
ROADMAP.md          this file
```
