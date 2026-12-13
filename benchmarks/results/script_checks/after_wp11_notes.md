# After WP11: the reader's second version (13 December 2026)

WP11 changed the reader of the script check in three places: splits written by hand and parts loaded from
files (#36), classes (#37), and scores that are followed after they are computed (#38). The comparison was run
again with the six other tools at the versions of 6 December, from the reader as it is after #40. Files:
`after_wp11/`. The third outside set was run once more, as its rules say: `third_set/after_*`.

## The judged result: nothing moved

The third set was fixed before the first change (`third_set_rules.md`). On its 16 notebooks the reader after
WP11 gives the same answer as before, notebook by notebook:

| Level | Preprocessing: hits | false alarms | Overlap: hits | false alarms |
| --- | --- | --- | --- | --- |
| Found, before and after | 10 of 13 | 1 of 3 | 3 of 5 | 0 of 11 |
| Found or possible, before and after | 12 of 13 | 1 of 3 | 3 of 5 | 0 of 11 |

So there is no evidence on fresh notebooks that WP11 finds more leaks. The set is small (16 notebooks, 13 and
5 leaky), has no multi-test labels and cannot measure false alarms, which is where the development numbers
moved most. One departure from the rules: the changed reader was also run on this set once after #36, with the
same counts; nothing was decided from that run.

## The development results

On the 99 notebooks of Yang et al., which have been development material since 6 December (found level):

| Reader | Preprocessing | false alarms | Overlap | false alarms | Multi-test | false alarms |
| --- | --- | --- | --- | --- | --- | --- |
| final run (12 December) | 12 of 20 | 6 of 79 | 5 of 8 | 6 of 91 | 8 of 32 | 2 of 67 |
| after WP11 | 13 of 20 | 6 of 79 | 5 of 8 | 1 of 91 | 9 of 32 | 2 of 67 |
| waldean 0.6.0 | 14 of 20 | 4 of 79 | 5 of 8 | 13 of 91 | 0 of 32 | 0 of 67 |
| Yang et al., their own run | 15 of 20 | 0 of 79 | 7 of 8 | 0 of 91 | 18 of 32 | 1 of 67 |

With "possible" counted, multi-test is 19 of 32 with 7 false alarms of 67 (16 and 6 before).

Unchanged: the 96 development scripts (58 of 58 certain leaks named, 0 of 34 clean ones flagged at "found"),
the 26 scripts of the paper's comparison (11 of 11, 0 of 13) and Yang et al.'s 38 test files (24 of 27 and 4
of 4, no false alarm).

## Reading it

- The one clear gain is on false alarms for overlap leaks: 1 of 91 instead of 6. Five notebooks loaded their
  training and test parts from separate files; the reader took each part for all rows and reported a model
  "scored on rows it was trained on". This was found by reading those five notebooks, so it is a development
  result by construction.
- Splits written by hand (masks, permutations) and classes are covered by tests now, but no notebook of the 99
  or of the third set turned on them.
- On multi-test leaks the reader stays far behind Yang et al. (9 against 18). A wider rule was built and not
  merged: it reached 16 of 32 with 5 false alarms by calling "found" two things the code does not show (the
  same kind of model tried twice; a network watched on the test rows with no callback). Most of the remaining
  gap is a difference of definition: their analysis counts test rows scored more than once, whether or not
  anything is chosen.
- Yang et al.'s data-flow analysis is still ahead on every kind. Nothing here supports a claim that the script
  check beats it, or the LLM-based detector of Draoui, Mkaouer and Newman (FSE 2026), which was not run.

Table T5 of the paper still describes the reader of the final run (decision G1).
