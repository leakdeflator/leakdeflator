# The frozen run (14 December 2026)

- Reader: `main` at `7ac3999fb36c954458024fa70d0b22e738df1797` (the merge of #48). Nothing under
  `src/leakdeflator/script/` changes until `labels.csv` is committed.
- Run once, with `python benchmarks/draw_fourth_set.py run`, on the 30 notebooks of `manifest.csv`.
- Output: `frozen_output.csv`, sha256 `c7bebd37d7503d43c17bb04885e9a05a4e33e1740259f2e609148dd4c8d75d91`.
  Anyone can check that the file was not changed afterwards with `sha256sum frozen_output.csv`.
- The labeller does not open `frozen_output.csv` until the labels are committed (rule 6).
