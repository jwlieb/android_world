# Instructions for AI coding agents

This repository is a fork of AndroidWorld used to reduce the token usage of the
M3A agent without lowering its success rate.

**Before doing anything else, read [BENCHMARKING.md](BENCHMARKING.md).** It
covers the required machine and emulator setup, the fixed 10-task benchmark
subset, how the committed baseline was produced, what the benchmark files
contain, how to compare a variant with the baseline, and known issues.

Key rules:

- Benchmark runs cost money (Gemini API) and take 25–40 minutes. Ask the
  person you are working with before starting one, and never run the full
  116-task suite.
- Compare only against `benchmarks/baselines/m3a_flashlite_subset10/` (or
  `m3a_flashlite_long2/` for the long tasks) using the same flags as the
  baseline (BENCHMARKING.md §5) and `scripts/compare_runs.py`.
- Never commit API keys. `GCP_API_KEY` comes from the environment; the repo
  root `.bashrc` is git-ignored.
- Run the free unit tests (BENCHMARKING.md §11) before any paid run.

## Where things stand

The best variant so far is A+C (`--m3a_compact_elements --m3a_merged_summary`):
about −65% input tokens per step with success at least as good as the baseline,
stable over three trials (BENCHMARKING.md §9.2–9.3). §9.3 lists ideas not yet
implemented. Start from those results; don't redo them.

## After a run of a new variant

1. Compare it: `python scripts/compare_runs.py benchmarks/baselines/m3a_flashlite_subset10 <run_dir>`.
   Judge it on input tokens per step, success over all 20 episodes, and total
   tokens per episode (BENCHMARKING.md §8). One run of 20 episodes is noisy; a
   claim of a success change needs more trials, as in §9.3.
2. Save it: copy the run directory's `benchmark_tasks.csv`,
   `benchmark_calls.csv` and `benchmark_summary.json` (not the large
   `*.pkl.gz` checkpoints) to `benchmarks/results/<descriptive_name>/`.
3. Document it: add the flag to the tables in BENCHMARKING.md §5 and §9.1 if
   it is new, and its row and notes to §9.2 (or a new dated subsection).
4. Check before committing: unit tests pass, and no API key appears in any
   committed file.
5. Afterwards, check that nothing you started is still running (a stray
   CPU-heavy process makes the emulator hang and crash; BENCHMARKING.md §10).

## The course report (COMP480 final project)

The report on this work is in Aiden's fork of the course benchmark
(`github.com/aidenvierra/nanoagent`, folder `reports/ahv5/`; ask Aiden which
branch). Sections 3–9 there are this repository's results. Its numbers are
never typed by hand: `reports/ahv5/androidworld_numbers.py` reads copies of the
runs' `benchmark_tasks.csv` files in `reports/ahv5/androidworld/`. To add a run
to the report:

1. Copy the run's `benchmark_tasks.csv` to
   `reports/ahv5/androidworld/<run_name>.csv`.
2. Add a line for it to `VARIANTS` (or `TRIALS`) in `androidworld_numbers.py`.
3. From the top of that repository, run
   `uv run --with matplotlib reports/ahv5/androidworld_numbers.py`, then
   `latexmk -pdf report.tex` in `reports/ahv5/`, and update the text of
   sections 3–9 to match. Refer to numbers only through the macros in
   `aw_numbers.tex`.

The report is due December 15, 11:59 p.m. CT. Coordinate with Aiden before
changing the report, since both of you edit it.
