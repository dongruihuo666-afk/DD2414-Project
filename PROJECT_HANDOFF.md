# Project handoff

Branch: `experiment/rpl-full-data-double-distill`

This branch contains the official-RGB-initialized double-distillation experiment and its full-data RPL deployment.
Experiment settings are in [EXPERIMENT.md](docs/EXPERIMENT.md); source and asset
recovery details are in [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Historical full-data completion record — 2026-12-04

- Clarified the [results index](results/README.md) because the local benchmark
  snapshot shows only 3 of 11 stages complete. The workstation run finished
  all 11 stages on 9 November. Final Vehicle IoU was 51.09% with radar velocity
  and 50.14% with velocity hidden during training.
- Verify against the [completed result record](https://github.com/dongruihuo666-afk/DD2414-Project/blob/a69ee78da80090991bb9a04726e866146974a556/results/benchmarks.json)
  and the workstation's
  `fullsize_baseline/runs/official_rgb_full_10sweep_20261103/pipeline.json`.
  The pipeline status, 11 completed stages and both final IoUs were checked.
  The pinned values are single-seed validation results. Use the completed
  record for comparisons and keep the mid-run file for provenance.

## Latest changes — 2026-11-14

- Shortened repetitive setup/recovery explanations and rewrote the command tools
  with normal spacing, descriptive names and explicit control flow.
- The training CLI restores cwd, argv and import paths when its legacy driver
  returns or raises. The Markdown checker can now be imported without exiting.
- Added regressions for process-state restoration and link-checker imports.
  Numerical model code, checkpoint checks and data manifests are unchanged.

## Validation

```bash
python tools/testing/run_cpu.py
python tools/quality/check_source.py
python tools/quality/check_links.py
```

This review passed 111 CPU checks.
The new cases cover normal return, exceptions and SystemExit during dispatch,
plus import-safe link checking. Wheel build/install, imports, command help and
installed/source hash matching passed. Syntax, local links and diff checks pass.
Earlier extraction checks matched fixed-input losses, gradients and restored
state against the original source. Full-data CUDA inference and hosted CI were
not run for this review.

## Follow-up

The training entrypoints still combine setup, optimization, validation and
checkpoint logic in long functions. Splitting those phases is a useful later
refactor, with numerical and exact-resume checks around each change.

Keep experiment branches separate. Generated artifacts and local assistant/IDE
files remain ignored.
