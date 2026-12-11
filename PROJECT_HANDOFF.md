# Project handoff

Branch: `experiment/rpl-radar-depth-ablation`

This branch contains the ten-sweep depth and velocity studies, including the 50-epoch experiment that trains ResNet101 from scratch.
Experiment settings are in [EXPERIMENT.md](docs/EXPERIMENT.md); source and asset
recovery details are in [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Results published on 11 December 2026

The [results index](results/README.md) records the cluster snapshot taken at 10:40 CET on 11 December 2026. The [machine-readable record](results/radar_depth_progress_20261211.json) includes configurations, source commits, Slurm segments and best and latest validations. The [CSV](results/radar_depth_validation_20261211.csv) contains all 103 completed validation rows in this snapshot.

From the shared radar-depth-ablation-20261207 and radar-depth-recovery-20261210 directories, match jobs.json to sacct -X, then extract TRAIN and VALIDATION lines from the listed segment logs. Read completed phase and pilot JSON records in the same directories. For example, run `grep -h '^VALIDATION ' *.log` in the relevant evidence directory and `sacct -X -j JOB_IDS -P` for the recorded jobs. The export checked each row's 6,019 samples, recomputed segmentation metrics from pooled confusion counts, reconciled logged validations with phase summaries, and checked dataset and initialization hashes within the study. A terminal score requires a complete phase summary at the configured budget. These single-seed validation results do not isolate the cause of the gap to the official checkpoint.

Complete the two supervised controls and projection comparison at 25,000 updates, then compare the two pretraining treatments after both complete downstream training.

## Distributed startup recovery — 10 December 2026

Three jobs exited before update zero after slower ranks observed config.json created by rank zero (1255439, 1255442, 1255443). The training entry point now admits a fresh run on rank zero, exclusively publishes a complete config, and broadcasts success or failure to all ranks. Exact-checkpoint resume still validates the original config. The model, data, losses, seed, optimizer, budgets and number of ranks are unchanged.

`cluster_rpl/recover_radar_depth.py enroll RECOVERY/settings.json --reference ORIGINAL/settings.json` verifies the three original failure records and the pinned training implementation, then submits a fresh CPU data audit and three independent jobs. ORIGINAL is the shared radar-depth-ablation-20261207 evidence directory. RECOVERY is its sibling radar-depth-recovery-20261210. Failed outputs stay in the original node-local directories. The two-rank unweighted projection uses the same class of GPU on eowyn, which also hosts the two five-rank arms. New checkpoints use fresh node-local directories on that node. Each job tests synchronized parameters after two updates and fresh-process resume to six before continuing with the same weights.

Run `python cluster_rpl/recover_radar_depth.py watch RECOVERY/settings.json` for current Slurm state, recent log progress, idempotent continuation after scheduler interruption, and combined reports. The observer reads the old study and running original arms; recovery submissions are scoped to the three failed arms. Startup failures and arbitrary application errors remain visible; only recognized scheduler interruptions and missing completed-segment continuations are automatically retried. The recovery settings pin both training commits; the report checks arm provenance, initialization, manifest, distributed budget and update count before computing matched differences. `cluster_rpl/mirror_radar_depth.py` also transfers live.md. Both shared reports and the workstation mirror exclude weights and raw logs.

Validation: `python tools/testing/run_cpu.py` passed the 2/5-rank staggered Gloo startup test, existing-run refusal, paired cross-version provenance checks and scheduler reconciliation tests. Next verify actual Slurm checkpoints and paired full-validation outputs. CPU synchronization and a submitted job alone cannot establish CUDA throughput or Vehicle IoU.

Deployment record, 10 December at 10:44 CET. RPL runs the published training commit `a4a36cf9cd6196d534fffb1434c9a37577039362` in its own worktree. CPU audit `1255598` exited 0 with `FULL_DATA_AUDIT_PASSED`. The unweighted projection GT job is `1255599` (two GPUs), double DINO pretraining is `1255600` (five GPUs), and double DINO with calibrated depth is `1255601` (five GPUs). All three passed the audit dependency and were waiting for eowyn resources at this snapshot; there were no replacement CUDA updates yet. Existing training jobs `1255441`, `1255520`, `1255519` and `1255469` remained running.

The workstation timer `dd2414-radar-depth-results-20261207.timer` now calls the recovery observer before mirroring the combined results to the existing `.cache/rpl-results-20261207` directory in the radar-depth-ablation worktree. User lingering is enabled. Reproduce the refresh with `systemctl --user start dd2414-radar-depth-results-20261207.service`, then read `live.md` for current Slurm progress and `analysis.md` for complete validation contrasts. The service returned success after writing both reports. Look for each arm's `pilot2.json` and `pilot6.json` records after allocation to verify real parameter updates and fresh-process resume.

## Radar, projection and calibrated teacher ablations — 7 December 2026

The branch isolates three findings from the model audit. The six full-data arms share ImageNet-1K V1 camera initialization, a fixed seed, 10 radar sweeps with velocity, 448 × 800 RGB, and identical downstream training and validation budgets. The supervised radar comparison uses four extra channels in every arm. The channels carry zeros, matched RMS codes, or jointly permuted RMS tuples among the real retained points in the same frame. The projection comparison reuses the matched RMS arm and varies only the probability gate. The supervised official checkpoint provides a separate reference (55.81% Vehicle IoU on 6,016 frames).

- `src/dd2414/models/radar_rms.py`, `multisweep.py`, `metric_bev.py`, the metric objective, runtime target builder and DINO sampling provide opt-in radar fields and FP32 sampling geometry. Official Simple-BEV source files and released weights retain their original compatibility.
- The two teacher arms each run 50 full pretraining passes with five DDP ranks. One uses two DINO losses; the other adds a projected metric depth loss with train-fitted distances and confidence. Both then train end to end using nuScenes GT. The four direct-GT arms use two DDP ranks. All downstream arms take 25,000 optimizer updates at effective batch 40 and pool confusion counts over all 6,019 validation samples.
- `scripts/calibrate_metric_teacher.py` projects nuScenes LiDAR into six camera images for one keyframe per official training scene. Reproduce with `python scripts/calibrate_metric_teacher.py --data DATA_ROOT --source DEPTH_ANYTHING_SOURCE --weights METRIC_VITS_WEIGHTS --output configs/train_lidar_depth_calibration.json`. The held-out check uses 140 training scenes and 430,080 sparse anchors. MAE was 7.32 m before and 5.03 m after calibration; the fit uses the other 560 training scenes. This metric describes teacher calibration, independently of student segmentation.
- From the pinned RPL checkout, run `python cluster_rpl/radar_depth_study.py submit ~/projects/DD2414-Project/.cache/radar-depth-ablation-20261207/settings.json`. It submits CPU data audits on eowyn and isengard, then independent training jobs gated on the relevant audit. On each node the dataset lives under `/local_storage/users/hongen/datasets/nuscenes`; checkpoints stay under `/local_storage/users/hongen/dd2414_runs/radar-depth-ablation-20261207`. See `jobs.json` in the shared settings directory for Slurm IDs. Training resumes from checkpoints across time-limited segments. Early actual optimizer updates check equal parameter hashes across ranks and fresh-process resume.
- `cluster_rpl/radar_depth_study.py` refreshes `analysis.md` and `analysis.json` alongside settings after a phase/segment or pilot completes. For a manual refresh run `python cluster_rpl/radar_depth_study.py report PATH_TO_SETTINGS`. It reports final and best Vehicle IoU, confusion counts, precision/recall/F1 and only computes matched contrasts after both full evaluations complete. A single seed and distinct official checkpoint coverage limit causal interpretation.
- Local check: `python tools/testing/run_cpu.py` passed 210 CPU tests including the new intervention, projected geometry and paired-report regressions. The local full-resolution CUDA smoke test used a real training sample; camera, radar and depth head gradients were finite and nonzero (0.00835, 0.03210 and 0.01855). The optimizer changed the depth-head weights. This single-sample test measures execution only.

### Deployment and automatic reporting

RPL runs training commit `772e86329ca788e0da6faa4ffc0d32f4f51b8e89` from its own detached worktree. Audits were submitted as 1255436 (eowyn) and 1255437 (isengard). Training IDs 1255438 through 1255443 correspond respectively to matched RMS, unweighted lift, zero RMS, shuffled RMS, double DINO and calibrated depth. The zero-RMS arm resumed in a fresh two-GPU process from update 2, reaching update 6 (240 labelled sample visits); both ranks had identical parameter hashes after each checkpoint. The four resumed updates averaged 4.07 samples/s excluding initialization, validation and checkpoint writes. GPU queue delays and validation duration preclude a fixed completion time.

The workstation's user timer `dd2414-radar-depth-results-20261207.timer` runs `cluster_rpl/mirror_radar_depth.py` every five minutes and writes into `.cache/rpl-results-20261207/` in this worktree. Run `systemctl --user start dd2414-radar-depth-results-20261207.service` for an immediate refresh. Verify with `systemctl --user list-timers dd2414-radar-depth-results-20261207.timer`. Only top-level JSON and the analysis Markdown are transferred; the mirror stops transferring after the completed six-arm results and all four comparisons are present. A real RPL-to-workstation sync passed, along with a completion-marker test using partial and complete reports. Training and report generation run on RPL even when the workstation is offline. The next scientific result is the first full-validation comparison; pilots provide no segmentation score.

## RPL training progress — 2026-12-04

- Published the [progress snapshot](results/imagenet_gt_progress_20261204.json)
  and updated the [results index](results/README.md). Audit `1254496` and
  two-GPU pilot `1254497` passed. Both arms restored a checkpoint in a fresh
  process and reached three actual optimizer updates in the pilot. Their
  initial model hashes match. The first formal segments, `1254498` and
  `1254499`, checkpointed on 2 December. Continuation jobs `1254752` and
  `1254753` are running on eowyn with two RTX 3080 GPUs each.
- At 10:04 CET, direct GT training reached 22,875 of 25,000 updates.
  Its latest full-validation Vehicle IoU was 51.58% at epoch 32, with a
  best of 51.68% at epoch 27. That best is 4.13 percentage points below
  the re-evaluated official camera-and-radar Simple-BEV checkpoint at
  55.81%. The comparison uses the same metric definition and different
  model architecture, training and validation coverage.
- DINO reached 30 of 50 pretraining epochs and was validating epoch 30.
  The latest complete distillation validation loss was 0.2030 at epoch 29,
  with a minimum of 0.1671 at epoch 10. The DINO arm's GT phase has yet to
  start. Continue to the configured endpoint and compare both GT arms
  at matched supervised updates.
- To reproduce the snapshot, inspect the recovery deployment's `jobs.tsv`
  with `sacct -X -j JOB_IDS -P` and extract scalar rows with
  `grep -h '^VALIDATION ' dd2414-imagenet-*.log` in the shared evidence
  directory under `.cache/imagenet-gt-20261129/recovery-ddp-20261130`.
  Checks covered JSON parsing, source commit, full validation coverage,
  contiguous epochs, sample-count arithmetic, confusion metrics and
  weighted DINO losses.

## RPL trainer startup recovery — 2026-11-30

- Data transfer and full audit passed on eowyn. Two-rank pilot `1254226`
  exited during imports before taking an optimizer step. The standalone
  trainer had exposed `src/` to Python without the root that supplies
  `utils` and `nets`.
- The trainer now resolves the checkout root from its own path. A regression
  invokes its public CLI in an empty working directory while ignoring
  environment-supplied Python paths. The clean launch, all 206 CPU regressions,
  documentation links, and source and shell checks passed locally.
- Pilot `1254493` passed startup and reached GT backpropagation. Its DDP reducer
  marked learned uncertainty weights ready twice because the training loss
  referenced them outside the DDP wrapper. Compute the same GT loss inside the
  wrapped forward. The Gloo regression exercised accumulation and synchronized
  backward with the learned weights. All 207 CPU tests passed.
- Reproduce the import check with
  `python -E /path/to/checkout/scripts/train_imagenet_gt_ddp.py --help`.
  Submit the audited study with the workflow in
  [EXPERIMENT.md](docs/EXPERIMENT.md#imagenet-initialized-supervised-comparison),
  using fresh evidence and run directories and the existing eowyn dataset.
  The successful pilot and resumed jobs are documented above.

## ImageNet initialized GT comparison — 2026-11-29

- Added `scripts/train_imagenet_gt_ddp.py` and the RPL workflow
  `cluster_rpl/imagenet_gt_study.py` / `imagenet_gt_job.sh`. Both arms keep the
  existing metric-BEV architecture and start from the same ImageNet-1K V1
  ResNet101 and remaining student weights. The direct arm begins GT training
  immediately. The other arm performs 50 DINO distillation epochs and transfers
  the completed student into an identical fresh supervised optimizer.
- The GT stages use 25,000 AdamW updates, effective batch 40, OneCycle at peak
  LR 5e-4, camera crop/resize and aligned camera/radar BEV flips. Physical
  batch is one per rank. The two new arms match each other on this recipe;
  physical BatchNorm, BF16 and model architecture differ from the historical
  Simple-BEV benchmark.
- Follow [the deployment commands](docs/EXPERIMENT.md#imagenet-initialized-supervised-comparison).
  Two dependent training launches on eowyn wait for the full dataset and asset
  audit, then a real two-GPU update/resume pilot. Bounded subsequent segments
  submit only after planned checkpoint exits. The node-local copy is staged
  from the existing isengard dataset. The project account’s shared evidence
  directory is `.cache/imagenet-gt-20261129`.
- Actual checks: 205 CPU regressions passed, including cross-epoch sampling
  resume and decoder flip routing. A workstation CUDA smoke on real samples
  passed two augmented GT steps with nonzero finite gradients in the camera,
  radar, depth lifting, fusion and decoder, and a finite DINO backward pass.
  Local source/shell/link checks passed. A bounded eowyn CPU self-submission
  verified the scheduler can admit continuation jobs from that node.
  The cluster pilot gates formal launch and provides a throughput baseline.

## Adaptive GT fine-tuning continuation — 2026-11-24

- Added the supervised continuation option to the multi-sweep trainer, its
  checkpoint/plateau logic, and the RPL audit, pilot and dependent job
  launchers. See [Adaptive supervised continuation](docs/EXPERIMENT.md#adaptive-supervised-continuation)
  for the reproduction command and settings. Both arms resume their archived
  epoch-5 supervised model, optimizer, sampler, RNG and validation history.
- Keep the original endpoint LR (2e-5), data split, ten sweeps, velocity input,
  BF16 and batch size one. Each arm stops on a full-validation IoU plateau
  (0.20 percentage points, patience 4, minimum epoch 10) or at epoch 20.
  Summaries preserve both stop-epoch and best-validation results. The budget
  can differ by arm, so also compare Vehicle IoU at shared epochs.
- Local checks: the CPU regression suite passed 203 tests with local
  Gloo/IPC enabled, including four continuation regressions. Source, shell
  syntax, and documentation checks passed. Production is gated on the
  allocated dataset/checkpoint audit and the three-update CUDA/resume pilot
  for each arm. The new run must finish before reporting convergence or IoU.
- The old eowyn dataset copy was removed and no shared nuScenes copy was
  available. The 2026-11-24 submission stages the same workstation dataset
  to isengard using a CPU-only transfer; both training arms use one RTX 3080
  per job. Job manifests and logs are under
  `.cache/finetune-extension-20261124` on the RPL project account.

## RPL per-epoch export — 2026-11-23

- The [results export](results/depth_study_epochs_20261123/README.md) contains
  the two arms' 50 pretraining validation epochs, training loss means for
  epochs 2–50, five supervised epochs, 600 paired scene rows for supervised
  epochs 4/5, and two matched mask sheets using eight existing panels.
  Provenance includes the archived configs, trainer commit and input hashes.
- `tools/export_depth_study.py` reads the verified backup manifest, aggregates
  logged updates, checks each validation summary and sums per-frame counts.
  The results README gives the CPU-only Slurm collection command and local
  writer command. The report and results index link the exported tables.
- Actual archive checks passed for both arms: SHA-256 inputs, contiguous
  recovered update ranges, 6,019 matching unique validation tokens and
  150 scenes in each epoch 4/5 evaluation, and exact pooled scene counts.
  All ten supervised metric rows were checked against their saved counts.
  CSV validation values also match the previous verified local summaries.
  All eight copied panels match the archive pixels. Source, links and diff
  checks passed.
- Both epoch 1 training means remain blank because only 3,376 / 2,626 of
  5,626 updates are in the shared archive. The short CPU request for eowyn
  returned that the node was busy. When eowyn is available, use the documented
  optional original-log input to recover the checkpoint-committed prefixes.
  Epoch 1 validation is complete. The DINO-only depth-loss cells are
  inapplicable because that objective was disabled.

## Published direct checkpoint results — 2026-11-20

- Both requested untouched-checkpoint evaluations completed on 16 November;
  verified/publication update is 20 November. Raw Vehicle IoU is **1.9571%**
  for DINO only and **1.6342%** with metric-depth supervision. Each covers all
  6,019 validation samples / 150 scenes, with ZERO added training updates and
  no probe. Both decoders match the same original random initialization; before/
  after model and BN hashes are equal. These are not the separately GT-adapted
  50.89% / 45.94% scores. Frozen probes remain historical auxiliary records.
- Changed files: the [results report](docs/CLUSTER_DEPTH_RESULTS_20261116.md),
  [curated exact metric record](results/pretrained_direct_evaluation_20261116.json),
  this handoff and the results index. The report leads with the requested direct
  metrics and records extreme foreground overprediction and the untrained decoder
  limitation. Generated PDFs, per-frame data, logs and weights remain ignored;
  no other experiment branch or official path is changed.
- Actual validation: freshly rehashed both checkpoint files against archived
  SHA-256; checked both successful final summaries, 6,019 unique tokens and
  150 scenes; summed per-frame TP/FP/FN/TN and recomputed IoU/Precision/Recall/F1;
  verified model-state equality and common decoder identity. Published JSON,
  all eight reported percentages and evidence hashes match local summaries;
  documentation links and diff checks pass. No training or new inference was
  run for publication. Reproduce the inference with
  `tools/evaluate_pretrained_checkpoint.py` and the command in
  [EXPERIMENT.md](docs/EXPERIMENT.md), or inspect the published fractional metrics
  and evidence hashes without rerunning. Raw local files remain under
  `.cache/pretrained_direct_eval_20261116` in this worktree.
- Limitations/next: the archived segmentation decoder never received vehicle GT;
  same metric definitions do not imply matched supervised capability. Explain
  that boundary before designing further training. No new experiment is queued.

## Direct checkpoint evaluation protocol — 2026-11-16

- Owner requests Simple-BEV-aligned Vehicle IoU/Precision/Recall/F1 as primary
  reporting, without further frozen-probe training. Historical probes remain
  preserved; do not restart them or silently equate their results with direct
  inference. The new request evaluates BOTH untouched fifty-epoch pretraining
  checkpoints with no additional GT training, optimizer or fitted readout.
- `tools/evaluate_pretrained_checkpoint.py` uses the original immutable
  `a31f9039f9fe` model/data/metric code, verified archive hashes, strict tensor
  loading and full completion/source/config checks. The archived decoder must
  match its random initialization, and full-model parameter/BN hashes must
  remain unchanged after inference. This decoder received no segmentation GT
  during pretraining; any raw-checkpoint score must carry that qualification.
- [Experiment protocol](docs/EXPERIMENT.md) contains the exact CLI template.
  Runtime: all 6,019 validation frames, 448x800, ten sweeps with velocity,
  FP32/TF32 off, batch four, two loader workers, original valid-cell 0.5 decision.
  Different inference precision from the historical BF16 downstream runs is
  explicit; no threshold calibration or model modification is performed.
- Actual CPU validation: three new integrity/protocol tests passed; CLI help,
  compilation and source-boundary checks passed. One actual CUDA batch-four
  pilot passed in 1.83 s, peak tensor allocation 4.964 GiB; it reports NO subset
  IoU. Generated runtime/results stay ignored under
  `.cache/pretrained_direct_eval_20261116`. Both archived checkpoints were copied
  read-only to this workstation and their file hashes checked before loading.
- Full validation was run to completion in persistent USER service
  `dd2414-raw-pretrain-iou-20261116`, on the idle workstation GPU, sequentially
  for control and depth. `pipeline.json`, per-arm `status.json`, console logs
  and `summary.json` are under that ignored runtime directory. Both stages are
  complete with successful exits; the full results and actual checks are now
  published above. Do not duplicate the evaluator. A runtime pilot or partial
  validation is not a final result.

## Verified experiment results — 2026-11-16

- Both random-student 50-epoch pretrains and six GT readouts completed, with
  6,019-sample final validation in every run. Final Vehicle IoU (DINO only /
  DINO + metric depth): camera probe **0.0076% / 4.87%**, fused probe **7.43% /
  11.95%**, five-epoch full segmentation **50.89% / 45.94%**. Depth improves the
  frozen probes but lowers full segmentation by 4.95 pp. These are single-seed
  validation results, not hidden-test scores or isolated proof of radar benefit.
- [Results report](docs/CLUSTER_DEPTH_RESULTS_20261116.md) consolidates setup,
  final/best epochs, confusion metrics, paired scene diagnostics, limitations
  and exact backup-reading reproduction command. [Results index](results/README.md)
  links it. Only reviewed English documentation is committed; generated JSON,
  figures, PDF and fetched mask panels remain outside tracked publication files.
- Actual checks: all eight final summary/config SHA-256 values match the
  verified backup manifest; six sets of 6,019 per-frame records reproduce final
  TP/FP/FN/TN and cover 150 scenes; final IoU/Recall and common initialization/
  budget checked. All eight summaries are complete; original trainer/controller/
  helper worktrees remain clean. No training/inference or model modification
  was performed. This is result-data verification, not a new full CUDA test.
  All four primary metrics were recomputed from final counts; documentation
  links and diff checks pass. The generated eight-page PDF was text-checked,
  and the result/scene figures visually reviewed.
- Jobs 1251176-1251183 and backup/cleanup 1251184 succeeded. Backup contains
  543 verified files; authorized eowyn dataset removal completed on 15 November.
  Original results/checkpoints remain in shared durable storage and local run
  output. The report records its exact path; this audit did not rehash every
  large checkpoint. Current account queue is empty.
- Next: inspect the camera probe's extreme underprediction and feature/logit
  scaling before changing architecture; investigate the depth arm's worse
  end-to-end recall. Add matched no-DINO controls and seeds before causal claims.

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

This review passed 196 CPU checks.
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
