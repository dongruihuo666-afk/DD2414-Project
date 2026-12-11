# Curated evidence only

This directory is reserved for small reviewed benchmark summaries with source,
protocol and limitations. Raw per-frame metrics, plots, PDFs, job ledgers and
checkpoints belong in ignored output storage. Original detailed evidence remains
recoverable from this branch's pre-cleanup tag. Records are dated snapshots,
not current training-status queries or newly measured results.

## RPL snapshot for 11 December 2026 at 10:40 CET

See the [snapshot](imagenet_gt_progress_20261211.json) and [full validation curves](imagenet_gt_validation_20261211.csv).

The direct supervised run completed all 25,000 updates with 52.29% Vehicle IoU on 6,019 validation samples. Precision was 69.75%, recall 67.63% and F1 68.67%. The gap to the official camera and radar checkpoint was 3.52 percentage points. The official evaluation covers 6,016 frames.

The 50-epoch DINO pretraining run finished at 0.2201 validation loss. Its supervised follow-up saved update 24,127 of 25,000 and its continuation (job 1255677) was pending. At the latest common validation, update 23,911, direct supervision scored 51.87% and DINO followed by supervision scored 50.37%. The latter peaked at 51.09% so far. Its final Vehicle IoU is pending.

The original direct-GT arm already trails the released Simple-BEV checkpoint at a matched labeled-sample budget. The project changes camera lifting, radar encoding and per-device batch size. The present comparison measures the effect of adding DINO within the project architecture. Attribution of the baseline gap requires separate controls. See the [projection and RMS study](https://github.com/dongruihuo666-afk/DD2414-Project/blob/experiment/rpl-radar-depth-ablation/results/README.md).

## Earlier results

The [4 December ImageNet study snapshot](imagenet_gt_progress_20261204.json)
records audit and pilot evidence, checkpointed Slurm segments and the full
validation curves observed so far. The direct GT arm peaked at 51.68%
Vehicle IoU through epoch 32. The DINO arm was still in pretraining.

The older official-RGB full-data study completed all 11 stages. The
[`benchmarks.json`](benchmarks.json) file here preserves a mid-run snapshot.
See the [completed workstation results](https://github.com/dongruihuo666-afk/DD2414-Project/blob/a69ee78da80090991bb9a04726e866146974a556/results/benchmarks.json)
for both velocity arms and all downstream results.

The [16 November cluster-depth report](../docs/CLUSTER_DEPTH_RESULTS_20261116.md)
records the completed 50-epoch random-student comparison and six downstream
evaluations, verified against the live durable backup. Generated evidence and
figures remain in ignored/local report storage.

The [direct-checkpoint metric record](pretrained_direct_evaluation_20261116.json)
was verified and published on 20 November. It records both completed, untouched
pretraining-checkpoint evaluations (1.9571% / 1.6342% Vehicle IoU), with no probe
or GT adaptation. Their archived segmentation decoder is untrained; read that
limitation and the separate supervised results in the report before comparison.

The [RPL per-epoch export](depth_study_epochs_20261123/README.md) contains
pretraining and supervised curves, archived configurations, epoch 4/5 scene
metrics, and two matched sets of prediction and GT masks. The index documents
the missing first-epoch training log prefixes.
