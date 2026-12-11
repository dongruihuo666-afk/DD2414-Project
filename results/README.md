# Curated evidence only

This directory is reserved for small reviewed benchmark summaries with source,
protocol and limitations. Raw per-frame metrics, plots, PDFs, job ledgers and
checkpoints belong in ignored output storage. Original detailed evidence remains
recoverable from this branch's pre-cleanup tag. Records are dated snapshots,
not current training-status queries or newly measured results.

## RPL snapshot for 11 December 2026 at 10:40 CET

See the [snapshot](radar_depth_progress_20261211.json) and [full validation curves](radar_depth_validation_20261211.csv).

| Experiment | Slurm job | State | Observed updates | Last complete validation |
|---|---:|---|---:|---|
| Ground truth, correctly matched RMS | 1255520 | running | 11,515 | 52.05% Vehicle IoU at update 11,252 |
| Ground truth, zero RMS | 1255519 | completed | 25,000 | 51.71% Vehicle IoU at update 25,000 |
| Ground truth, shuffled RMS | 1255676 | running | 19,930 | 51.97% Vehicle IoU at update 19,691 |
| Ground truth, unweighted projection with matched RMS | 1255599 | running | 7,736 | 50.78% Vehicle IoU at update 7,033 |
| Double DINO pretraining | 1255600 | running | 78,175 | 0.2237 loss at update 73,138 |
| Double DINO with calibrated depth pretraining | 1255601 | pending | 0 | Pending |

The zero-RMS arm completed its 25,000 supervised updates. Its peak was 52.20% at update 11,252. At the last full validation shared by all three RMS controls (update 11,252), matched, zero and shuffled RMS scored 52.05%, 52.20% and 51.78%, respectively. Across the 16 common validations, matched RMS averaged +0.69 points relative to zero and -0.14 relative to shuffled RMS. Point-specific RMS has not shown a consistent advantage over shuffling in this run.

At the latest shared projection comparison (update 7,033), unweighted projection scored 50.78% and probability weighting scored 49.75%. Both use matched RMS. The two restarted jobs that received GPUs passed synchronized two-update pilots and resumed to six updates. Double DINO completed validation for epoch 13 of 50. The calibrated-depth arm was still queued and the depth comparison has no downstream IoU yet.

The [previous matched supervised study](https://github.com/dongruihuo666-afk/DD2414-Project/blob/experiment/rpl-imagenet-gt-study/results/README.md) provides the completed direct-supervision reference. The [archived depth study](https://github.com/dongruihuo666-afk/DD2414-Project/blob/973487c8aa5df65c18b3134c3a19600e47ffe741/results/depth_finetune_extension_20261127.json) used a randomly initialized camera encoder and a different depth treatment. Its five-epoch supervised scores (50.89% DINO and 45.94% with depth) do not predict the outcome of the pending calibrated-depth arm.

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
