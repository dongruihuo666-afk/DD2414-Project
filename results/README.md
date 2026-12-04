# Curated evidence only

This directory is reserved for small reviewed benchmark summaries with source,
protocol and limitations. Raw per-frame metrics, plots, PDFs, job ledgers and
checkpoints belong in ignored output storage. Original detailed evidence remains
recoverable from this branch's pre-cleanup tag. Records are dated snapshots,
not current training-status queries or newly measured results.

The [adaptive GT continuation record](depth_finetune_extension_20261127.json)
covers epochs 6–10, final and best scores, Slurm jobs and checkpoint hashes.
Both arms plateaued at epoch 10. Their best Vehicle IoU occurred before the
continuation.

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
