# Per-epoch DINO and metric-depth results

Exported on 23 November 2026 from the verified RPL backup
`random_resnet101_metric_bev_50epochs_workers0_resume_20261109`. Both runs
use seed 125 and the trainer at commit `a31f9039f9fe3e265a503a1ffdedc03b71e361a0`.
Every validation epoch covers 6,019 official nuScenes validation frames.

| File | Contents |
| --- | --- |
| [pretraining.csv](pretraining.csv) | Both arms, epochs 1–50. Total, image DINO, fused-BEV DINO and metric depth loss columns for training and validation. |
| [finetuning.csv](finetuning.csv) | Both arms, supervised epochs 1–5. Global Vehicle IoU, Precision, Recall, F1 and TP/FP/FN/TN. |
| [scenes.csv](scenes.csv) | Both arms, supervised epochs 4 and 5. One row per scene with frame count, summed confusion counts and scene metrics, 600 rows. |
| [provenance.json](provenance.json) | Archived training configurations, source commits, SHA-256 values of the inputs, and epoch 1 log coverage. |
| [Sample 3608204a](masks_3608204ac02a47afa1165e06f47d761d.png) and [sample 6d1c615e](masks_6d1c615ee4694f68996b1b40d2302aaf.png) | Existing mask panels for both arms and both epochs, with arm and epoch labels added. |

Training losses are arithmetic means of the archived DDP per-update loss
values. Each update contains five training samples and each complete epoch has
5,626 updates. Validation losses come from the saved full-validation summaries.
The component columns are the recorded loss terms before weighting. The total
uses weights 0.2 for image DINO, 0.8 for fused-BEV DINO and, in the depth arm,
0.05 for metric depth. The DINO-only metric depth fields are empty because the
objective was disabled. Metric depth loss measures agreement with the frozen
teacher's pseudo-depth targets.

**Incomplete epoch 1 training means:** the shared archive starts at update
2,251 for DINO-only and 3,001 for DINO + metric depth. The epoch 1 training
means are empty. The CSV records 3,376 and 2,626 available updates, respectively,
out of 5,626. Observed-only means are explicitly labelled in
`provenance.json`. The original run paths point to eowyn's local storage.
A CPU-only inspection could not obtain an allocation there on 23 November.
Epoch 1 validation losses and all epochs 2–50 are complete.

Segmentation scores are fractions on a 0–1 scale. Confusion counts refer to
valid BEV grid cells. Per-scene scores use the summed counts for each scene.
An empty score indicates a zero denominator. The masks show two of the fixed
examples common to both arms and both epochs, in sample-token order. Each row
contains the original GT mask, probability map, prediction mask and error map.
Green, red and blue mark true positives, false positives and false negatives.

## Reproduce from the archive

Run the collector through an RPL CPU-only Slurm allocation. From a local shell
with the configured RPL SSH alias and this repository checked out:

```bash
archive=/Midgard/home/hongen/projects/DD2414-Project/fullsize_baseline/runs/random_resnet101_metric_bev_50epochs_workers0_resume_20261109
ssh -T rpl "srun --partition=pdebug --ntasks=1 --cpus-per-task=1 --gres=gpu:0 --mem=768M --time=00:02:00 /Midgard/home/hongen/miniforge3/bin/python - collect --archive $archive" \
  < tools/export_depth_study.py > /tmp/dd2414_depth_export.json
python tools/export_depth_study.py write /tmp/dd2414_depth_export \
  < /tmp/dd2414_depth_export.json
```

The local writer uses Pillow. To include the first-epoch prefixes once eowyn
is available, add `--nodelist=eowyn` to srun and pass
`--original-root /local_storage/users/hongen/dd2414_runs/random_resnet101_metric_bev_50epochs_ddp_streamed_20261107`
to the collector. Its migration cutoffs exclude the original uncommitted tail.
The export uses saved outputs and requires no training or inference.
