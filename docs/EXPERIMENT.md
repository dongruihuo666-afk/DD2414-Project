# Experiment: `experiment/rpl-depth-10sweep-velocity-study`

This branch contains the ten-sweep depth and velocity studies, including the 50-epoch experiment that trains ResNet101 from scratch.

Original source: `0f91e222d658439d253dde4babf9a353056eecd3`.
The corresponding source tag is listed in [reproducibility](REPRODUCIBILITY.md).

## Model and training

`MultiSweepTeacher` supports image DINO distillation and radar-supported BEV
DINO distillation, with the motion and depth profiles implemented in this
branch. Supplying `--official-camera-checkpoint` strictly loads `encoder.*`
from the official Simple-BEV RGB checkpoint. Otherwise the factory uses its
original initialization.

The `random-metric-bev` profile trains for 50 total epochs with ten radar sweeps,
velocity input, 448x800 RGB, BF16 and a per-rank batch size of one. Both arms
use depth probabilities for lifting. The treatment adds metric Depth Anything
supervision after projection into the camera BEV volume and before radar fusion.
Its validator fixes the loss weights, rank counts and other protocol settings.
Historical continuation helpers restore only their admitted parent runs.

## Evaluation

Frozen camera/fused probes measure representation quality under a fixed linear
readout. Unfrozen readouts and supervised segmentation measure adaptation with
labels. GT-box velocity readouts evaluate motion at known object locations.
Report these protocols separately.

The owner now prioritizes standard Simple-BEV segmentation metrics over frozen
linear probes. The historical probe results remain recorded, but are not the
primary assessment for new reporting. Direct inference of the completed
pretraining checkpoint is a separate protocol: use the archived segmentation
decoder without fitting a probe or updating any parameter. That decoder was
excluded from pretraining, so these scores must be labelled as an untrained
readout; they do not replace supervised fine-tuning results without explanation.

`tools/evaluate_pretrained_checkpoint.py` implements this read-only evaluation
for the original fifty-epoch random-metric-BEV study. It requires an immutable
`a31f9039f9fe` checkout and the archive's exact checkpoint SHA-256, validates
source/config/completion, loads every tensor strictly, and checks that the
decoder equals its original random initialization. It evaluates all 6,019
validation frames, using the original valid-cell sigmoid/round confusion counts,
and verifies unchanged parameters/BN buffers before writing a complete result.
Default inference is FP32 with TF32 disabled; no teacher or optimizer is created.
An explicit `--pilot-only` checks one runtime batch without reporting a score.

```bash
python tools/evaluate_pretrained_checkpoint.py \
  --source-root /ABSOLUTE/PATH/TO/IMMUTABLE_A31_SOURCE \
  --checkpoint /ABSOLUTE/PATH/TO/PRETRAIN_CHECKPOINT.pt \
  --sha256 ARCHIVED_CHECKPOINT_SHA256 \
  --treatment dino-only \
  --data-root /ABSOLUTE/PATH/TO/nuscenes \
  --bevcar-source /ABSOLUTE/PATH/TO/BEVCar \
  --run-dir /ABSOLUTE/PATH/TO/FRESH_OUTPUT \
  --batch-size 4 --num-workers 2 --precision float32
```

Repeat with `--treatment dino-metric-depth-bev` and its own checkpoint/hash/output.
The two checkpoints and their hashes are recorded in the completed-results report.

Full-data results use the official train/validation scene split recorded in
the manifest. Public test annotations are withheld, so these are validation
scores. Keep the recorded sample order and manifest hashes when reproducing a run.

## Commands

```bash
dd2414 train --help
```


The existing `scripts/train_*.py` commands remain available. Official Simple-BEV
uses `train_nuscenes.py`, `eval_nuscenes.py` and its download scripts. Match
their preprocessing and arguments to the checkpoint being evaluated.

[Results](../results/README.md) indexes the retained benchmark summaries.
Original commands, detailed configurations and reports can be recovered from
the source tag. Check running jobs directly before using an old status record.

## Adaptive supervised continuation

The two archived end-to-end segmentation checkpoints at epoch 5 are the parents
of this continuation. Each restores its model, AdamW state, sampler, RNG and
five complete validation records. It uses the original supervised losses,
training split, BF16 batch size one, 448×800 inputs and ten radar sweeps with
velocity. The five-epoch cosine schedule is held at its final learning rate of
2e-5 for subsequent updates. No pretraining or teacher forward is part of these
runs.

Each arm stops independently after at least 10 total supervised epochs when
four consecutive full validation epochs have failed to improve Vehicle IoU by
0.20 percentage points over the current reference. The reference starts at
the best archived validation score and updates on meaningful gains. The maximum
is 20 total supervised epochs. The summary identifies the highest observed IoU
and its checkpoint separately from the stop epoch and its metrics. Use a shared
epoch for a matched-budget comparison between arms, and report their stopping
epochs and best validation scores separately. This is validation-based model
selection on the official validation set.

From a committed RPL deployment, submit the workflow with:

```bash
bash cluster_rpl/submit_depth_finetune_extension.sh /absolute/path/settings.json UPLOAD_JOB_ID
```

Omit the upload ID if the dataset has been staged and the transfer has already
been verified. The settings JSON supplies `commit`, `node`, `data_root`,
`run_root`, `archive`, `evidence`, `env_prefix`, `bevcar_source`,
`gpus_per_experiment` (5 for the inherited configuration), and
`workers_per_rank` (0). The archive must contain the 4th and 5th supervised
epoch checkpoints and the verified backup manifest. Use a fresh run and
evidence directory.

The workflow runs a CPU dataset/checkpoint audit and a one-GPU update/resume
pilot first. Each arm then uses one GPU and can checkpoint and resume across
three dependent 47-hour windows. A convergence stop makes later windows skip
training. The shared evidence directory contains `jobs.tsv`, Slurm logs,
admission records and per-arm summaries. The pinned data node holds the dataset
and training checkpoints.

## ImageNet initialized supervised comparison

Both arms start from the same student weights and the pinned torchvision
ResNet101 ImageNet-1K V1 backbone. They share the 448×800 metric-BEV model,
BEVCar VoxelNet, ten radar sweeps, radar velocity and the official nuScenes
scene split. The direct GT arm updates the student and decoder from the first
step. The DINO arm runs 50 epochs of image and fused-BEV distillation with a
frozen teacher, then starts a fresh AdamW optimizer for the same GT protocol.
The depth probability lifting module is trainable in both arms. The only
pretraining objectives in the DINO arm are the two DINO feature terms.

Both GT stages use two GPUs, BF16 and one sample per rank with 20 microsteps
per optimizer update. Each runs 25,000 updates and sees 1,000,000 labeled
samples. The optimizer uses AdamW at weight decay 1e-4 and the checkpoint-era
linear OneCycle schedule with peak LR 5e-4. It sums gradients at the scale of
five batch means over eight samples and clips at norm five. GT training applies
camera crop/resize, camera shuffling and aligned BEV flips. BatchNorm runs on
the physical per-rank batch; the collective and physical batch differ from the
official Simple-BEV recipe. Every completed pass and the final GT update
receive validation over all 6,019 keyframes from 150 scenes using global
Vehicle IoU counts.

From a committed deployment on the RPL project account, document the node-local
dataset, run root, shared evidence directory, environment, BEVCar source,
ImageNet weights and code commit in the deployment settings JSON. Submit:

```bash
python cluster_rpl/imagenet_gt_study.py submit --settings /absolute/path/settings.json --after-transfer JOB_ID
```

Use the auditable staging job ID while the dataset is in transit. The workflow
first checks the full data split and asset hashes, then runs short CUDA
forward/backward and checkpoint-resume pilots for both training recipes.
Formal GT and DINO launches depend on that pilot. Each phase checkpoints before
its 47-hour window expires and submits the next bounded window only after a
planned stop. Completed DINO pretraining submits the dependent DINO GT phase.
`jobs.tsv`, logs, audit records and per-phase summaries reside in the shared
evidence directory. Checkpoints and validation metrics reside in the pinned
node-local run directory.
