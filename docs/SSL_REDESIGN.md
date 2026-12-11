# Camera + radar self-supervised BEV pretraining (redesign)

Branch `ssl-radar-camera`, based on upstream Simple-BEV (`main`). Uses no labels and no LiDAR during pretraining. Teachers are frozen DINOv2 (semantics) and Depth-Anything-V2 metric (geometry), plus held-out radar.

## What was wrong in the previous experiment branches

| Problem | Effect | Fix here |
|---|---|---|
| The BEV DINO target is the feature of the pixel a radar point projects to. Simple-BEV lifting already copies that pixel's feature along the whole ray. | The camera alone satisfies the loss; radar only selects the loss mask. Recorded: loss with no radar ≤ loss with radar. | Semantic target placed at a **metric 3D location** using radar-scale-aligned teacher depth (`ssl_pretrain/targets.py: semantic_bev_target`). |
| The radar motion target is the radar velocity at radar cells, and the student gets the same radar as input. | Identity task. | Velocity is predicted at **held-out** returns only, as a radial (Doppler) loss (`split_radar`, `radial_velocity`). |
| Radar quality fields are ignored (`x/y_rms`, `vx/vy_rms`, `pdh0`, `ambig_state`, `invalid_state`); raw velocity is used. | No notion of which returns to trust. | `nets/radar_uncertainty.py`: decoded ARS408 stds give an anisotropic Gaussian splat per return; `pdh0`/ambiguity/validity give a confidence prior; enum embeddings are also used. Older sweeps are motion-compensated with Doppler velocity, and their lateral std grows with age. |
| Fusion is concat + conv. | Radar is easy to ignore. | `nets/fusion.py`: gates driven by camera and radar confidence maps, plus **modality dropout** in pretraining. |
| No loss on a single modality. | No cross-modal transfer. | Separate camera / radar / fused heads. Camera→radar: the radar branch must predict DINO semantics. Radar→camera: the camera branch must predict held-out radar occupancy. |
| The depth head is used as a feature gate (features ×≈1/80). Depth CE is in BEV voxels. The VKITTI metric scale is never aligned. | Unstable geometry. Depth CE rose during training. | LSS-style density lifting. Depth CE is computed **in image space**. Teacher depth scale is aligned per camera to radar returns. |
| The probe is 1×1 on height-averaged camera BEV. | Official Simple-BEV scores 2.6% IoU on it: the probe measures nothing. | `probe_bev.py`: the same probe on the 128-d fused/compressor BEV for every model (ours, official Simple-BEV rgb/rad, ImageNet), plus a frozen-backbone decoder probe and a low-label fine-tune. |
| Only `encoder.*` loaded from the official checkpoint; no augmentation; batch 1; 5 epochs. | The downstream number is set by the recipe, not the pretraining. | The official Simple-BEV recipe (`train_nuscenes.py`) is used with `--model_type=ssl --init_ckpt --label_frac`. |

## Files

```
nets/radar_uncertainty.py   ARS408 decode tables, RadarUncertaintyEncoder, radar ego->cam0
nets/fusion.py              UncertaintyGatedFusion
nets/ssl_bev.py             SSLBEVNet (camera depth lifting, radar, fusion, SSL heads, decoder)
ssl_pretrain/teachers.py    DINOv2 (registers) + Depth-Anything-V2 metric
ssl_pretrain/targets.py     radar split, depth alignment, semantic/occupancy/velocity targets
ssl_pretrain/losses.py      losses + default weights
ssl_pretrain/step.py        one pretraining step (geometry -> teachers -> targets -> losses)
train_ssl.py                pretraining
probe_bev.py                linear / decoder / model evaluation, radar controls
ssl_runner.sh               full experiment matrix
tests/                      CPU tests (synthetic 6-camera rig)
```

Small upstream fixes:
- `utils/vox.py`: cast bounds to float, needed for newer torch.
- `nets/segnet.py`: `return_bev` hook; no hard `.cuda()` in `__init__`.
- `train_nuscenes.py`: SSL model type, `--label_frac`, `--freeze_backbone`, a CPU-safe loss accumulator.
- `nuscenesdataset.py`: optional radar velocity rotation into the ego frame. Ported from the student branch. It is off by default because official checkpoints expect unrotated velocities.

## Setup

1. The environment from the main README, plus the Depth-Anything-V2 repository and a **metric outdoor (VKITTI)** checkpoint, e.g. `depth_anything_v2_metric_vkitti_vits.pth`.
2. DINOv2 loads through `torch.hub` (`dinov2_vits14_reg`). Pass `--dino_hub_dir` for an offline copy.
3. `python -m pytest -q tests` should pass (CPU, about 15 s).

## Run order

1. **Sanity check before any long run.** Pretrain on `--dset=mini` for about 2k iterations. In TensorBoard, check that:
   - `depth_scale_mean` sits roughly in 0.8–1.3 and `depth_scale_anchored_frac` is high;
   - `sem_coverage` / `occ_known_frac` are nonzero;
   - every loss term decreases;
   - `gate_rad` does not collapse to 0.
2. `./ssl_runner.sh baselines`: the official Simple-BEV and ImageNet numbers under the new probe.
3. `./ssl_runner.sh pretrain`, then `./ssl_runner.sh probe <ckpt> <tag>` for each run.
4. `./ssl_runner.sh lowlabel <ckpt>`.

Radar reliance: every fused probe is also evaluated with `--radar_mode=empty` and `--radar_mode=wrong`. A model that really uses radar must lose IoU in both.

## Expectations and caveats

- Official Simple-BEV features are **supervised on vehicle segmentation**. Beating them with a *linear probe* from label-free pretraining is unlikely. The fair targets are:
  - beating ImageNet init and the old DINO setup at every readout;
  - beating Simple-BEV in the 1% and 10% label regimes;
  - showing a clear empty/wrong-radar drop.
- ARS408 table values (`RMS_TABLE`, `PDH0_P_REAL`) follow the Continental cluster-quality spec. They act only as a soft prior; learned embeddings of the raw codes are also used. Verify them against the spec sheet if exact values matter.
- `x_rms` / `y_rms` are sensor longitudinal/lateral. They are applied as radial/tangential with respect to cam0, which is approximate for side and rear radars.
- Teacher depth beyond about 60 m, and sky, are masked. Radar has no elevation, so scale alignment uses a robust median over all anchors per camera.
- Low-label runs with `--max_iters=25000` at 1% labels will overfit. Reduce the iterations or select on a held-out split.

## Results (as of 2026-12-11)

Vehicle IoU, nuScenes val (6019 frames), threshold 0.5, single seed. Files in `probe_results/` on Berzelius.

### Fine-tuning, fixed 35.5 epochs at every label fraction (our architecture unless noted)

| Init | Pretraining | 1% | 10% | 100% |
|---|---|---|---|---|
| random | - | 21.6 | 37.9 | 52.5 |
| ImageNet | - | 24.2 | 41.6 | 54.0 |
| random | v2 (scratch, 50k it) | **31.8** | 43.6 | 53.3 |
| ImageNet | v2 (44k it) | 31.7 | **44.5** | **54.1** |
| Simple-BEV network (C+R), ImageNet | - (unrotated radar velocity) | 24.4 | 43.9 | 55.9 (released ckpt) |
| Simple-BEV network (C+R), ImageNet | - (rotated velocity, as all new runs) | 26.9 | 42.8 | running (18673972) |
| Simple-BEV network (C+R), random | - | 18.8 | 37.4 | running (18673973) |
| Simple-BEV network (C), ImageNet | - | 20.0 | 34.2 | |
| Simple-BEV network (C), random | - | 15.1 | 25.8 | |
| Simple-BEV network | ours / OccFeat / CLLAP / CRISP | pending | pending | pending |

Radar zeroed at test time (same models): random 2.3/15.6/31.7, ImageNet 16.1/22.5/33.4, v2 13.6/23.8/33.8, v2 scratch 11.4/21.7/33.3;
Simple-BEV network ImageNet unrotated 12.3/29.3, rotated 14.0/27.5, random 7.8/18.8 (1%/10%).
Best-threshold IoU at 1%: ImageNet 29.0, v2 31.9, v2 scratch 31.8 (part of the 1% gain is calibration).

### Frozen probes (v1 = first run: radar depth scale, 28 epochs; v2 = 44k it, teacher-depth scale)

| Backbone | Linear | Decoder 35k | Decoder, radar empty | Decoder, wrong radar |
|---|---|---|---|---|
| random (C+R) | 1.0 | 28.6 | | |
| ImageNet (C) | 1.4 | 21.7 | | |
| ImageNet (C+R) | 1.1 | 33.6 | | |
| v1 no_radar (C) | 12.0 | 32.4 | | |
| v1 full fused (C+R) | 16.4 | 42.7 | 31.5 | 18.4 |
| v1 no_crossmodal | 16.9 | 42.3 | 30.3 | 16.7 |
| v1 no_moddrop | 16.9 | 42.8 | 31.4 | 17.7 |
| v2 full fused | 24.1 | 43.0 | 30.5 | 17.7 |
| v2 no_crossmodal | 24.2 | 43.1 | 30.5 | 17.4 |
| v2 + flow | 22.5 | 42.5 | 30.8 | 18.0 |
| v2 scratch encoder | 24.0 | 41.9 | 29.2 | 17.0 |
| v2 no_radar (C) | 18.8 | 30.6 | | |
| v2 full, camera / radar branch | 18.8 / 13.9 | 30.6 / 29.5 | | |
| Simple-BEV network, ImageNet C+R / C | 2.3 / 0.0 | 34.6 / 20.7 | | |
| Simple-BEV network, random C+R / C | 2.7 / 0.0 | 26.1 / 9.9 | | |
| Simple-BEV supervised on 1% / 10% labels, C+R | 23.1 / 30.6 | | | |
| Simple-BEV supervised on 1% / 10% labels, C | 17.8 / 28.0 | | | |
| Simple-BEV supervised C | 35.7 | 47.2 | | |
| Simple-BEV supervised C+R | 34.4 | 55.2 | 41.7 (own decoder) | 38.3 (own decoder) |

Velocity readout, moving-vehicle EPE: v1 full 3.74 m/s, v2 full 3.39, v2 no_crossmodal 3.55, v2 scratch 3.52, v2 + flow 3.91,
v2 no_radar 5.86, ImageNet 5.87 (= zero motion), Simple-BEV C+R 5.74.

### Takeaways
- Pretraining helps most with few labels: +7.5 (1%), +2.9 (10%), +0.1 (100%) over ImageNet.
- Pretraining from scratch matches ImageNet+pretraining at 1% -> no ImageNet dependency.
- Frozen features: +15.3 linear, +9.1 decoder over ImageNet; camera-only pretraining alone gives +10.7 decoder.
- Radar is used (42.7 -> 31.5 without it) and the fused model falls back to camera-branch level; wrong radar hurts more than none (fusion trusts radar).
- Cross-modal losses had no measurable effect in v1; camera branch did not benefit from radar in pretraining.
- Our architecture is ~1.9 IoU below the original Simple-BEV at 100% labels (54.0 vs 55.9).
- v2: cross-modal losses still have no measurable effect (no_crossmodal = full on every readout; camera branch
  30.6 with or without radar in pretraining). The flow objective slightly hurts (linear -1.6, velocity EPE +0.5).
- v2 frozen linear (24.1) matches a Simple-BEV network supervised on 1% of the labels (23.1).
- Same-network comparison (our objective and OccFeat/CLLAP/CRISP on the Simple-BEV network) pending:
  sbssl_* jobs 18673953-77, competitors 18680911-30 (competitor jobs 18675142-60 crashed: heads used outside the
  DDP forward; fixed, DDP regression test added).

## Planned evaluations (not started)

Requested for the final paper, to start later:
1. BEV vehicle segmentation (current main benchmark: Simple-BEV/OccFeat protocol, 1/10/100% labels, fixed 35.5 epochs).
2. BEV map segmentation (as in BEVCar / OccFeat).
3. 3D object detection on nuScenes, e.g. with CRN, for direct comparison with CLLAP (CRN 47.3 mAP / 55.7 NDS without pretraining).
4. Trajectory planning (UniAD-style stack, as in CRISP / ViDAR).
