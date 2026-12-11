#!/bin/bash
# Simple-BEV-architecture experiment matrix (SegnetSSL pretraining -> unchanged Segnet).
# Only calls sbatch (safe on the login node). Radar velocities are rotated into the ego
# frame everywhere (ROTATE=1 / --rotate_radar_velocity=True), including the baselines,
# because the pretraining targets need correct velocities and fine-tuning must see the
# same input as pretraining.
set -euo pipefail
cd /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project
mkdir -p jobs/lists
COMMON="--arch=segnet --depth_scale=motion --global_depth_scale=0.6415"
PR="--model_type=segnet --era_resize=False --rotate_radar_velocity=True"
sub() { sbatch --parsable --export=ALL "$@"; }

# ---- pretraining (50 epochs ImageNet init, 57 epochs from scratch)
export ITERS=44000
P_FULL=$(sub -J sbssl_full jobs/pretrain.sh sbssl_full $COMMON)
P_NOCROSS=$(sub -J sbssl_nocross jobs/pretrain.sh sbssl_nocross $COMMON '--weights={"sem_rad":0,"occ_cam":0,"occ_rad":0}')
P_NORADAR=$(sub -J sbssl_noradar jobs/pretrain.sh sbssl_noradar $COMMON --use_radar=False)
export ITERS=50000
P_SCR=$(sub -J sbssl_scratch jobs/pretrain.sh sbssl_scratch $COMMON --encoder_pretrained=False)
unset ITERS
echo "pretrain: full=$P_FULL nocross=$P_NOCROSS noradar=$P_NORADAR scratch=$P_SCR"

# ---- probes after each pretraining run
radar_probes() {   # $1 exp  $2 job id
  local I="--init_dir=checkpoints_ssl/$1_32x1_$2" O="probe_results/$1"
  cat > jobs/lists/p_$1.txt <<EOF
$PR $I --readout=linear --out=${O}_linear.json
$PR $I --readout=linear --radar_mode=empty --out=${O}_linear_radar-empty.json
$PR $I --readout=linear --radar_mode=wrong --out=${O}_linear_radar-wrong.json
$PR $I --readout=decoder --train_iters=35000 --out=${O}_decoder_35k.json
$PR $I --readout=decoder --train_iters=35000 --radar_mode=empty --out=${O}_decoder_35k_radar-empty.json
$PR $I --readout=decoder --train_iters=35000 --radar_mode=wrong --out=${O}_decoder_35k_radar-wrong.json
$PR $I --readout=velocity --out=${O}_velocity.json
EOF
  sub -J pr_$1 --dependency=afterok:$2 jobs/probes.sh jobs/lists/p_$1.txt
}
radar_probes sbssl_full $P_FULL
radar_probes sbssl_nocross $P_NOCROSS
radar_probes sbssl_scratch $P_SCR
I="--init_dir=checkpoints_ssl/sbssl_noradar_32x1_$P_NORADAR"
cat > jobs/lists/p_sbssl_noradar.txt <<EOF
$PR $I --use_radar=False --readout=linear --out=probe_results/sbssl_noradar_linear.json
$PR $I --use_radar=False --readout=decoder --train_iters=35000 --out=probe_results/sbssl_noradar_decoder_35k.json
$PR $I --use_radar=False --readout=velocity --out=probe_results/sbssl_noradar_velocity.json
EOF
sub -J pr_sbssl_noradar --dependency=afterok:$P_NORADAR jobs/probes.sh jobs/lists/p_sbssl_noradar.txt

# ---- baseline probes (no pretraining; same rotated radar input)
cat > jobs/lists/p_sb_baselines_rot.txt <<EOF
$PR --readout=linear --out=probe_results/sb_imagenet_rot_linear.json
$PR --readout=decoder --train_iters=35000 --out=probe_results/sb_imagenet_rot_decoder_35k.json
$PR --readout=velocity --out=probe_results/sb_imagenet_rot_velocity.json
$PR --encoder_pretrained=False --readout=linear --out=probe_results/sb_random_rot_linear.json
$PR --encoder_pretrained=False --readout=decoder --train_iters=35000 --out=probe_results/sb_random_rot_decoder_35k.json
$PR --use_radar=False --readout=decoder --train_iters=35000 --out=probe_results/sb_rgb_imagenet_decoder_35k.json
$PR --use_radar=False --encoder_pretrained=False --readout=linear --out=probe_results/sb_rgb_random_linear.json
$PR --use_radar=False --encoder_pretrained=False --readout=decoder --train_iters=35000 --out=probe_results/sb_rgb_random_decoder_35k.json
EOF
sub -J pr_sb_base jobs/probes.sh jobs/lists/p_sb_baselines_rot.txt

# ---- fine-tuning (fixed 35.5 epochs at every label fraction)
for f in 0.01 0.1 1.0; do
  env ROTATE=1 MODEL=segnet_rad sbatch --parsable --export=ALL -J ft_sbssl_$f --dependency=afterok:$P_FULL jobs/finetune.sh \
    ft_sbssl_full_f$f $f checkpoints_ssl/sbssl_full_32x1_$P_FULL
  env ROTATE=1 MODEL=segnet_rad sbatch --parsable --export=ALL -J ft_sbsslscr_$f --dependency=afterok:$P_SCR jobs/finetune.sh \
    ft_sbssl_scratch_f$f $f checkpoints_ssl/sbssl_scratch_32x1_$P_SCR
  env ROTATE=1 MODEL=segnet_rad sbatch --parsable --export=ALL -J ft_sbin_rot_$f jobs/finetune.sh ft_sb_imagenet_rot_f$f $f
  env ROTATE=1 MODEL=segnet_rad sbatch --parsable --export=ALL -J ft_sbrnd_rot_$f jobs/finetune.sh ft_sb_random_rot_f$f $f "" \
    --encoder_pretrained=False
done
for f in 0.01 0.1; do
  env ROTATE=1 MODEL=segnet_rgb sbatch --parsable --export=ALL -J ft_sbsslrgb_$f --dependency=afterok:$P_NORADAR jobs/finetune.sh \
    ft_sbssl_noradar_f$f $f checkpoints_ssl/sbssl_noradar_32x1_$P_NORADAR
  env MODEL=segnet_rgb sbatch --parsable --export=ALL -J ft_sbrgbrnd_$f jobs/finetune.sh ft_sb_rgb_random_f$f $f "" --encoder_pretrained=False
done
squeue -u "$USER" -o "%.10i %.18j %.8T %R"
