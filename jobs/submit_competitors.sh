#!/bin/bash
# Competitor pretraining objectives (ssl_pretrain/baselines.py) on the Simple-BEV network, with the
# same budget (44k iterations x batch 32), probes and fixed-epoch fine-tunes as our sbssl_* runs.
# Only calls sbatch (safe on the login node).
set -euo pipefail
cd /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project
PR="--model_type=segnet --era_resize=False --rotate_radar_velocity=True"
sub() { sbatch --parsable --export=ALL "$@"; }
# DEP=<jobid>: pretrains start only after that job (e.g. jobs/smoke_baselines.sh) succeeded
PDEP=${DEP:+--dependency=afterok:$DEP}
export ITERS=44000
P_OCC=$(sub -J bl_occfeat $PDEP jobs/pretrain.sh bl_occfeat --arch=segnet --method=occfeat)
P_OCCRGB=$(sub -J bl_occfeat_rgb $PDEP jobs/pretrain.sh bl_occfeat_rgb --arch=segnet --method=occfeat --use_radar=False)
P_CLLAP=$(sub -J bl_cllap $PDEP jobs/pretrain.sh bl_cllap --arch=segnet --method=cllap)
P_CRISP=$(sub -J bl_crisp $PDEP jobs/pretrain.sh bl_crisp --arch=segnet --method=crisp)
unset ITERS
echo "pretrain: occfeat=$P_OCC occfeat_rgb=$P_OCCRGB cllap=$P_CLLAP crisp=$P_CRISP"

radar_probes() {   # $1 exp  $2 job id
  local I="--init_dir=checkpoints_ssl/$1_32x1_$2" O="probe_results/$1"
  cat > jobs/lists/p_$1.txt <<EOT
$PR $I --readout=linear --out=${O}_linear.json
$PR $I --readout=linear --radar_mode=empty --out=${O}_linear_radar-empty.json
$PR $I --readout=linear --radar_mode=wrong --out=${O}_linear_radar-wrong.json
$PR $I --readout=decoder --train_iters=35000 --out=${O}_decoder_35k.json
$PR $I --readout=decoder --train_iters=35000 --radar_mode=empty --out=${O}_decoder_35k_radar-empty.json
$PR $I --readout=decoder --train_iters=35000 --radar_mode=wrong --out=${O}_decoder_35k_radar-wrong.json
$PR $I --readout=velocity --out=${O}_velocity.json
EOT
  sub -J pr_$1 --dependency=afterok:$2 jobs/probes.sh jobs/lists/p_$1.txt
}
radar_probes bl_occfeat $P_OCC
radar_probes bl_cllap $P_CLLAP
radar_probes bl_crisp $P_CRISP
I="--init_dir=checkpoints_ssl/bl_occfeat_rgb_32x1_$P_OCCRGB"
cat > jobs/lists/p_bl_occfeat_rgb.txt <<EOT
$PR $I --use_radar=False --readout=linear --out=probe_results/bl_occfeat_rgb_linear.json
$PR $I --use_radar=False --readout=decoder --train_iters=35000 --out=probe_results/bl_occfeat_rgb_decoder_35k.json
$PR $I --use_radar=False --readout=velocity --out=probe_results/bl_occfeat_rgb_velocity.json
EOT
sub -J pr_bl_occfeat_rgb --dependency=afterok:$P_OCCRGB jobs/probes.sh jobs/lists/p_bl_occfeat_rgb.txt

for f in 0.01 0.1 1.0; do
  for m in occfeat:$P_OCC cllap:$P_CLLAP crisp:$P_CRISP; do
    n=${m%%:*}; j=${m##*:}
    env ROTATE=1 MODEL=segnet_rad sbatch --parsable --export=ALL -J ft_bl_${n}_$f --dependency=afterok:$j \
      jobs/finetune.sh ft_bl_${n}_f$f $f checkpoints_ssl/bl_${n}_32x1_$j
  done
done
for f in 0.01 0.1; do
  env ROTATE=1 MODEL=segnet_rgb sbatch --parsable --export=ALL -J ft_bl_occfeat_rgb_$f --dependency=afterok:$P_OCCRGB \
    jobs/finetune.sh ft_bl_occfeat_rgb_f$f $f checkpoints_ssl/bl_occfeat_rgb_32x1_$P_OCCRGB
done
squeue -u "$USER" -o "%.10i %.20j %.8T %R" | grep -E 'bl_|JOBID'
