#!/bin/bash
#SBATCH -J bevssl_ft
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 8
#SBATCH -t 1-20:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maciejw@kth.se
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_finetune.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_finetune.err
# Supervised fine-tuning with the official Simple-BEV recipe (batch 8 x grad_acc 5, OneCycle).
# Usage: sbatch jobs/finetune.sh <exp_name> <label_frac> [init_ckpt] [extra train_nuscenes flags]
# Fixed-epoch protocol: EPOCHS (default 35.55 = official Simple-BEV: 25k iters x batch 40 over 28,130
# frames) over the labelled subset, for every label fraction; lr 5e-4 as in the released checkpoints.
#   no init_ckpt -> ImageNet-initialised SSLBEVNet (same architecture, no pretraining)
# MODEL=ssl (default) | segnet_rad | segnet_rgb  (segnet_* = original Simple-BEV network, ImageNet init)
#   MODEL=segnet_rad sbatch --export=ALL jobs/finetune.sh ft_sbrad_f0.01 0.01
# segnet_* with init_ckpt = Simple-BEV initialised from a SegnetSSL pretraining run (train_ssl.py --arch=segnet).
# ROTATE=1: radar velocities rotated into the ego frame (required for SegnetSSL checkpoints; official = 0).
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
EXP=$1; FRAC=$2; INIT=${3:-}; shift $(( $# < 3 ? $# : 3 ))
EPOCHS=${EPOCHS:-35.55}
ITERS=$(python -c "import math; n=max(8, round($FRAC*28130)); print(math.ceil($EPOCHS*n/40))")
echo "label_frac=$FRAC epochs=$EPOCHS -> max_iters=$ITERS"
MODEL=${MODEL:-ssl}
case $MODEL in
  ssl)        TRAIN_M="--model_type=ssl --use_radar=True${INIT:+ --init_ckpt=$INIT}"
              PROBE_M="--model_type=ssl"; RADAR=1 ;;
  segnet_rad) TRAIN_M="--model_type=segnet --encoder_type=res101 --use_radar=True --use_metaradar=True --use_radar_filters=False"
              PROBE_M="--model_type=segnet --use_radar=True --use_metaradar=True --era_resize=False"; RADAR=1 ;;
  segnet_rgb) TRAIN_M="--model_type=segnet --encoder_type=res101 --use_radar=False"
              PROBE_M="--model_type=segnet --use_radar=False --era_resize=False"; RADAR=0 ;;
  *) echo "unknown MODEL=$MODEL"; exit 1 ;;
esac
if [ "$MODEL" != ssl ]; then
  [ -n "$INIT" ] && TRAIN_M="$TRAIN_M --init_ckpt=$INIT"
  [ -n "$INIT" ] && [ "${ROTATE:-0}" != 1 ] && { echo "SegnetSSL init needs ROTATE=1"; exit 1; }
  [ "${ROTATE:-0}" = 1 ] && { TRAIN_M="$TRAIN_M --rotate_radar_velocity=True"; PROBE_M="$PROBE_M --rotate_radar_velocity=True"; }
fi
echo "TRAIN: $TRAIN_M"
echo "MODEL=$MODEL"
export FT_CKPT_FILE=logs/slurm/${SLURM_JOB_ID}_ckpt.txt
python train_nuscenes.py --exp_name=$EXP $TRAIN_M --label_frac=$FRAC \
  --nsweeps=5 --data_dir=$DATA --dset=trainval --res_scale=2 --ncams=6 \
  --batch_size=8 --grad_acc=5 --max_iters=$ITERS --lr=5e-4 --use_scheduler=True \
  --log_dir=logs_ft --ckpt_dir=checkpoints_ft --save_freq=1000 --val_freq=200 --keep_latest=1 \
  --nworkers=12 --device_ids=[0,1,2,3,4,5,6,7] "$@" || { echo "FINETUNE_FAILED (training)"; exit 1; }
CK=$(cat $FT_CKPT_FILE 2>/dev/null)
[ -n "$CK" ] && ls $CK/model-*.pth >/dev/null 2>&1 || { echo "FINETUNE_FAILED (no checkpoint)"; exit 1; }
python probe_bev.py $PROBE_M --init_dir=$CK --readout=model --data_dir=$DATA --nworkers=12 \
  --batch_size=8 --out=probe_results/ft_${EXP}.json
[ $RADAR = 1 ] && python probe_bev.py $PROBE_M --init_dir=$CK --readout=model --radar_mode=empty --data_dir=$DATA \
  --nworkers=12 --batch_size=8 --out=probe_results/ft_${EXP}_radar-empty.json
echo FINETUNE_DONE
