#!/bin/bash
#SBATCH -J bevssl_pretrain
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 8
#SBATCH -t 1-06:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maciejw@kth.se
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_pretrain.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_pretrain.err
# Usage: sbatch -J <name> jobs/pretrain.sh <exp_name> [extra train_ssl.py flags...]
#   sbatch jobs/pretrain.sh full
#   sbatch jobs/pretrain.sh no_radar --use_radar=False
#   sbatch jobs/pretrain.sh no_crossmodal --weights='{"sem_rad":0,"occ_cam":0,"occ_rad":0}'
#   sbatch jobs/pretrain.sh no_moddrop --p_drop_camera=0 --p_drop_radar=0
#   ITERS=50000 sbatch --export=ALL jobs/pretrain.sh scratch --encoder_pretrained=False
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
EXP=$1; shift
NGPU=$(nvidia-smi -L | wc -l)
torchrun --standalone --nproc_per_node=$NGPU train_ssl.py --exp_name=$EXP --data_dir=$DATA \
  --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W \
  --batch_size=$((4 * NGPU)) --grad_acc=1 --max_iters=${ITERS:-25000} --lr=3e-4 \
  --nworkers=10 --log_freq=100 --save_freq=1000 "$@"
rc=$?
echo "PRETRAIN_DONE rc=$rc"
exit $rc   # nonzero -> afterok dependents (probes/fine-tunes) do not start
