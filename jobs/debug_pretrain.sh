#!/bin/bash
#SBATCH -J bevssl_debug
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 1
#SBATCH -t 0-02:00:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_debug.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_debug.err
# Short mini pretrain with synchronous CUDA errors, then the linear-probe pipeline.
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
ITERS=${1:-400}

echo "=== unit tests"
python -m pytest -q tests 2>&1 | tail -3

echo "=== mini pretrain ($ITERS iters, CUDA_LAUNCH_BLOCKING=1)"
CUDA_LAUNCH_BLOCKING=1 python train_ssl.py --exp_name=debug --dset=mini --data_dir=$DATA \
  --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W --batch_size=2 --grad_acc=1 \
  --max_iters=$ITERS --log_freq=50 --save_freq=$ITERS --nworkers=6 --lr=2e-4

echo "=== linear probe pipeline on the debug checkpoint (mini)"
CK=$(ls -td checkpoints_ssl/debug_* | head -1)
python probe_bev.py --model_type=ssl --init_dir=$CK --branch=fused --readout=linear --train_iters=200 \
  --data_dir=$DATA --dset=mini --batch_size=2 --nworkers=6 --out=probe_results/debug_ssl_linear_mini.json
echo "DEBUG_DONE"
