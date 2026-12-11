#!/bin/bash
#SBATCH -J bevssl_dbgflow
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 1
#SBATCH -t 0-02:00:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_dbgflow.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_dbgflow.err
# Scene-flow extension sanity: tests, real motion fields, memory/speed, short mini pretrain, velocity probe.
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
export WANDB_MODE=disabled

echo "=== unit tests"
python -m pytest -q tests 2>&1 | tail -3

echo "=== motion fields on real data (mini)"
python jobs/check_motion_data.py --data_dir=$DATA --dset=mini --n=6

echo "=== mini pretrain with scene flow (300 iters)"
python -c "import torchvision; torchvision.models.optical_flow.raft_large(weights=torchvision.models.optical_flow.Raft_Large_Weights.C_T_SKHT_V2); print('RAFT_OK')"
CUDA_LAUNCH_BLOCKING=1 python train_ssl.py --exp_name=dbgflow --dset=mini --data_dir=$DATA \
  --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W --batch_size=2 --grad_acc=1 --max_iters=300 \
  --log_freq=50 --save_freq=300 --nworkers=6 --lr=2e-4 --flow_weight=0.5

echo "=== velocity probe pipeline (mini)"
CK=$(ls -td checkpoints_ssl/dbgflow_* | head -1)
python probe_bev.py --model_type=ssl --init_dir=$CK --branch=fused --readout=velocity --train_iters=200 \
  --data_dir=$DATA --dset=mini --batch_size=2 --nworkers=6 --out=probe_results/debug_flow_velocity_mini.json
echo "DBGFLOW_DONE"
