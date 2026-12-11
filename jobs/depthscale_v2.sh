#!/bin/bash
#SBATCH -J depthscale_v2
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 1
#SBATCH -t 0-02:30:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_depthscale_v2.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_depthscale_v2.err
# v2 depth scale: tests -> label-free global fallback (train) -> LiDAR check on val (analysis only).
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
export WANDB_MODE=disabled
python -m pytest -q tests 2>&1 | tail -2
python jobs/estimate_global_scale.py --data_dir=$DATA --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W --n=300 | tee /tmp/gs_$SLURM_JOB_ID.txt
GS=$(grep GLOBALSCALE /tmp/gs_$SLURM_JOB_ID.txt | sed -E 's/.*median=([0-9.]+).*/\1/')
echo "using global scale $GS"
python jobs/analyze_depth_scale.py --data_dir=$DATA --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W --n=150 \
  --global_scale=$GS --out=probe_results/depth_scale_vs_lidar_v2.json
echo DEPTHV2_DONE
