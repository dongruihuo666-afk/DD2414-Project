#!/bin/bash
#SBATCH -J focal_check
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 1
#SBATCH -t 0-02:30:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_focal.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_focal.err
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
export WANDB_MODE=disabled
python jobs/estimate_focal_scale.py --data_dir=$DATA --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W --n=300 | tee /tmp/fc_$SLURM_JOB_ID.txt
C=$(grep "c=median" /tmp/fc_$SLURM_JOB_ID.txt | sed -E 's/.*c=median\(k\/fx\)=([0-9.]+).*/\1/')
echo "focal constant c=$C"
python jobs/analyze_depth_scale.py --data_dir=$DATA --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W --n=150 \
  --global_scale=0.6415 --focal_c=$C --out=probe_results/depth_scale_vs_lidar_v3.json
echo FOCAL_DONE
