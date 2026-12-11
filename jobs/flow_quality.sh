#!/bin/bash
#SBATCH -J flow_quality
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 1
#SBATCH -t 0-02:00:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_flowq.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_flowq.err
# Pseudo scene-flow target vs GT (vehicles: box velocity, background: zero).
# Usage: sbatch jobs/flow_quality.sh [dset=mini] [split=val] [n=200]
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
python jobs/analyze_flow_target.py --data_dir=$DATA --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W \
  --dset=${1:-mini} --split=${2:-val} --n=${3:-200} --out=probe_results/flow_target_quality_${1:-mini}_${2:-val}.json
echo FLOWQ_DONE
