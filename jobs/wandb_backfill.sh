#!/bin/bash
#SBATCH -J wandb_backfill
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 1
#SBATCH -t 0-00:30:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_backfill.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_backfill.err
# Unit tests, then push existing probe results (and optionally TensorBoard dirs) to W&B.
# Usage: sbatch jobs/wandb_backfill.sh [tensorboard_dir ...]
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
python -m pytest -q tests 2>&1 | tail -2
python jobs/wandb_backfill.py
for tb in "$@"; do
  echo "syncing tensorboard $tb"
  wandb sync --sync-tensorboard --project $WANDB_PROJECT --entity $WANDB_ENTITY \
    --id $(python -c "import hashlib,sys;print(hashlib.md5(sys.argv[1].encode()).hexdigest()[:12])" "$(basename $tb)") "$tb"
done
echo BACKFILL_DONE
