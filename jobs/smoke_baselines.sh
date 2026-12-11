#!/bin/bash
#SBATCH -J smoke_bl
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 2
#SBATCH -t 0-01:30:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_smokebl.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_smokebl.err
# Tests + short trainval runs of the competitor objectives (OccFeat / CLLAP / CRISP).
# 2 GPUs + torchrun: the pretrain jobs use DDP, which a 1-GPU run does not exercise.
# Exits nonzero if anything fails, so jobs can depend on it with --dependency=afterok.
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
export WANDB_MODE=disabled
L=logs_dbg/smokebl_$SLURM_JOB_ID; mkdir -p $L
fail=0
echo "=== tests"
python -m pytest -q tests > $L/pytest.log 2>&1 || fail=1
tail -n 25 $L/pytest.log
run() {   # $1 name, rest: train_ssl.py flags
  local n=$1; shift
  echo "=== $n"
  torchrun --standalone --nproc_per_node=2 train_ssl.py --arch=segnet --exp_name=smoke_$n --data_dir=$DATA \
    --ckpt_dir=checkpoints_dbg --log_dir=logs_dbg --batch_size=8 --grad_acc=1 --log_freq=10 --save_freq=1000 \
    --nworkers=8 "$@" > $L/$n.log 2>&1 || { echo "FAILED $n"; fail=1; }
  grep -E " step |Error|Traceback" $L/$n.log | head -n 20
}
for M in occfeat cllap crisp; do
  run $M --method=$M --max_iters=40 --cllap_pseudo_frac=0.5
done
run occfeat_rgb --method=occfeat --use_radar=False --max_iters=10
echo "SMOKE_DONE fail=$fail"
exit $fail
