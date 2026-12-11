#!/bin/bash
#SBATCH -J bevssl_sanity
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 1
#SBATCH -t 0-03:00:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_sanity.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_sanity.err
set -x
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh

echo "=== [1] unit tests"
python -m pytest -q tests 2>&1 | tail -3

echo "=== [2] memory / speed at 448x800"
python jobs/memcheck.py --data_dir=$DATA --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W --batch_sizes='[1,2,4]'

echo "=== [3] official Simple-BEV decoders on mini val (checks probe/eval path)"
python probe_bev.py --model_type=segnet --init_dir=$OFFICIAL_RGB --use_radar=False --readout=model \
  --data_dir=$DATA --dset=mini --batch_size=2 --nworkers=4 --out=probe_results/sanity_official_rgb_model_mini.json
python probe_bev.py --model_type=segnet --init_dir=$OFFICIAL_RAD --readout=model \
  --data_dir=$DATA --dset=mini --batch_size=2 --nworkers=4 --out=probe_results/sanity_official_rad_model_mini.json

echo "=== [4] short SSL pretrain on mini"
python train_ssl.py --exp_name=sanity --dset=mini --data_dir=$DATA --dav2_source=$DAV2_SRC \
  --dav2_weights=$DAV2_W --batch_size=1 --grad_acc=1 --max_iters=300 --log_freq=25 \
  --save_freq=300 --nworkers=4 --lr=2e-4

echo "=== [5] linear probe pipeline on the sanity checkpoint (mini)"
CK=$(ls -td checkpoints_ssl/sanity_* | head -1)
python probe_bev.py --model_type=ssl --init_dir=$CK --branch=fused --readout=linear --train_iters=100 \
  --data_dir=$DATA --dset=mini --batch_size=2 --nworkers=4 --out=probe_results/sanity_ssl_linear_mini.json
echo "SANITY_DONE"
