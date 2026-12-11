#!/bin/bash
#SBATCH -J sanity_fixes
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 1
#SBATCH -t 0-02:00:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_sanityfix.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_sanityfix.err
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
export WANDB_MODE=disabled
echo "=== tests"; python -m pytest -q tests 2>&1 | tail -3
echo "=== mini pretrain v2 + flow (150 it)"
python train_ssl.py --exp_name=sanityfix --dset=mini --data_dir=$DATA --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W \
  --batch_size=2 --grad_acc=1 --max_iters=150 --log_freq=50 --save_freq=150 --nworkers=6 \
  --depth_scale=motion --global_depth_scale=0.6415 --flow_weight=0.5
CK=$(ls -td checkpoints_ssl/sanityfix_* | head -1)
echo "=== resume from $CK (should continue at step 151)"
python train_ssl.py --exp_name=sanityfix_resume --dset=mini --data_dir=$DATA --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W \
  --batch_size=2 --grad_acc=1 --max_iters=160 --log_freq=5 --save_freq=1000 --nworkers=4 \
  --depth_scale=motion --global_depth_scale=0.6415 --init_dir=$CK 2>&1 | grep -E " step |Error" | head -3
echo "=== ssl linear probe (mini)"
python probe_bev.py --model_type=ssl --init_dir=$CK --readout=linear --train_iters=50 --data_dir=$DATA --dset=mini \
  --batch_size=2 --nworkers=4 --out=probe_results/sanityfix_linear.json | grep -E "iou_at_0p5|Error"
echo "=== official rgb, own decoder, mini val, checkpoint-era resize (was 52.2 with nearest)"
python probe_bev.py --model_type=segnet --init_dir=$OFFICIAL_RGB --use_radar=False --readout=model --data_dir=$DATA \
  --dset=mini --batch_size=2 --nworkers=4 --out=probe_results/sanityfix_official_rgb_mini.json | grep -E "iou_at_0p5|Error"
echo SANITYFIX_DONE
