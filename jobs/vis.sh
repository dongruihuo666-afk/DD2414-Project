#!/bin/bash
#SBATCH -J vis_ssl
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 1
#SBATCH -t 0-02:00:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_vis.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_vis.err
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
export WANDB_MODE=disabled
python vis_ssl.py --which=${WHICH:-finetune,features,pretrain} --frames="${FRAMES:-[100,900,2000,3100,4200,5300]}" \
  --data_dir=$DATA --out_dir=${OUT:-figures_vis} --dav2_source=$DAV2_SRC --dav2_weights=$DAV2_W \
  --ssl_pre=checkpoints_ssl/v2_full_32x1_18632445 \
  --ssl_1=checkpoints_ft/8x5_5e-4s_ft_sslv2full_f0.01_16:02:54 \
  --imagenet_1=checkpoints_ft/8x5_5e-4s_ft_imagenet_f0.01_17:08:48 \
  --simplebev_1=checkpoints_ft/8x5_5e-4s_ft_simplebev_rad_f0.01_19:02:39 \
  --simplebev_official=$OFFICIAL_RAD \
  --ssl_10=checkpoints_ft/8x5_5e-4s_ft_sslv2full_f0.1_16:02:55 \
  --ssl_100=checkpoints_ft/8x5_5e-4s_ft_sslv2full_f1.0_16:02:52 \
  --imagenet_100=checkpoints_ft/8x5_5e-4s_ft_imagenet_f1.0_17:28:45
echo VIS_DONE
