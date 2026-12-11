# Shared settings for Berzelius jobs (sourced by every job script).
P=/proj/berzelius-2023-364
export REPO=$P/users/x_macwo/code/DD2414-Project
export DATA=$P/data/nuscenes
export MODELS=$P/users/x_macwo/models/bevssl
export DAV2_SRC=$MODELS/Depth-Anything-V2
export DAV2_W=$MODELS/depth_anything_v2_metric_vkitti_vits.pth
export OFFICIAL_RGB=$REPO/checkpoints/8x5_5e-4_rgb12_22:43:46
export OFFICIAL_RAD=$REPO/checkpoints/8x5_5e-4_rad25_18:55:34
. $P/users/x_macwo/mambaforge/etc/profile.d/conda.sh
conda activate bevssl
cd $REPO
export PYTHONPATH=$REPO
export OMP_NUM_THREADS=4
mkdir -p logs/slurm probe_results
echo "job ${SLURM_JOB_ID:-local} on ${SLURMD_NODENAME:-$(hostname)} gpus=${CUDA_VISIBLE_DEVICES:-none} $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
# Weights & Biases (key stored privately in ~/.wandb_api_key, never in the repo)
[ -f ~/.wandb_api_key ] && export WANDB_API_KEY=$(cat ~/.wandb_api_key)
export WANDB_ENTITY=maciejw-kth-royal-institute-of-technology
export WANDB_PROJECT=camera-radar
export WANDB_DIR=$REPO/wandb_runs
mkdir -p $WANDB_DIR
