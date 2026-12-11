#!/bin/bash
#SBATCH -J wandb_setup
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 1
#SBATCH -t 0-00:20:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_wandb_setup.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_wandb_setup.err
# Installs wandb into the bevssl env and verifies the API key with a tiny test run.
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
pip install -q wandb 2>&1 | tail -2
python - <<'EOF'
import os, wandb
print('wandb', wandb.__version__)
ok = wandb.login(key=os.environ['WANDB_API_KEY'], verify=True, relogin=True)
print('login verified:', ok)
run = wandb.init(project=os.environ['WANDB_PROJECT'], entity=os.environ['WANDB_ENTITY'],
                 name='setup-check', job_type='setup', dir=os.environ['WANDB_DIR'])
run.log({'check': 1.0})
print('URL', run.url)
run.finish()
print('WANDB_OK')
EOF
