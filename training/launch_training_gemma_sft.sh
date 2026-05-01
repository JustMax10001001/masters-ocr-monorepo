#!/bin/bash
#SBATCH -A ehpc689
#SBATCH --partition=acc
#SBATCH -q acc_ehpc
#SBATCH --gres=gpu:4
#SBATCH -c 80
#SBATCH --job-name=accelerate_main
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail

# Go to the directory from which sbatch was submitted
cd "${SLURM_SUBMIT_DIR}"

# Activate virtual environment in the default local project location
source .venv/bin/activate

# Optional: keep CPU thread usage sane
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-80}"

export HF_HUB_OFFLINE=1
export WANDB_MODE=offline

export all_proxy="socks5h://ucuhpcfastlane:catcHme1fyOuCan@10.2.100.1:11081"
export http_proxy="socks5h://ucuhpcfastlane:catcHme1fyOuCan@10.2.100.1:11081"
export https_proxy="socks5h://ucuhpcfastlane:catcHme1fyOuCan@10.2.100.1:11081"

echo "Args: $@"

accelerate launch --config_file accelerate_configs/gemma_fsdp.yaml main.py +experiment=gemma-sft "$@"
