#!/bin/bash

#SBATCH --partition=hsu_gpu_priority
#SBATCH --job-name=rl
#SBATCH --mem=200GB
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=logs/run_%j.out

PROGRAM=${1:-a_mod_2}

source venv/bin/activate
python baseline_sampler.py --program $PROGRAM --num-samples 100