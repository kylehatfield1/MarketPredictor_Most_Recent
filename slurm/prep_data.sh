#!/bin/bash
#
#SBATCH --account=msbarker
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=6
#SBATCH --array=15,30,60,120,240,480,720,1440
#SBATCH --job-name=prep_data
#SBATCH --output=logs/prep_data/%x_%A_%a.out

cd ../predictor

source ~/.bashrc
mamba activate TraderBot

python prep_data.py --interval ${SLURM_ARRAY_TASK_ID}