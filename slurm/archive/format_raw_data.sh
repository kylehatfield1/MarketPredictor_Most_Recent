#!/bin/bash
#
#SBATCH --account=msbarker
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=6
#SBATCH --job-name=format_raw_data
#SBATCH --output=logs/%x_%j.out

cd ../predictor

source ~/.bashrc
mamba activate TraderBot

python formatRawData.py 