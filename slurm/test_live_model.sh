#!/bin/bash
#
#SBATCH --account=msbarker
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=6
#SBATCH --job-name=test_live_model
#SBATCH --output=logs/live/%x_%j.out

cd ../predictor

source ~/.bashrc
mamba activate TraderBot

python live_predictions.py