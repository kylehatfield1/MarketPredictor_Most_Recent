#!/bin/bash
#
#SBATCH --account=msbarker
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=1
#SBATCH --job-name=report_simulation_results
#SBATCH --output=logs/results/%x_%j.out

cd ../predictor

source ~/.bashrc
mamba activate TraderBot


python run_report_simulation_results.py