#!/bin/bash
#
#SBATCH --account=msbarker
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=6
#SBATCH --array=0-80
#SBATCH --job-name=run_simulations
#SBATCH --output=logs/simulations/%x_%A_%a.out

cd ../predictor

source ~/.bashrc
mamba activate TraderBot

# Define arrays of parameters for sweeping
intervals=(240)
buy_tolerances=(0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45)
sell_tolerances=(-0.05 -0.1 -0.15 -0.2 -0.25 -0.3 -0.35 -0.4 -0.45)

# Use the SLURM_ARRAY_TASK_ID to select the combination for this task
task_id=$SLURM_ARRAY_TASK_ID

interval_idx=$((task_id % ${#intervals[@]}))
task_id=$((task_id / ${#intervals[@]}))

buy_tolerance_idx=$((task_id % ${#buy_tolerances[@]}))
task_id=$((task_id / ${#buy_tolerances[@]}))

sell_tolerance_idx=$((task_id % ${#sell_tolerances[@]}))

# Retrieve the actual parameter values
interval=${intervals[$interval_idx]}
buy_tolerance=${buy_tolerances[$buy_tolerance_idx]}
sell_tolerance=${sell_tolerances[$sell_tolerance_idx]}

python run_simulation.py --interval $interval --buy_tolerance $buy_tolerance --sell_tolerance $sell_tolerance
