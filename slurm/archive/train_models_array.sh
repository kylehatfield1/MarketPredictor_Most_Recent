#!/bin/bash
#
#SBATCH --account=msbarker
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=6
#SBATCH --array=0-127
#SBATCH --job-name=test_models
#SBATCH --output=logs/%x_%A_%a.out

cd ../predictor

source ~/.bashrc
mamba activate TraderBot

# Define the parameters to sweep
intervals=(15 30 60 120 240 480 720 1440)  # Time intervals in minutes
layers=(1 2 3 4)                             # Number of LSTM layers
width_multipliers=(1 2 3 4)                      # Model width multiplier

# Calculate the combination of parameters
total_intervals=${#intervals[@]}
total_layers=${#layers[@]}
total_width_multipliers=${#width_multipliers[@]}

# Calculate the parameter combination index for the current job
index=$SLURM_ARRAY_TASK_ID

# Derive specific parameters based on the job index
interval_index=$((index % total_intervals))
layer_index=$(((index / total_intervals) % total_layers))
width_multiplier_index=$((index / (total_intervals * total_layers) % total_width_multipliers))

# Get the specific parameter values for this job
interval=${intervals[$interval_index]}
layer=${layers[$layer_index]}
width_multiplier=${width_multipliers[width_multiplier_index]}
batch_size=1000
epochs=1000
early_stop_patience=100

echo "Running with Interval: $interval minutes, Layers: $layer, Model wisth multiplier: $node"

python test_model.py \
--interval $interval \
--layers $layer \
--model_width_multiplier width_multiplier \
--batch_size $batch_size \
--epochs $epochs \
--early_stop_patience $early_stop_patience