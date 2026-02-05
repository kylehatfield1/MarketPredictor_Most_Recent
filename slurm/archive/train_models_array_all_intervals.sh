#!/bin/bash
#
#SBATCH --account=msbarker
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=6
#SBATCH --array=0-287
#SBATCH --job-name=train_models
#SBATCH --output=logs/train_models/%x_%A_%a.out

cd ../predictor

source ~/.bashrc
mamba activate TraderBot

# Define arrays of parameters for sweeping
intervals=(15 30 60 120 240 480 720 1440)
layers=(1 2 3)
model_width_multipliers=(1 2 3)
batch_sizes=(500 1000)
epochs=(1000)
dropouts=(0.1 0.2)
learning_rates=(0.001)

# Calculate the total number of combinations
total_combinations=$(( ${#intervals[@]} * ${#layers[@]} * ${#model_width_multipliers[@]} * ${#batch_sizes[@]} * ${#epochs[@]} * ${#dropouts[@]} * ${#learning_rates[@]} ))
echo "Total combinations: $total_combinations"

# Use the SLURM_ARRAY_TASK_ID to select the combination for this task
task_id=$SLURM_ARRAY_TASK_ID

# Calculate the specific indices for this job
interval_idx=$((task_id % ${#intervals[@]}))
task_id=$((task_id / ${#intervals[@]}))

layers_idx=$((task_id % ${#layers[@]}))
task_id=$((task_id / ${#layers[@]}))

model_width_multiplier_idx=$((task_id % ${#model_width_multipliers[@]}))
task_id=$((task_id / ${#model_width_multipliers[@]}))

batch_size_idx=$((task_id % ${#batch_sizes[@]}))
task_id=$((task_id / ${#batch_sizes[@]}))

epochs_idx=$((task_id % ${#epochs[@]}))
task_id=$((task_id / ${#epochs[@]}))

dropout_idx=$((task_id % ${#dropouts[@]}))
task_id=$((task_id / ${#dropouts[@]}))

learning_rate_idx=$((task_id % ${#learning_rates[@]}))

# Retrieve the actual parameter values
interval=${intervals[$interval_idx]}
layers=${layers[$layers_idx]}
model_width_multiplier=${model_width_multipliers[$model_width_multiplier_idx]}
batch_size=${batch_sizes[$batch_size_idx]}
epochs=${epochs[$epochs_idx]}
dropout=${dropouts[$dropout_idx]}
learning_rate=${learning_rates[$learning_rate_idx]}

# Run your Python training script with the selected parameters
python test_model.py --interval $interval --layers $layers --model_width_multiplier $model_width_multiplier --batch_size $batch_size --epochs $epochs --dropout $dropout --learning_rate $learning_rate