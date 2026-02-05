#!/bin/bash
#
#SBATCH --account=msbarker
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=6
#SBATCH --array=0-71
#SBATCH --job-name=train_models
#SBATCH --output=logs/train_models/%x_%A_%a.out

cd ../predictor

source ~/.bashrc
mamba activate TraderBot

# Define arrays of parameters for sweeping
intervals=(240)
layers=(1 2 3 4 5 6)
model_width_multipliers=(1 2 3 4 5 6)
batch_sizes=(32)
dropouts_within=(0.1)
dropouts_between=(0)
L1s=(0)
L2s=(0)
learning_rates=(0.0001 0.0005)
layer_norms=("Layer")
model_shapes=("funnel")
bidirectionals=("False")

# Calculate the total number of combinations
total_combinations=$(( ${#intervals[@]} * ${#layers[@]} * ${#model_width_multipliers[@]} * ${#batch_sizes[@]} * ${#dropouts_within[@]} * ${#dropouts_between[@]} * ${#L1s[@]} * ${#L2s[@]} * ${#learning_rates[@]} * ${#layer_norms[@]} * ${#model_shapes[@]} * ${#bidirectionals[@]} ))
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

dropout_within_idx=$((task_id % ${#dropouts_within[@]}))
task_id=$((task_id / ${#dropouts_within[@]}))

dropout_between_idx=$((task_id % ${#dropouts_between[@]}))
task_id=$((task_id / ${#dropouts_between[@]}))

L1_idx=$((task_id % ${#L1s[@]}))
task_id=$((task_id / ${#L1s[@]}))

L2_idx=$((task_id % ${#L2s[@]}))
task_id=$((task_id / ${#L2s[@]}))

learning_rate_idx=$((task_id % ${#learning_rates[@]}))
task_id=$((task_id / ${#learning_rates[@]}))

layer_norm_idx=$((task_id % ${#layer_norms[@]}))
task_id=$((task_id / ${#layer_norms[@]}))

model_shape_idx=$((task_id % ${#model_shapes[@]}))
task_id=$((task_id / ${#model_shapes[@]}))

bidirectional_idx=$((task_id % ${#bidirectionals[@]}))


# Retrieve the actual parameter values
interval=${intervals[$interval_idx]}
layers=${layers[$layers_idx]}
model_width_multiplier=${model_width_multipliers[$model_width_multiplier_idx]}
batch_size=${batch_sizes[$batch_size_idx]}
dropout_within=${dropouts_within[$dropout_within_idx]}
dropout_between=${dropouts_between[$dropout_between_idx]}
L1=${L1s[$L1_idx]}
L2=${L2s[$L2_idx]}
learning_rate=${learning_rates[$learning_rate_idx]}
layer_norm=${layer_norms[$layer_norm_idx]}
model_shape=${model_shapes[$model_shape_idx]}
bidirectional=${bidirectionals[$bidirectional_idx]}

# Run your Python training script with the selected parameters
python test_model.py \
--interval $interval \
--layers $layers \
--model_width_multiplier $model_width_multiplier \
--batch_size $batch_size \
--dropout_within $dropout_within \
--dropout_between $dropout_between \
--L1 $L1 \
--L2 $L2 \
--learning_rate $learning_rate \
--norm_layer $layer_norm \
--model_shape $model_shape \
--bidirectional $bidirectional