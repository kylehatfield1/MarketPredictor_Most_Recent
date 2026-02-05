#!/bin/bash
#
#SBATCH --account=msbarker
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=6
#SBATCH --job-name=test_one_model
#SBATCH --output=logs/%x_%j.out

rm ../predictor/Data/training_results.csv
rm ../predictor/Data/training_results.csv.lock
rm ../predictor/Data/best_results_by_interval.csv

cd ../predictor

source ~/.bashrc
mamba activate TraderBot



# Get the specific parameter values for this job
interval=1440
layers=1
model_width_mutiplier=1
batch_size=1000
epochs=10
dropout=0.2
learning_rate=0.001

echo "Running with Interval: $interval minutes, Layers: $layers, Model width multiplier: $model_width_mutiplier"

python test_model.py \
--interval $interval \
--layers $layers \
--model_width_multiplier $model_width_mutiplier \
--batch_size $batch_size \
--epochs $epochs \
--dropout $dropout \
--learning_rate $learning_rate


python reportBestModel.py