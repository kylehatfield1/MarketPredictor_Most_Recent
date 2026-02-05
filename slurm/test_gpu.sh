#!/bin/bash
#
#SBATCH --account=msbarker
#SBATCH --partition=gpu_standard
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=1
#SBATCH --job-name=test_gpu
#SBATCH --output=logs/%x_%j.out




source ~/.bashrc
mamba activate TraderBot



#nvidia-smi

python test_gpu.py