#!/bin/bash
#
#SBATCH --account=msbarker
#SBATCH --partition=standard
#SBATCH --nodes=1 
#SBATCH --ntasks=1 
#SBATCH --cpus-per-task=6
#SBATCH --job-name=update_trade_data
#SBATCH --output=logs/%x_%j.out
##SBATCH --error=logs/%x_%j.err

cd ../predictor

source ~/.bashrc
mamba activate TraderBot

python updateTradeData.py