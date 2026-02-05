rm ../predictor/Data/Results/simulation_results.csv
rm ../predictor/Data/Results/simulation_results.csv.lock
rm ../predictor/Data/Results/best_simulation_results_by_interval.csv
rm ../predictor/Data/Results/best_simulation_results_by_interval.csv.lock
rm ../predictor/Data/Plots/Best_overall/*
rm ../predictor/Data/Plots/Best_per_interval/*
rm logs/simulations/*

output=$(sbatch run_simulations.sh)
job_id=$(echo $output | awk '{print $NF}')

sbatch --dependency=afterok:$job_id report_simulation_results.sh