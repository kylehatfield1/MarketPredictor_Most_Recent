rm logs/train_models/*
rm logs/results/*
rm logs/simulations/*

output=$(sbatch train_models_array.sh)
job_id=$(echo $output | awk '{print $NF}')

output=$(sbatch --dependency=afterok:$job_id report_results.sh)
job_id=$(echo $output | awk '{print $NF}')

output=$(sbatch --dependency=afterok:$job_id run_simulations.sh)
job_id=$(echo $output | awk '{print $NF}')

sbatch --dependency=afterok:$job_id report_simulation_results.sh