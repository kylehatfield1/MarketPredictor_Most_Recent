# Define arrays of parameters for sweeping
intervals=(240)
buy_tolerances=(0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45)
sell_tolerances=(0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45)

# Calculate the total number of combinations
total_combinations=$(( ${#intervals[@]} * ${#buy_tolerances[@]} * ${#sell_tolerances[@]}))
echo "Total combinations: $total_combinations"
