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
