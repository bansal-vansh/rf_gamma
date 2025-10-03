#!/bin/bash

# Define the GPUs you want to use
AVAILABLE_GPUS=(0 1 2 3)
NUM_GPUS=${#AVAILABLE_GPUS[@]}

# Define the configurations and number of runs
CONFIGS=(
    "K=1 Gaussian"
    "K=2 GMM"
    "K=3 GMM"
    "K=4 GMM"
)
NUM_RUNS=3 # Total runs per configuration

echo "Starting ${#CONFIGS[@]} configurations with $NUM_RUNS runs each, totaling $((${#CONFIGS[@]} * NUM_RUNS)) jobs."
echo "Distributing jobs across $NUM_GPUS GPUs."

# Loop through configs and runs to launch all jobs
gpu_idx=0
for config in "${CONFIGS[@]}"; do
    for (( run_id=0; run_id<$NUM_RUNS; run_id++ )); do
        # Get the assigned GPU for the next job
        gpu_id=${AVAILABLE_GPUS[$gpu_idx]}

        echo "------------------------------------------------"
        echo "LAUNCHING: Config='$config', Run=$run_id on GPU=$gpu_id"
        echo "------------------------------------------------"

        # Run the python script in the background
        python run_experiment.py \
            --gpu-id $gpu_id \
            --config-name "$config" \
            --run-id $run_id &

        # If we've used all GPUs, wait for one to become free
        if [[ $(jobs -p | wc -l) -ge $NUM_GPUS ]]; then
            echo "All GPUs are busy. Waiting for a slot..."
            wait -n
        fi
        
        # Cycle to the next GPU
        gpu_idx=$(( (gpu_idx + 1) % NUM_GPUS ))
    done
done

# Wait for any remaining background jobs to complete
echo "All jobs launched. Waiting for the final batch to complete..."
wait
echo "✅ All experiments have finished successfully."