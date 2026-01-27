# #!/bin/bash
# export CUDA_VISIBLE_DEVICES=1
# NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

# # print current time
# echo "[current time: $(date +'%Y-%m-%d %H:%M:%S')]"

# code_dir="/home/agilex/Desktop/wall-x"
# config_path="/home/agilex/Desktop/wall-x/workspace/lerobot_example"

# # Use a fixed port instead of a random one
# export PORT=$((21000 + $RANDOM % 30000))

# MASTER_PORT=10239 # use 5 digits ports

# export LAUNCHER="accelerate launch --num_processes=$NUM_GPUS --main_process_port=$PORT"

# export SCRIPT="${code_dir}/train_qact.py"
# export SCRIPT_ARGS="--config ${config_path}/config_qact.yml --seed $MASTER_PORT"

# echo "Running command: $LAUNCHER $SCRIPT $SCRIPT_ARGS"

# $LAUNCHER $SCRIPT $SCRIPT_ARGS


#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

# print current time
echo "[current time: $(date +'%Y-%m-%d %H:%M:%S')]"

code_dir="/home/cuda0/wall-x/wallx_code/home/agilex/Desktop/wall-x"
config_path="/home/cuda0/wall-x/wallx_code/home/agilex/Desktop/wall-x/workspace/lerobot_example"

accelerate launch \
    --num_processes=$NUM_GPUS \
    --mixed_precision=bf16 \

#@author: gzllll
#@function: disable wandb
export WANDB_MODE=disabled

# Use a fixed port instead of a random one
export PORT=$((21000 + $RANDOM % 30000))

MASTER_PORT=10239 # use 5 digits ports

export LAUNCHER="accelerate launch --num_processes=$NUM_GPUS --main_process_port=$PORT"

export SCRIPT="${code_dir}/train_qact.py"
export SCRIPT_ARGS="--config ${config_path}/config_qact.yml --seed $MASTER_PORT"

echo "Running command: $LAUNCHER $SCRIPT $SCRIPT_ARGS"

$LAUNCHER $SCRIPT $SCRIPT_ARGS



