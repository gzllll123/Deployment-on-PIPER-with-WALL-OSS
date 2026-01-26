# #!/bin/bash
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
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

# 【关键修改 1】只使用第 0 号 GPU，防止多进程撑爆显存
export CUDA_VISIBLE_DEVICES=0
NUM_GPUS=1

# print current time
echo "[current time: $(date +'%Y-%m-%d %H:%M:%S')]"

code_dir="/home/agilex/Desktop/wall-x"
config_path="/home/agilex/Desktop/wall-x/workspace/lerobot_example"

# Use a fixed port instead of a random one
export PORT=$((21000 + $RANDOM % 30000))

MASTER_PORT=10239 # use 5 digits ports

# 【关键修改 2】设置 WandB 超时环境变量，解决 90s 超时报错
export WANDB_INIT_TIMEOUT=600
export WANDB_HTTP_TIMEOUT=600

# 【关键修改 3】在启动命令中加入 --mixed_precision="bf16"
# 这能降低约 50% 的显存占用，是跑通 VLA 模型的必要条件
export LAUNCHER="accelerate launch --num_processes=$NUM_GPUS --main_process_port=$PORT --mixed_precision=bf16"

export SCRIPT="${code_dir}/train_qact.py"
export SCRIPT_ARGS="--config ${config_path}/config_qact.yml --seed $MASTER_PORT"

echo "Running command: $LAUNCHER $SCRIPT $SCRIPT_ARGS"

$LAUNCHER $SCRIPT $SCRIPT_ARGS