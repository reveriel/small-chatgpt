#!/bin/bash

# GPU Docker训练脚本
# 使用NVIDIA运行时在GPU上训练模型

echo "=== 使用GPU进行Docker训练 ==="

# 确保数据目录存在
ssh devgpu "mkdir -p ~/small_chatgpt_data/{data,checkpoints,logs}"

# 同步数据到远程服务器
echo "同步训练数据..."
rsync -avz data/ devgpu:~/small_chatgpt_data/data/

# 运行GPU训练
echo "在GPU上运行训练..."
ssh devgpu "docker run --rm --runtime=nvidia -v ~/small_chatgpt_data/data:/app/data -v ~/small_chatgpt_data/checkpoints:/app/checkpoints -v ~/small_chatgpt_data/logs:/app/logs small-chatgpt:latest python src/training/train.py $@"

echo "GPU训练完成！"