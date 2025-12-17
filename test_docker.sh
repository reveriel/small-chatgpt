#!/bin/bash

# 创建数据目录
ssh devgpu "mkdir -p ~/small_chatgpt_data/{data,checkpoints,logs}"

# 运行Docker容器进行测试
echo "测试Docker容器..."
ssh devgpu "docker run --rm small-chatgpt:latest python --version"

echo "测试训练脚本..."
ssh devgpu "docker run --rm -v ~/small_chatgpt_data/data:/app/data -v ~/small_chatgpt_data/checkpoints:/app/checkpoints -v ~/small_chatgpt_data/logs:/app/logs small-chatgpt:latest python src/training/train.py --help"

echo "Docker环境测试完成！"