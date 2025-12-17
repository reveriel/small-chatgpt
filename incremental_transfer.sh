#!/bin/bash

# 使用Docker Registry实现增量传输脚本

echo "=== 使用Docker Registry实现增量传输 ==="

# 1. 在本地启动Docker Registry
echo "启动本地Docker Registry..."
docker run -d -p 5000:5000 --name registry --restart=always registry:2

# 2. 标记并推送镜像
echo "标记镜像..."
docker tag small-chatgpt:latest localhost:5000/small-chatgpt:latest

echo "推送镜像到本地Registry..."
docker push localhost:5000/small-chatgpt:latest

# 3. 在远程服务器设置端口转发
echo "在远程服务器设置端口转发..."
ssh devgpu -f -N -L 5000:localhost:5000 &
REGISTRY_SSH_PID=$!

# 等待端口转发建立
sleep 5

# 4. 远程拉取镜像（只传输变化的部分）
echo "远程拉取镜像..."
ssh devgpu "docker pull localhost:5000/small-chatgpt:latest"

# 5. 重新标记镜像
ssh devgpu "docker tag localhost:5000/small-chatgpt:latest small-chatgpt:latest"

# 6. 清理
echo "清理..."
kill $REGISTRY_SSH_PID
docker rmi localhost:5000/small-chatgpt:latest

echo "增量传输完成！"
echo "下次更新时，只有变化的层会被传输。"