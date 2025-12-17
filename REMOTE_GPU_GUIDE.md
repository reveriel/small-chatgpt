# 远程GPU训练和推理使用指南

本项目现在支持通过Docker在远程GPU服务器上进行模型训练和推理。以下是详细的使用指南。

## 快速开始

### 1. 构建Docker镜像

```bash
# 构建基于PyTorch的Docker镜像
docker build -t small-chatgpt:latest .
```

### 2. 传输镜像到远程服务器

```bash
# 方法1：直接传输（首次使用）
docker save small-chatgpt:latest | gzip -1 | ssh devgpu "docker load"

# 方法2：增量传输（推荐，支持增量更新）
./incremental_transfer.sh
```

### 3. 启动远程训练

```bash
# 使用便捷脚本启动训练
./docker_remote_train.sh

# 或手动运行
ssh devgpu "docker run --gpus all -v ~/small_chatgpt_data/data:/app/data -v ~/small_chatgpt_data/checkpoints:/app/checkpoints -v ~/small_chatgpt_data/logs:/app/logs small-chatgpt:latest python src/training/train.py --data_path data/sample_text.txt --epochs 10"
```

## 详细功能说明

### Docker镜像构建

项目提供了两种Dockerfile：

1. **Dockerfile**：标准PyTorch镜像，包含所有必需依赖
2. **Dockerfile.optimized**：优化版本，使用`--no-cache-dir`减少镜像大小

```bash
# 构建标准镜像
docker build -t small-chatgpt:latest -f Dockerfile .

# 构建优化镜像
docker build -t small-chatgpt:optimized -f Dockerfile.optimized .
```

### 增量传输脚本 (incremental_transfer.sh)

这个脚本实现了Docker镜像的增量传输，大大减少更新时间：

```bash
# 运行增量传输
./incremental_transfer.sh
```

工作原理：
1. 在本地启动Docker Registry
2. 推送镜像到本地Registry
3. 通过SSH端口转发让远程服务器访问Registry
4. 远程拉取镜像（只传输变化的层）
5. 清理临时资源

### Docker远程训练脚本 (docker_remote_train.sh)

便捷的Docker训练脚本，提供以下功能：

- 创建必要的数据目录
- 运行Docker容器进行训练
- 支持GPU加速
- 自动挂载数据卷

```bash
# 使用默认参数启动训练
./docker_remote_train.sh

# 检查训练状态
ssh devgpu "docker ps"
```

### 测试脚本 (test_docker.sh)

测试Docker环境是否正常工作：

```bash
# 测试Docker环境
./test_docker.sh
```

## Docker命令详解

### 基本训练命令

```bash
# 完整的训练命令
ssh devgpu "docker run --gpus all \
  -v ~/small_chatgpt_data/data:/app/data \
  -v ~/small_chatgpt_data/checkpoints:/app/checkpoints \
  -v ~/small_chatgpt_data/logs:/app/logs \
  small-chatgpt:latest \
  python src/training/train.py --data_path data/sample_text.txt --epochs 10"
```

参数说明：
- `--gpus all`: 使用所有可用的GPU
- `-v`: 挂载数据卷，实现数据持久化
- `small-chatgpt:latest`: 使用的Docker镜像
- `python src/training/train.py`: 容器内执行的命令

### 交互式调试

```bash
# 启动交互式容器进行调试
ssh devgpu "docker run -it --gpus all \
  -v ~/small_chatgpt_data/data:/app/data \
  -v ~/small_chatgpt_data/checkpoints:/app/checkpoints \
  -v ~/small_chatgpt_data/logs:/app/logs \
  small-chatgpt:latest \
  /bin/bash"
```

### 查看训练日志

```bash
# 实时查看训练日志
ssh devgpu "docker logs -f <container_id>"

# 查看容器内的日志文件
ssh devgpu "docker exec <container_id> tail -f /app/logs/train_*.log"
```

## 数据管理

### 数据目录结构

```
~/small_chatgpt_data/
├── data/           # 训练数据
├── checkpoints/    # 模型检查点
└── logs/           # 训练日志
```

### 数据同步

```bash
# 将本地数据同步到远程服务器
rsync -avz data/ devgpu:~/small_chatgpt_data/data/

# 下载训练结果
rsync -avz devgpu:~/small_chatgpt_data/checkpoints/ checkpoints/
rsync -avz devgpu:~/small_chatgpt_data/logs/ logs/
```

## 性能优化

### 镜像优化

1. **使用优化版Dockerfile**：
   ```bash
   docker build -f Dockerfile.optimized -t small-chatgpt:latest .
   ```

2. **减少镜像层数**：
   - 合并RUN指令
   - 使用多阶段构建

3. **使用.dockerignore**：
   - 排除不必要的文件
   - 减少构建上下文

### 传输优化

1. **使用增量传输**：
   ```bash
   ./incremental_transfer.sh
   ```

2. **压缩传输**：
   ```bash
   docker save small-chatgpt:latest | gzip -1 | ssh devgpu "docker load"
   ```

### 训练优化

1. **GPU使用**：
   ```bash
   # 指定特定GPU
   docker run --gpus '"device=0"' ...
   
   # 使用多个GPU
   docker run --gpus all ...
   ```

2. **内存管理**：
   ```bash
   # 限制容器内存使用
   docker run --memory="16g" ...
   ```

## 故障排除

### Docker问题

1. **权限问题**：
   ```bash
   # 确保用户在docker组中
   ssh devgpu "sudo usermod -aG docker $USER"
   
   # 重新登录或重启docker服务
   ssh devgpu "newgrp docker"
   ```

2. **NVIDIA Container Toolkit**：
   ```bash
   # 检查NVIDIA Container Toolkit是否安装
   ssh devgpu "docker run --rm --gpus all nvidia/cuda:11.0-base nvidia-smi"
   ```

3. **镜像问题**：
   ```bash
   # 检查镜像是否存在
   ssh devgpu "docker images | grep small-chatgpt"
   
   # 清理无用镜像
   ssh devgpu "docker system prune -a"
   ```

### 训练问题

1. **数据路径错误**：
   ```bash
   # 检查数据目录是否存在
   ssh devgpu "ls -la ~/small_chatgpt_data/data/"
   
   # 检查容器内数据路径
   ssh devgpu "docker exec <container_id> ls -la /app/data/"
   ```

2. **GPU不可用**：
   ```bash
   # 检查GPU状态
   ssh devgpu "nvidia-smi"
   
   # 检查Docker GPU支持
   ssh devgpu "docker run --rm --gpus all nvidia/cuda:11.0-base nvidia-smi"
   ```

3. **内存不足**：
   ```bash
   # 监控GPU内存使用
   ssh devgpu "watch -n 1 nvidia-smi"
   
   # 减少批量大小
   python src/training/train.py --batch_size 8 ...
   ```

## 最佳实践

1. **版本管理**：
   - 为不同版本的镜像打标签
   - 保留重要版本的镜像

2. **资源监控**：
   - 定期检查GPU使用情况
   - 监控训练进度

3. **备份策略**：
   - 定期备份检查点和日志
   - 使用rsync进行增量备份

4. **安全考虑**：
   - 不要在镜像中包含敏感信息
   - 定期更新基础镜像

通过以上工具和指南，您可以轻松地利用Docker在远程GPU服务器上进行模型训练和推理，实现环境一致性和部署便利性。