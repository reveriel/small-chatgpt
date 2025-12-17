# 使用官方PyTorch镜像
FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

# 设置工作目录
WORKDIR /app

# 安装额外依赖
RUN pip install numpy matplotlib tqdm tokenizers

# 复制项目文件
COPY . .

# 设置环境变量
ENV PYTHONPATH=/app

# 暴露端口（如果需要）
EXPOSE 8000

# 默认命令
CMD ["python", "src/training/train.py", "--help"]