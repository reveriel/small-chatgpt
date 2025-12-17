#!/bin/bash
# Docker远程训练脚本

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

# 获取本机IP
LOCAL_IP=$(ifconfig | grep "inet " | grep -v 127.0.0.1 | head -1 | awk '{print $2}')
PROXY_PORT="8080"

# 检查SSH连接
check_ssh() {
    print_info "检查SSH连接到 devgpu..."
    if ssh devgpu "echo 'SSH连接成功'" > /dev/null 2>&1; then
        print_info "SSH连接正常"
    else
        print_error "无法连接到 devgpu，请检查SSH配置"
        exit 1
    fi
}

# 检查远程Docker
check_remote_docker() {
    print_info "检查远程Docker环境..."
    if ssh devgpu "docker --version" > /dev/null 2>&1; then
        print_info "远程Docker已安装"
    else
        print_error "远程Docker未安装，请先安装Docker"
        exit 1
    fi
    
    if ssh devgpu "docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu20.04 nvidia-smi" > /dev/null 2>&1; then
        print_info "远程Docker支持GPU"
    else
        print_warning "远程Docker不支持GPU，将使用CPU模式"
    fi
}

# 构建Docker镜像
build_docker_image() {
    print_info "构建Docker镜像..."
    
    # 创建临时目录
    ssh devgpu "mkdir -p ~/docker_build"
    
    # 同步Docker相关文件
    print_info "同步Docker文件到远程服务器..."
    rsync -avz Dockerfile requirements.txt src/ devgpu:~/docker_build/
    
    # 在远程服务器上构建镜像
    ssh devgpu "cd ~/docker_build && docker build -t small-chatgpt:latest ."
}

# 运行Docker容器进行训练
docker_train() {
    print_info "开始Docker容器训练..."
    
    # 设置训练参数
    EPOCHS=${1:-10}
    BATCH_SIZE=${2:-32}
    LEARNING_RATE=${3:-3e-4}
    
    # 创建数据目录
    ssh devgpu "mkdir -p ~/small_chatgpt_data/{data,checkpoints,logs}"
    
    # 运行Docker容器进行训练
    ssh devgpu "docker run --rm --gpus all \
        -v ~/small_chatgpt_data/data:/app/data \
        -v ~/small_chatgpt_data/checkpoints:/app/checkpoints \
        -v ~/small_chatgpt_data/logs:/app/logs \
        small-chatgpt:latest \
        python src/training/train.py --epochs $EPOCHS --batch_size $BATCH_SIZE --learning_rate $LEARNING_RATE --device cuda"
}

# 运行Docker容器进行推理
docker_infer() {
    print_info "开始Docker容器推理..."
    
    # 运行Docker容器进行推理
    ssh devgpu "docker run --rm --gpus all \
        -v ~/small_chatgpt_data/checkpoints:/app/checkpoints \
        small-chatgpt:latest \
        python src/inference/generate.py"
}

# 同步结果
sync_results() {
    print_info "同步训练结果到本地..."
    mkdir -p ./checkpoints ./logs
    rsync -avz devgpu:~/small_chatgpt_data/checkpoints/ ./checkpoints/
    rsync -avz devgpu:~/small_chatgpt_data/logs/ ./logs/
}

# 显示帮助信息
show_help() {
    echo "Docker远程GPU训练脚本"
    echo ""
    echo "用法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  build              - 构建Docker镜像"
    echo "  train [epochs] [batch_size] [lr] - 开始Docker训练"
    echo "  infer              - 开始Docker推理"
    echo "  sync               - 同步结果到本地"
    echo "  check              - 检查系统状态"
    echo "  help               - 显示此帮助信息"
    echo ""
    echo "示例:"
    echo "  $0 build           # 构建Docker镜像"
    echo "  $0 train 10 32 3e-4  # 训练10个epoch，批次大小32，学习率3e-4"
    echo "  $0 infer           # 运行推理"
    echo "  $0 sync            # 同步结果"
}

# 主菜单
main_menu() {
    echo "=========================================="
    echo "Docker远程GPU训练脚本"
    echo "=========================================="
    echo "1. 检查系统状态"
    echo "2. 构建Docker镜像"
    echo "3. 开始Docker训练"
    echo "4. 开始Docker推理"
    echo "5. 同步结果到本地"
    echo "6. 退出"
    echo "=========================================="
    
    read -p "请输入选项 (1-6): " choice
    
    case $choice in
        1)
            check_ssh
            check_remote_docker
            ;;
        2)
            check_ssh
            build_docker_image
            ;;
        3)
            read -p "训练轮数 (默认10): " epochs
            read -p "批次大小 (默认32): " batch_size
            read -p "学习率 (默认3e-4): " learning_rate
            
            epochs=${epochs:-10}
            batch_size=${batch_size:-32}
            learning_rate=${learning_rate:-3e-4}
            
            docker_train $epochs $batch_size $learning_rate
            ;;
        4)
            docker_infer
            ;;
        5)
            sync_results
            ;;
        6)
            print_info "退出脚本"
            exit 0
            ;;
        *)
            print_error "无效选项"
            ;;
    esac
}

# 命令行参数处理
case "${1:-}" in
    build)
        check_ssh
        build_docker_image
        ;;
    train)
        check_ssh
        docker_train "${2:-10}" "${3:-32}" "${4:-3e-4}"
        ;;
    infer)
        check_ssh
        docker_infer
        ;;
    sync)
        sync_results
        ;;
    check)
        check_ssh
        check_remote_docker
        ;;
    help|--help|-h)
        show_help
        ;;
    "")
        while true; do
            main_menu
            echo ""
        done
        ;;
    *)
        print_error "未知选项: $1"
        show_help
        exit 1
        ;;
esac