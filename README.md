# ChatGPT 克隆版

这是一个从零开始构建的ChatGPT克隆项目，使用PyTorch实现了完整的Transformer架构，并提供了训练和推理功能。

## 项目结构

```
small_chatgpt/
├── src/
│   ├── model/              # 模型架构实现
│   │   ├── attention.py    # 多头注意力机制
│   │   ├── feedforward.py  # 前馈神经网络
│   │   ├── positional_encoding.py  # 位置编码
│   │   ├── transformer_block.py    # Transformer块
│   │   └── gpt.py          # GPT模型实现
│   ├── data/               # 数据处理
│   │   └── dataset.py     # 数据集和分词器
│   ├── training/           # 训练相关
│   │   └── train.py        # 训练脚本
│   └── inference/          # 推理相关
│       └── generate.py     # 推理脚本
├── web/                    # Web界面
│   ├── app.py             # Flask应用
│   ├── templates/         # HTML模板
│   └── static/           # 静态文件
├── data/                  # 训练数据
├── checkpoints/           # 模型检查点
└── venv/                  # 虚拟环境
```

## 安装说明

### 方式一：本地安装

1. 克隆项目并进入目录：
```bash
cd small_chatgpt
```

2. 创建并激活虚拟环境：
```bash
python3 -m venv venv
source venv/bin/activate  # 在Windows上使用 venv\Scripts\activate
```

3. 安装依赖：
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install tokenizers tqdm flask

# 注意：如果遇到NumPy版本兼容性问题，请运行：
pip install "numpy<2"
```

**重要提示**：如果看到关于NumPy 2.0与PyTorch兼容性的警告，请确保安装NumPy 1.x版本：
```bash
source venv/bin/activate
pip install "numpy<2"
```

**Tokenizers 并行警告**：如果看到关于 `TOKENIZERS_PARALLELISM` 的警告，这是因为 tokenizers 库在多进程环境下的并行处理问题。可以通过以下方式解决：
```bash
export TOKENIZERS_PARALLELISM=false
```

**多进程 RuntimeWarning**：训练过程中可能会看到关于 `RuntimeWarning: 'src.training.train' found in sys.modules` 的警告。这是因为 PyTorch 的 DataLoader 使用多进程导致的，不影响训练功能。可以通过以下方式抑制：
```bash
export PYTHONWARNINGS="ignore::RuntimeWarning"
```

或者在我们的启动脚本 `run.sh` 中已经自动设置了这些环境变量。

### 方式二：Docker部署（推荐）

1. 构建Docker镜像：
```bash
docker build -t small-chatgpt:latest .
```

2. 本地运行测试：
```bash
# 测试Python环境
docker run --rm small-chatgpt:latest python --version

# 测试训练脚本
docker run --rm small-chatgpt:latest python src/training/train.py --help
```

3. 传输到远程服务器（支持增量传输）：
```bash
# 首次传输（完整镜像）
docker save small-chatgpt:latest | gzip -1 | ssh your-server "docker load"

# 或使用增量传输脚本（推荐）
./incremental_transfer.sh
```

4. 远程服务器运行：
```bash
# 创建数据目录
ssh your-server "mkdir -p ~/small_chatgpt_data/{data,checkpoints,logs}"

# 运行训练（带GPU支持）
ssh your-server "docker run --runtime=nvidia -v ~/small_chatgpt_data/data:/app/data -v ~/small_chatgpt_data/checkpoints:/app/checkpoints -v ~/small_chatgpt_data/logs:/app/logs small-chatgpt:latest python src/training/train.py --data_path data/sample_text.txt --epochs 10"

# 或使用GPU训练脚本（推荐）
./docker_gpu_train.sh --data_path data/sample_text.txt --epochs 10
```

**Docker优势**：
- 环境一致性，避免依赖问题
- 支持GPU加速训练
- 增量传输，节省带宽和时间
- 易于部署和扩展

## 使用说明

### 1. 准备训练数据

将您的训练文本数据放在 `data/` 目录下。项目已包含一个示例文件 `data/sample_text.txt`。

### 2. 训练模型

运行以下命令开始训练：

```bash
# 使用启动脚本（推荐）
./run.sh
# 选择选项1

# 或者直接运行
python -m src.training.train --data_path data/sample_text.txt --train_tokenizer --epochs 10
```

可用的训练参数：
- `--data_path`: 训练数据路径
- `--save_dir`: 模型保存目录
- `--batch_size`: 批量大小
- `--epochs`: 训练轮数
- `--lr`: 学习率
- `--max_length`: 最大序列长度
- `--d_model`: 模型维度
- `--num_heads`: 注意力头数
- `--num_layers`: Transformer层数
- `--d_ff`: 前馈网络维度
- `--dropout`: Dropout率
- `--vocab_size`: 词汇表大小
- `--train_tokenizer`: 是否训练新的分词器

### 3. 使用模型进行推理

#### 命令行推理

```bash
# 使用启动脚本（推荐）
./run.sh
# 选择选项2

# 或者直接运行
# 单次生成
python -m src.inference.generate --prompt "人工智能是什么？" --max_length 100

# 交互模式
python -m src.inference.generate --interactive
```

#### Web界面

启动Web服务器：

```bash
# 使用启动脚本（推荐）
./run.sh
# 选择选项3

# 或者直接运行
python -m web.app
```

然后在浏览器中访问 `http://localhost:5000`

### 4. 模型评估

评估训练好的模型：

```bash
# 计算困惑度和评估生成质量
python -m src.evaluation.evaluate --calc_perplexity --eval_generation --eval_diversity

# 仅计算困惑度
python -m src.evaluation.evaluate --calc_perplexity

# 仅评估生成质量
python -m src.evaluation.evaluate --eval_generation

# 仅评估多样性
python -m src.evaluation.evaluate --eval_diversity --num_samples 200
```

### 5. 模型微调

使用特定任务数据微调预训练模型：

```bash
# 使用对话数据微调
python -m src.fine_tuning.finetune --data_path data/conversation_examples.txt --conversation_format --epochs 3

# 使用普通文本数据微调
python -m src.fine_tuning.finetune --data_path your_data.txt --epochs 5
```

### 6. 使用启动脚本

使用提供的启动脚本简化操作：

```bash
chmod +x run.sh
./run.sh
```

然后选择相应的操作：
1. 训练模型
2. 命令行推理
3. 启动Web界面
4. 模型评估
5. 微调模型
6. 退出

## 模型架构

本项目实现了以下核心组件：

1. **多头注意力机制**：允许模型同时关注不同位置的信息
2. **位置编码**：为序列中的每个位置提供位置信息
3. **Transformer块**：包含自注意力和前馈网络的基本构建块
4. **GPT模型**：完整的生成式预训练Transformer架构

## 训练技巧

1. **数据质量**：确保训练数据质量高且多样化
2. **超参数调整**：根据数据集大小和计算资源调整模型大小和训练参数
3. **正则化**：使用dropout和权重衰减防止过拟合
4. **学习率调度**：使用学习率调度器提高训练稳定性

## 注意事项

1. 训练大型语言模型需要大量计算资源，建议在GPU上进行训练
2. 如果使用CPU训练，建议减小模型大小和批量大小
3. 训练过程可能需要较长时间，取决于数据集大小和模型复杂度

## 扩展功能

1. **模型评估**：添加困惑度等评估指标
2. **微调功能**：实现特定任务的微调
3. **多模态支持**：扩展到图像和文本的多模态模型
4. **分布式训练**：支持多GPU训练

## 许可证

本项目仅供学习和研究使用。