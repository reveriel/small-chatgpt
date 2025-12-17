#!/usr/bin/env python3
"""
模型结构可视化脚本
"""

import torch
import os
import sys
from src.model import GPT
from src.data import load_tokenizer

def visualize_model_structure(model_path=None):
    """
    可视化模型结构
    """
    # 加载tokenizer
    tokenizer_path = os.path.join(os.path.dirname(__file__), 'checkpoints', 'tokenizer.json')
    tokenizer = load_tokenizer(tokenizer_path)
    
    # 创建模型
    if model_path and os.path.exists(model_path):
        # 从检查点加载模型参数
        checkpoint = torch.load(model_path, map_location='cpu')
        model_params = checkpoint.get('model_params', {})
        
        model = GPT(
            vocab_size=model_params.get('vocab_size', tokenizer.get_vocab_size()),
            d_model=model_params.get('d_model', 256),
            num_heads=model_params.get('num_heads', 8),
            num_layers=model_params.get('num_layers', 4),
            d_ff=model_params.get('d_ff', 1024),
            max_len=model_params.get('max_length', 512),
            dropout=0.0
        )
        
        # 加载权重
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载模型: {model_path}")
    else:
        # 使用默认参数创建模型
        model = GPT(
            vocab_size=tokenizer.get_vocab_size(),
            d_model=256,
            num_heads=8,
            num_layers=4,
            d_ff=1024,
            max_len=512,
            dropout=0.1
        )
        print("使用默认参数创建模型")
    
    # 打印模型结构
    print("\n" + "="*80)
    print("模型结构")
    print("="*80)
    print(model)
    
    # 打印模型参数信息
    print("\n" + "="*80)
    print("模型参数信息")
    print("="*80)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")
    
    # 打印各层参数数量
    print("\n各层参数数量:")
    for name, param in model.named_parameters():
        print(f"{name}: {param.numel():,} ({list(param.shape)})")
    
    # 打印模型配置
    print("\n" + "="*80)
    print("模型配置")
    print("="*80)
    print(f"词汇表大小: {tokenizer.get_vocab_size()}")
    print(f"模型维度 (d_model): {model.d_model}")
    
    # 从检查点获取配置信息
    if model_path and os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')
        model_params = checkpoint.get('model_params', {})
        print(f"注意力头数 (num_heads): {model_params.get('num_heads', '未知')}")
        print(f"Transformer层数 (num_layers): {model_params.get('num_layers', '未知')}")
        print(f"前馈网络维度 (d_ff): {model_params.get('d_ff', '未知')}")
        print(f"最大序列长度 (max_len): {model_params.get('max_length', '未知')}")
        print(f"Dropout率: {model_params.get('dropout', '未知')}")
    else:
        print(f"注意力头数 (num_heads): 未知")
        print(f"Transformer层数 (num_layers): 未知")
        print(f"前馈网络维度 (d_ff): 未知")
        print(f"最大序列长度 (max_len): 未知")
        print(f"Dropout率: 未知")
    
    # 计算模型大小（MB）
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    model_size = (param_size + buffer_size) / 1024 / 1024
    print(f"\n模型大小: {model_size:.2f} MB")
    
    # 创建模型结构图（需要安装 torchviz）
    try:
        from torchviz import make_dot
        
        # 创建示例输入
        batch_size = 1
        seq_len = 10
        input_ids = torch.randint(0, tokenizer.get_vocab_size(), (batch_size, seq_len))
        
        # 前向传播
        output, _ = model(input_ids)
        
        # 创建可视化图
        dot = make_dot(output, params=dict(model.named_parameters()))
        dot.render(os.path.join(os.path.dirname(__file__), 'model_structure'), format='png', cleanup=True)
        print("\n模型结构图已保存为: model_structure.png")
    except ImportError:
        print("\n注意: 要生成模型结构图，请安装 torchviz:")
        print("pip install torchviz graphviz")
    
    return model

def analyze_attention_heads(model, model_path=None):
    """
    分析注意力头的结构
    """
    print("\n" + "="*80)
    print("注意力头分析")
    print("="*80)
    
    # 从检查点获取配置信息
    if model_path and os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')
        model_params = checkpoint.get('model_params', {})
        num_heads = model_params.get('num_heads', 8)
    else:
        num_heads = 8  # 默认值
    
    for i, block in enumerate(model.transformer_blocks):
        attention = block.attention
        d_model = attention.d_model
        d_k = d_model // num_heads
        
        print(f"\nTransformer Block {i+1}:")
        print(f"  注意力头数: {num_heads}")
        print(f"  每个头的维度: {d_k}")
        print(f"  总维度: {d_model}")
        print(f"  查询/键/值权重矩阵形状: {attention.w_q.weight.shape}")
        print(f"  输出权重矩阵形状: {attention.w_o.weight.shape}")

if __name__ == "__main__":
    # 设置环境变量
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONWARNINGS"] = "ignore::RuntimeWarning"
    
    # 检查是否提供了模型路径
    model_path = os.path.join(os.path.dirname(__file__), 'checkpoints', 'best_model.pt')
    
    # 可视化模型结构
    model = visualize_model_structure(model_path)
    
    # 分析注意力头
    analyze_attention_heads(model, model_path)