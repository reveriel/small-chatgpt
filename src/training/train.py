import os
# 设置环境变量避免多进程警告
os.environ["PYTHONWARNINGS"] = "ignore::RuntimeWarning"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time
import argparse
from tqdm import tqdm

from src.model import GPT
from src.data import TextDataset, train_tokenizer, save_tokenizer, load_tokenizer, create_dataloader

class Trainer:
    def __init__(self, model, train_loader, val_loader, optimizer, scheduler, device, save_dir, model_params):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = save_dir
        self.model_params = model_params
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)
        
        os.makedirs(save_dir, exist_ok=True)
        
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch_idx, (input_ids, labels) in enumerate(progress_bar):
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            logits, _ = self.model(input_ids)
            
            loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
            
        return total_loss / len(self.train_loader)
    
    def validate(self):
        self.model.eval()
        total_loss = 0
        progress_bar = tqdm(self.val_loader, desc="Validation")
        
        with torch.no_grad():
            for input_ids, labels in progress_bar:
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)
                
                logits, _ = self.model(input_ids)
                
                loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                
                total_loss += loss.item()
                progress_bar.set_postfix({'val_loss': loss.item()})
                
        return total_loss / len(self.val_loader)
    
    def train(self, num_epochs):
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            start_time = time.time()
            
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            self.scheduler.step(val_loss)
            
            epoch_time = time.time() - start_time
            
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, "
                  f"Val Loss: {val_loss:.4f}, "
                  f"Time: {epoch_time:.2f}s")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss, is_best=True)
            
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch, val_loss, is_best=False)
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'model_params': self.model_params
        }
        
        filename = 'best_model.pt' if is_best else f'checkpoint_epoch_{epoch+1}.pt'
        filepath = os.path.join(self.save_dir, filename)
        
        torch.save(checkpoint, filepath)
        print(f"Saved checkpoint: {filepath}")

def main():
    parser = argparse.ArgumentParser(description='Train GPT model')
    parser.add_argument('--data_path', type=str, default='data/sample_text.txt',
                        help='Path to training data')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='Directory to save model checkpoints')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Learning rate')
    parser.add_argument('--max_length', type=int, default=128,
                        help='Maximum sequence length')
    parser.add_argument('--d_model', type=int, default=256,
                        help='Model dimension')
    parser.add_argument('--num_heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=4,
                        help='Number of transformer layers')
    parser.add_argument('--d_ff', type=int, default=1024,
                        help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')
    parser.add_argument('--vocab_size', type=int, default=10000,
                        help='Vocabulary size')
    parser.add_argument('--train_tokenizer', action='store_true',
                        help='Whether to train a new tokenizer')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Train or load tokenizer
    tokenizer_path = os.path.join(args.save_dir, 'tokenizer.json')
    if args.train_tokenizer or not os.path.exists(tokenizer_path):
        print("Training tokenizer...")
        tokenizer = train_tokenizer(args.data_path, vocab_size=args.vocab_size)
        save_tokenizer(tokenizer, tokenizer_path)
    else:
        print("Loading tokenizer...")
        tokenizer = load_tokenizer(tokenizer_path)
    
    vocab_size = tokenizer.get_vocab_size()
    print(f"Vocabulary size: {vocab_size}")
    
    # Create datasets and dataloaders
    dataset = TextDataset(args.data_path, tokenizer, max_length=args.max_length)
    
    # Split dataset into train and validation (90% train, 10% val)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = create_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = create_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    model = GPT(
        vocab_size=vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        max_len=args.max_length,
        dropout=args.dropout
    ).to(device)
    
    # Save model parameters for checkpointing
    model_params = {
        'vocab_size': vocab_size,
        'd_model': args.d_model,
        'num_heads': args.num_heads,
        'num_layers': args.num_layers,
        'd_ff': args.d_ff,
        'max_length': args.max_length,
        'dropout': args.dropout
    }
    
    # Create optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, verbose=True
    )
    
    # Create trainer and start training
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_dir=args.save_dir,
        model_params=model_params
    )
    
    trainer.train(args.epochs)

if __name__ == "__main__":
    main()