import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import time
import argparse
from tqdm import tqdm

from src.model import GPT
from src.data import TextDataset, load_tokenizer, create_dataloader

class FineTuner:
    def __init__(self, model_path, tokenizer_path, device='cpu'):
        self.device = torch.device(device)
        self.tokenizer = load_tokenizer(tokenizer_path)
        
        # Load pre-trained model
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Extract model parameters
        model_params = checkpoint.get('model_params', {})
        
        # Create model with the same architecture as during pre-training
        self.model = GPT(
            vocab_size=self.tokenizer.get_vocab_size(),
            d_model=model_params.get('d_model', 256),
            num_heads=model_params.get('num_heads', 8),
            num_layers=model_params.get('num_layers', 4),
            d_ff=model_params.get('d_ff', 1024),
            max_len=model_params.get('max_len', 512),
            dropout=0.1  # Use dropout during fine-tuning
        ).to(self.device)
        
        # Load the pre-trained weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)
        
        print(f"Pre-trained model loaded from {model_path}")
        print(f"Tokenizer loaded from {tokenizer_path}")
        print(f"Using device: {self.device}")
    
    def fine_tune(self, train_loader, val_loader, num_epochs=5, lr=5e-5, save_dir='checkpoints'):
        """Fine-tune the model on specific task data"""
        # Use a smaller learning rate for fine-tuning
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=1, verbose=True
        )
        
        os.makedirs(save_dir, exist_ok=True)
        
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            start_time = time.time()
            
            # Training phase
            self.model.train()
            total_loss = 0
            progress_bar = tqdm(train_loader, desc=f"Fine-tuning Epoch {epoch+1}")
            
            for batch_idx, (input_ids, labels) in enumerate(progress_bar):
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                
                logits, _ = self.model(input_ids)
                
                loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                
                loss.backward()
                
                # Use smaller gradient clipping for fine-tuning
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                
                optimizer.step()
                
                total_loss += loss.item()
                progress_bar.set_postfix({'loss': loss.item()})
            
            train_loss = total_loss / len(train_loader)
            
            # Validation phase
            self.model.eval()
            val_loss = 0
            
            with torch.no_grad():
                for input_ids, labels in tqdm(val_loader, desc="Validation"):
                    input_ids = input_ids.to(self.device)
                    labels = labels.to(self.device)
                    
                    logits, _ = self.model(input_ids)
                    
                    loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            
            scheduler.step(val_loss)
            
            epoch_time = time.time() - start_time
            
            print(f"Epoch {epoch+1}/{num_epochs} - "
                  f"Train Loss: {train_loss:.4f}, "
                  f"Val Loss: {val_loss:.4f}, "
                  f"Time: {epoch_time:.2f}s")
            
            # Save the best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(save_dir, epoch, val_loss, is_best=True)
    
    def save_checkpoint(self, save_dir, epoch, val_loss, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'val_loss': val_loss,
            'is_fine_tuned': True,
        }
        
        filename = 'best_finetuned_model.pt' if is_best else f'finetuned_checkpoint_epoch_{epoch+1}.pt'
        filepath = os.path.join(save_dir, filename)
        
        torch.save(checkpoint, filepath)
        print(f"Saved fine-tuned checkpoint: {filepath}")

def prepare_conversation_data(file_path, tokenizer, max_length=256):
    """Prepare conversation data for fine-tuning"""
    conversations = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current_conversation = []
    for line in lines:
        line = line.strip()
        if line.startswith("User:"):
            if current_conversation:
                conversations.append(current_conversation)
                current_conversation = []
            current_conversation.append(("user", line[5:].strip()))
        elif line.startswith("Assistant:"):
            current_conversation.append(("assistant", line[10:].strip()))
    
    if current_conversation:
        conversations.append(current_conversation)
    
    # Convert to training examples
    examples = []
    for conversation in conversations:
        formatted_text = ""
        for speaker, text in conversation:
            if speaker == "user":
                formatted_text += f"User: {text}\nAssistant: "
            else:
                formatted_text += f"{text}\n"
        
        # Tokenize the formatted conversation
        tokenized = tokenizer.encode(formatted_text).ids
        
        # Split into chunks of max_length
        for i in range(0, len(tokenized), max_length):
            chunk = tokenized[i:i+max_length+1]
            if len(chunk) > 1:  # Ensure we have at least one input and one target
                examples.append(chunk)
    
    return examples

class ConversationDataset(torch.utils.data.Dataset):
    def __init__(self, examples):
        self.examples = examples
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        tokens = self.examples[idx]
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)
        return input_ids, labels

def main():
    parser = argparse.ArgumentParser(description='Fine-tune pre-trained GPT model')
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.pt',
                        help='Path to pre-trained model checkpoint')
    parser.add_argument('--tokenizer_path', type=str, default='checkpoints/tokenizer.json',
                        help='Path to tokenizer file')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to fine-tuning data')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='Directory to save fine-tuned model checkpoints')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for fine-tuning')
    parser.add_argument('--epochs', type=int, default=3,
                        help='Number of fine-tuning epochs')
    parser.add_argument('--lr', type=float, default=5e-5,
                        help='Learning rate for fine-tuning')
    parser.add_argument('--max_length', type=int, default=256,
                        help='Maximum sequence length')
    parser.add_argument('--conversation_format', action='store_true',
                        help='Data is in conversation format (User:/Assistant:)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use (cpu/cuda)')
    
    args = parser.parse_args()
    
    # Initialize fine-tuner
    fine_tuner = FineTuner(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        device=args.device
    )
    
    # Prepare dataset
    if args.conversation_format:
        examples = prepare_conversation_data(args.data_path, fine_tuner.tokenizer, args.max_length)
        dataset = ConversationDataset(examples)
    else:
        dataset = TextDataset(args.data_path, fine_tuner.tokenizer, max_length=args.max_length)
    
    # Split dataset into train and validation (90% train, 10% val)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = create_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = create_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Start fine-tuning
    fine_tuner.fine_tune(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        lr=args.lr,
        save_dir=args.save_dir
    )
    
    print("Fine-tuning completed!")

if __name__ == "__main__":
    main()