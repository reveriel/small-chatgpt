import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import json
import os

class TextDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        with open(file_path, 'r', encoding='utf-8') as f:
            self.text = f.read()
            
        self.tokenized_text = self.tokenizer.encode(self.text).ids
        
    def __len__(self):
        return len(self.tokenized_text) // self.max_length
    
    def __getitem__(self, idx):
        start_idx = idx * self.max_length
        end_idx = start_idx + self.max_length + 1
        
        if end_idx > len(self.tokenized_text):
            start_idx = len(self.tokenized_text) - self.max_length - 1
            end_idx = len(self.tokenized_text)
            
        tokens = self.tokenized_text[start_idx:end_idx]
        
        if len(tokens) < self.max_length + 1:
            tokens = tokens + [0] * (self.max_length + 1 - len(tokens))
            
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)
        
        return input_ids, labels

def train_tokenizer(file_path, vocab_size=30000, min_frequency=2):
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    trainer = BpeTrainer(
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"],
        vocab_size=vocab_size,
        min_frequency=min_frequency
    )
    tokenizer.pre_tokenizer = Whitespace()
    
    files = [file_path]
    tokenizer.train(files, trainer)
    
    return tokenizer

def save_tokenizer(tokenizer, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tokenizer.save(save_path)

def load_tokenizer(tokenizer_path):
    return Tokenizer.from_file(tokenizer_path)

def create_dataloader(dataset, batch_size=32, shuffle=True, num_workers=4):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )