import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .positional_encoding import PositionalEncoding
from .transformer_block import TransformerBlock

class GPT(nn.Module):
    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6, d_ff=2048, 
                 max_len=512, dropout=0.1):
        super(GPT, self).__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len)
        
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout) 
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        
        self._init_weights()
        
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                
    def create_causal_mask(self, seq_len):
        mask = torch.tril(torch.ones(seq_len, seq_len))
        return mask
        
    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_len = input_ids.shape
        
        if attention_mask is None:
            attention_mask = self.create_causal_mask(seq_len).unsqueeze(0).expand(batch_size, -1, -1)
            attention_mask = attention_mask.to(input_ids.device)
        
        token_embeddings = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        position_embeddings = self.positional_encoding(token_embeddings)
        
        x = self.dropout(token_embeddings + position_embeddings)
        
        attention_weights = []
        for transformer_block in self.transformer_blocks:
            x, attn_weights = transformer_block(x, attention_mask)
            attention_weights.append(attn_weights)
            
        x = self.ln_f(x)
        logits = self.head(x)
        
        return logits, attention_weights
    
    def generate(self, input_ids, max_length=100, temperature=1.0, top_k=None, top_p=None, 
                 do_sample=True, repetition_penalty=1.0):
        self.eval()
        with torch.no_grad():
            batch_size = input_ids.shape[0]
            current_length = input_ids.shape[1]
            
            for _ in range(max_length - current_length):
                logits, _ = self.forward(input_ids)
                
                next_token_logits = logits[:, -1, :] / temperature
                
                if repetition_penalty != 1.0:
                    for token_id in set(input_ids.view(-1).tolist()):
                        next_token_logits[:, token_id] /= repetition_penalty
                
                if top_k is not None:
                    top_k = min(top_k, next_token_logits.size(-1))
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = float('-inf')
                
                if top_p is not None and top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    next_token_logits[indices_to_remove] = float('-inf')
                
                probs = F.softmax(next_token_logits, dim=-1)
                
                if do_sample:
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(probs, dim=-1, keepdim=True)
                
                input_ids = torch.cat([input_ids, next_token], dim=1)
                
                if next_token.item() == 2:  # Assuming 2 is the EOS token
                    break
                    
        return input_ids