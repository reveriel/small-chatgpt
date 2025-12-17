import torch
import torch.nn as nn
import argparse
import os
import math
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.model import GPT
from src.data import TextDataset, load_tokenizer, create_dataloader

class ModelEvaluator:
    def __init__(self, model_path, tokenizer_path, device='cpu'):
        self.device = torch.device(device)
        self.tokenizer = load_tokenizer(tokenizer_path)
        
        # Load model checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Extract model parameters
        model_params = checkpoint.get('model_params', {})
        
        # Create model with the same architecture as during training
        self.model = GPT(
            vocab_size=self.tokenizer.get_vocab_size(),
            d_model=model_params.get('d_model', 256),
            num_heads=model_params.get('num_heads', 8),
            num_layers=model_params.get('num_layers', 4),
            d_ff=model_params.get('d_ff', 1024),
            max_len=model_params.get('max_len', 512),
            dropout=0.0  # No dropout during evaluation
        ).to(self.device)
        
        # Load the trained weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)
        
        print(f"Model loaded from {model_path}")
        print(f"Tokenizer loaded from {tokenizer_path}")
        print(f"Using device: {self.device}")
    
    def calculate_perplexity(self, data_loader):
        """Calculate perplexity on the given dataset"""
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for input_ids, labels in tqdm(data_loader, desc="Calculating perplexity"):
                input_ids = input_ids.to(self.device)
                labels = labels.to(self.device)
                
                # Get model outputs
                logits, _ = self.model(input_ids)
                
                # Calculate loss
                loss = self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                
                # Count non-padding tokens
                non_pad_tokens = (labels != 0).sum().item()
                
                total_loss += loss.item() * non_pad_tokens
                total_tokens += non_pad_tokens
        
        # Calculate average loss and perplexity
        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)
        
        return avg_loss, perplexity
    
    def evaluate_text_generation(self, prompts, max_length=100, temperature=1.0, top_k=None, top_p=None):
        """Evaluate text generation quality on given prompts"""
        results = []
        
        with torch.no_grad():
            for prompt in prompts:
                # Encode the prompt
                input_ids = self.tokenizer.encode(prompt).ids
                input_ids = torch.tensor([input_ids], dtype=torch.long).to(self.device)
                
                # Generate text
                output_ids = self.model.generate(
                    input_ids=input_ids,
                    max_length=max_length,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=True
                )
                
                # Decode the generated text
                generated_text = self.tokenizer.decode(output_ids[0].tolist())
                
                results.append({
                    'prompt': prompt,
                    'generated_text': generated_text
                })
        
        return results
    
    def evaluate_diversity(self, num_samples=100, prompt="人工智能", max_length=50):
        """Evaluate diversity of generated texts"""
        generated_texts = []
        
        with torch.no_grad():
            for _ in tqdm(range(num_samples), desc="Generating samples for diversity evaluation"):
                # Encode the prompt
                input_ids = self.tokenizer.encode(prompt).ids
                input_ids = torch.tensor([input_ids], dtype=torch.long).to(self.device)
                
                # Generate text
                output_ids = self.model.generate(
                    input_ids=input_ids,
                    max_length=max_length,
                    temperature=1.0,
                    do_sample=True
                )
                
                # Decode the generated text
                generated_text = self.tokenizer.decode(output_ids[0].tolist())
                generated_texts.append(generated_text)
        
        # Calculate diversity metrics
        unique_texts = set(generated_texts)
        diversity_ratio = len(unique_texts) / len(generated_texts)
        
        # Calculate average pairwise similarity (simplified as unique n-gram ratio)
        total_ngrams = 0
        unique_ngrams = set()
        
        for text in generated_texts:
            words = text.split()
            for i in range(len(words) - 1):
                ngram = ' '.join(words[i:i+2])  # 2-grams
                total_ngrams += 1
                unique_ngrams.add(ngram)
        
        ngram_diversity = len(unique_ngrams) / total_ngrams if total_ngrams > 0 else 0
        
        return {
            'diversity_ratio': diversity_ratio,
            'ngram_diversity': ngram_diversity,
            'total_samples': num_samples,
            'unique_texts': len(unique_texts)
        }

def main():
    parser = argparse.ArgumentParser(description='Evaluate trained GPT model')
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.pt',
                        help='Path to trained model checkpoint')
    parser.add_argument('--tokenizer_path', type=str, default='checkpoints/tokenizer.json',
                        help='Path to tokenizer file')
    parser.add_argument('--data_path', type=str, default='data/sample_text.txt',
                        help='Path to evaluation data')
    parser.add_argument('--max_length', type=int, default=128,
                        help='Maximum sequence length')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use (cpu/cuda)')
    parser.add_argument('--calc_perplexity', action='store_true',
                        help='Calculate perplexity on evaluation data')
    parser.add_argument('--eval_generation', action='store_true',
                        help='Evaluate text generation quality')
    parser.add_argument('--eval_diversity', action='store_true',
                        help='Evaluate diversity of generated texts')
    parser.add_argument('--num_samples', type=int, default=100,
                        help='Number of samples for diversity evaluation')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = ModelEvaluator(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        device=args.device
    )
    
    # Calculate perplexity
    if args.calc_perplexity:
        print("\nCalculating perplexity...")
        dataset = TextDataset(args.data_path, evaluator.tokenizer, max_length=args.max_length)
        data_loader = create_dataloader(dataset, batch_size=args.batch_size, shuffle=False)
        
        avg_loss, perplexity = evaluator.calculate_perplexity(data_loader)
        
        print(f"Average Loss: {avg_loss:.4f}")
        print(f"Perplexity: {perplexity:.4f}")
    
    # Evaluate text generation
    if args.eval_generation:
        print("\nEvaluating text generation...")
        prompts = [
            "人工智能是",
            "机器学习的应用包括",
            "自然语言处理可以",
            "深度学习的优势在于",
            "未来科技的发展方向是"
        ]
        
        results = evaluator.evaluate_text_generation(prompts, max_length=100)
        
        for result in results:
            print(f"\nPrompt: {result['prompt']}")
            print(f"Generated: {result['generated_text']}")
    
    # Evaluate diversity
    if args.eval_diversity:
        print("\nEvaluating diversity...")
        diversity_results = evaluator.evaluate_diversity(
            num_samples=args.num_samples,
            prompt="人工智能",
            max_length=50
        )
        
        print(f"Diversity Ratio: {diversity_results['diversity_ratio']:.4f}")
        print(f"N-gram Diversity: {diversity_results['ngram_diversity']:.4f}")
        print(f"Unique Texts: {diversity_results['unique_texts']}/{diversity_results['total_samples']}")

if __name__ == "__main__":
    main()