import torch
import argparse
import os
from src.model import GPT
from src.data import load_tokenizer

class Inference:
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
            max_len=model_params.get('max_length', 512),  # Changed from max_len to max_length
            dropout=0.0  # No dropout during inference
        ).to(self.device)
        
        # Load the trained weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Model loaded from {model_path}")
        print(f"Tokenizer loaded from {tokenizer_path}")
        print(f"Using device: {self.device}")
    
    def generate_text(self, prompt, max_length=100, temperature=1.0, top_k=None, top_p=None, 
                      do_sample=True, repetition_penalty=1.0):
        # Encode the prompt
        input_ids = self.tokenizer.encode(prompt).ids
        input_ids = torch.tensor([input_ids], dtype=torch.long).to(self.device)
        
        # Generate text
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=input_ids,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty
            )
        
        # Decode the generated text
        generated_text = self.tokenizer.decode(output_ids[0].tolist())
        
        return generated_text
    
    def interactive_mode(self):
        print("Starting interactive mode. Type 'exit' to quit.")
        print("You can adjust generation parameters with the following commands:")
        print("  !temp <value> - Set temperature (0.1-2.0)")
        print("  !top_k <value> - Set top_k (0 to disable)")
        print("  !top_p <value> - Set top_p (0.0-1.0, 0.0 to disable)")
        print("  !max_len <value> - Set maximum generation length")
        print("  !sample <on|off> - Enable/disable sampling")
        print("  !rep_pen <value> - Set repetition penalty (1.0-2.0)")
        
        # Default generation parameters
        temperature = 1.0
        top_k = None
        top_p = None
        max_length = 100
        do_sample = True
        repetition_penalty = 1.0
        
        while True:
            user_input = input("\nYou: ")
            
            if user_input.lower() == 'exit':
                break
                
            # Check for parameter commands
            if user_input.startswith('!'):
                try:
                    parts = user_input[1:].split()
                    cmd = parts[0].lower()
                    
                    if cmd == 'temp' and len(parts) > 1:
                        temperature = float(parts[1])
                        print(f"Temperature set to {temperature}")
                    elif cmd == 'top_k' and len(parts) > 1:
                        top_k = int(parts[1]) if parts[1] != '0' else None
                        print(f"Top-k set to {top_k}")
                    elif cmd == 'top_p' and len(parts) > 1:
                        top_p = float(parts[1]) if parts[1] != '0' else None
                        print(f"Top-p set to {top_p}")
                    elif cmd == 'max_len' and len(parts) > 1:
                        max_length = int(parts[1])
                        print(f"Max length set to {max_length}")
                    elif cmd == 'sample' and len(parts) > 1:
                        do_sample = parts[1].lower() == 'on'
                        print(f"Sampling set to {do_sample}")
                    elif cmd == 'rep_pen' and len(parts) > 1:
                        repetition_penalty = float(parts[1])
                        print(f"Repetition penalty set to {repetition_penalty}")
                    else:
                        print("Unknown command or missing parameter")
                except (ValueError, IndexError):
                    print("Invalid command format")
                
                continue
            
            # Generate response
            response = self.generate_text(
                prompt=user_input,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty
            )
            
            print(f"\nModel: {response}")

def main():
    parser = argparse.ArgumentParser(description='Generate text with trained GPT model')
    parser.add_argument('--model_path', type=str, default='checkpoints/best_model.pt',
                        help='Path to trained model checkpoint')
    parser.add_argument('--tokenizer_path', type=str, default='checkpoints/tokenizer.json',
                        help='Path to tokenizer file')
    parser.add_argument('--prompt', type=str, default='',
                        help='Prompt for text generation')
    parser.add_argument('--max_length', type=int, default=100,
                        help='Maximum length of generated text')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Sampling temperature (0.1-2.0)')
    parser.add_argument('--top_k', type=int, default=None,
                        help='Top-k sampling (0 to disable)')
    parser.add_argument('--top_p', type=float, default=None,
                        help='Top-p sampling (0.0-1.0, 0.0 to disable)')
    parser.add_argument('--no_sample', action='store_true',
                        help='Disable sampling and use greedy decoding')
    parser.add_argument('--repetition_penalty', type=float, default=1.0,
                        help='Repetition penalty (1.0-2.0)')
    parser.add_argument('--interactive', action='store_true',
                        help='Run in interactive mode')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use (cpu/cuda)')
    
    args = parser.parse_args()
    
    # Initialize inference
    inference = Inference(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        device=args.device
    )
    
    if args.interactive:
        inference.interactive_mode()
    else:
        if not args.prompt:
            print("Please provide a prompt with --prompt or use --interactive mode")
            return
        
        # Generate text
        generated_text = inference.generate_text(
            prompt=args.prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            do_sample=not args.no_sample,
            repetition_penalty=args.repetition_penalty
        )
        
        print(f"Prompt: {args.prompt}")
        print(f"Generated: {generated_text}")

if __name__ == "__main__":
    main()