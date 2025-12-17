from flask import Flask, render_template, request, jsonify
import os
import sys
import torch

# Add the src directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.inference import Inference

app = Flask(__name__)

# Global variable to store the inference model
inference_model = None

def load_model():
    global inference_model
    model_path = os.path.join(os.path.dirname(__file__), '..', 'checkpoints', 'best_model.pt')
    tokenizer_path = os.path.join(os.path.dirname(__file__), '..', 'checkpoints', 'tokenizer.json')
    
    # Check if model files exist
    if not os.path.exists(model_path):
        print(f"Warning: Model file not found at {model_path}")
        return False
    
    if not os.path.exists(tokenizer_path):
        print(f"Warning: Tokenizer file not found at {tokenizer_path}")
        return False
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    inference_model = Inference(model_path, tokenizer_path, device)
    return True

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/generate', methods=['POST'])
def generate():
    data = request.json
    
    if not inference_model:
        return jsonify({'error': 'Model not loaded'}), 500
    
    prompt = data.get('prompt', '')
    max_length = data.get('max_length', 100)
    temperature = data.get('temperature', 1.0)
    top_k = data.get('top_k', None)
    top_p = data.get('top_p', None)
    do_sample = data.get('do_sample', True)
    repetition_penalty = data.get('repetition_penalty', 1.0)
    
    try:
        generated_text = inference_model.generate_text(
            prompt=prompt,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
            repetition_penalty=repetition_penalty
        )
        
        return jsonify({
            'prompt': prompt,
            'generated_text': generated_text
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/status')
def status():
    model_loaded = inference_model is not None
    return jsonify({
        'model_loaded': model_loaded,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    })

if __name__ == '__main__':
    # Try to load the model
    model_loaded = load_model()
    
    if model_loaded:
        print("Model loaded successfully!")
    else:
        print("Warning: Could not load model. The app will still run, but generation will fail.")
    
    app.run(debug=True, host='0.0.0.0', port=8080)