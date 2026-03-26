"""
Enhanced prediction module for text classification.
Supports interactive and batch prediction with detailed output.
"""

import os
import json
import pickle
import time
import argparse
from typing import List, Dict, Tuple, Optional
import numpy as np


def load_model(model_path: str):
    """Load trained model from file."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"Loading model from: {model_path}")
    start = time.perf_counter()
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    end = time.perf_counter()
    print(f"Model loaded in {end - start:0.4f} seconds")
    return model


def predict_single(model, text: str, top_k: int = 3) -> Dict:
    """
    Make prediction for a single text.
    
    Args:
        model: Trained model
        text: Input text
        top_k: Number of top predictions to return
        
    Returns:
        Dictionary with prediction results
    """
    start = time.perf_counter()
    
    # Get prediction
    prediction = model.predict([text])[0]
    
    # Get probabilities if available
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba([text])[0]
        classes = model.classes_
        
        # Sort by probability
        predictions = [(classes[i], float(probs[i])) for i in range(len(classes))]
        predictions.sort(key=lambda x: x[1], reverse=True)
    else:
        # For classifiers without predict_proba (e.g., LinearSVC)
        predictions = [(prediction, 1.0)]
    
    end = time.perf_counter()
    
    return {
        'text': text,
        'predicted_label': prediction,
        'top_predictions': predictions[:top_k],
        'prediction_time': round(end - start, 4)
    }


def predict_batch(model, texts: List[str], top_k: int = 3) -> List[Dict]:
    """
    Make predictions for multiple texts.
    
    Args:
        model: Trained model
        texts: List of input texts
        top_k: Number of top predictions to return
        
    Returns:
        List of prediction result dictionaries
    """
    start = time.perf_counter()
    
    # Batch prediction
    predictions = model.predict(texts)
    
    results = []
    for i, text in enumerate(texts):
        result = {
            'text': text[:100] + '...' if len(text) > 100 else text,  # Truncate for display
            'predicted_label': predictions[i],
            'top_predictions': [(predictions[i], 1.0)],
            'prediction_time': 0
        }
        results.append(result)
    
    # Get probabilities if available
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(texts)
        classes = model.classes_
        
        for i, result in enumerate(results):
            predictions_with_probs = [(classes[j], float(probs[i][j])) for j in range(len(classes))]
            predictions_with_probs.sort(key=lambda x: x[1], reverse=True)
            result['top_predictions'] = predictions_with_probs[:top_k]
    
    end = time.perf_counter()
    total_time = end - start
    
    # Update prediction times
    avg_time = total_time / len(texts)
    for result in results:
        result['prediction_time'] = round(avg_time, 4)
    
    return results


def format_prediction(result: Dict, show_text: bool = True) -> str:
    """Format prediction result as string."""
    lines = []
    
    if show_text:
        lines.append(f"Text: {result['text']}")
    
    lines.append(f"Predicted: {result['predicted_label']}")
    
    if len(result['top_predictions']) > 1:
        lines.append("Top predictions:")
        for label, prob in result['top_predictions']:
            lines.append(f"  {label}: {prob:.4f}")
    
    lines.append(f"Time: {result['prediction_time']:.4f}s")
    lines.append("-" * 40)
    
    return "\n".join(lines)


def interactive_predict(model, top_k: int = 3):
    """Run interactive prediction loop."""
    print("\n" + "=" * 60)
    print("INTERACTIVE PREDICTION MODE")
    print("=" * 60)
    print("Enter text to classify (or 'quit' to exit):")
    
    while True:
        try:
            text = input("\n> ")
            
            if text.lower() in ['quit', 'exit', 'q']:
                print("Exiting...")
                break
            
            if not text.strip():
                continue
            
            result = predict_single(model, text, top_k)
            print(format_prediction(result, show_text=False))
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")


def batch_predict_from_file(model, input_file: str, output_file: Optional[str] = None, top_k: int = 3):
    """
    Run batch prediction from input file.
    
    Args:
        model: Trained model
        input_file: Path to file with texts (one per line)
        output_file: Optional path to save results
        top_k: Number of top predictions
    """
    print(f"\nLoading texts from: {input_file}")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        texts = [line.strip() for line in f if line.strip()]
    
    print(f"Loaded {len(texts)} texts")
    
    # Run predictions
    results = predict_batch(model, texts, top_k)
    
    # Display results
    print("\n" + "=" * 60)
    print("BATCH PREDICTION RESULTS")
    print("=" * 60)
    
    for i, result in enumerate(results):
        print(f"\n[{i+1}/{len(results)}]")
        print(format_prediction(result))
    
    # Save results if output file specified
    if output_file:
        output_data = {
            'total_texts': len(texts),
            'predictions': results
        }
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {output_file}")


def quick_test(model, top_k: int = 3):
    """Run quick test with sample texts in different languages."""
    test_texts = {
        'en': "This is a simple test sentence in English.",
        'de': "Dies ist ein einfacher Testsatz auf Deutsch.",
        'fr': "Ceci est une phrase de test simple en français.",
        'es': "Esta es una oración de prueba simple en español.",
        'ja': "これは日本語の簡単なテスト文です。",
        'zh': "这是一个简单的中文测试句子。"
    }
    
    print("\n" + "=" * 60)
    print("QUICK TEST WITH SAMPLE TEXTS")
    print("=" * 60)
    
    for true_lang, text in test_texts.items():
        print(f"\nTrue language: {true_lang}")
        result = predict_single(model, text, top_k)
        print(format_prediction(result, show_text=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Enhanced text classification prediction')
    parser.add_argument('--model', type=str, default='output/model.pkl',
                        help='Path to trained model file')
    parser.add_argument('--mode', type=str, default='interactive',
                        choices=['interactive', 'batch', 'test'],
                        help='Prediction mode')
    parser.add_argument('--input', type=str,
                        help='Input file for batch prediction (one text per line)')
    parser.add_argument('--output', type=str,
                        help='Output file for batch prediction results')
    parser.add_argument('--top-k', type=int, default=3,
                        help='Number of top predictions to show')
    
    args = parser.parse_args()
    
    # Load model
    model = load_model(args.model)
    
    # Run prediction based on mode
    if args.mode == 'interactive':
        interactive_predict(model, args.top_k)
    elif args.mode == 'batch':
        if not args.input:
            print("Error: --input is required for batch mode")
        else:
            batch_predict_from_file(model, args.input, args.output, args.top_k)
    elif args.mode == 'test':
        quick_test(model, args.top_k)
