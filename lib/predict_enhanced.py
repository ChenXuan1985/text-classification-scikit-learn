import argparse
import pickle
import time
import os
import json
from typing import List, Dict, Optional


def load_model(model_path: str):
    with open(model_path, 'rb') as f:
        print(f"Loading model: {model_path}")
        start = time.perf_counter()
        model = pickle.load(f)
        print(f"Loaded in {time.perf_counter() - start:.4f}s")
        return model


def predict_single(model, text: str, top_k: int = 3) -> Dict:
    start = time.perf_counter()
    prediction = model.predict([text])[0]
    probs = model.predict_proba([text])[0]
    classes = model.classes_
    
    values = sorted([(classes[i], float(probs[i])) for i in range(len(classes))], 
                    key=lambda x: x[1], reverse=True)
    
    return {
        'text': text,
        'predicted': prediction,
        'confidence': float(probs[list(classes).index(prediction)]),
        'top_k': values[:top_k],
        'time': time.perf_counter() - start
    }


def predict_batch(model, texts: List[str], top_k: int = 3) -> List[Dict]:
    start = time.perf_counter()
    predictions = model.predict(texts)
    probs_all = model.predict_proba(texts)
    classes = model.classes_
    total_time = time.perf_counter() - start
    
    results = []
    for i, text in enumerate(texts):
        probs = probs_all[i]
        values = sorted([(classes[j], float(probs[j])) for j in range(len(classes))],
                        key=lambda x: x[1], reverse=True)
        results.append({
            'text': text,
            'predicted': predictions[i],
            'confidence': float(probs[list(classes).index(predictions[i])]),
            'top_k': values[:top_k]
        })
    
    print(f"Batch prediction: {len(texts)} texts in {total_time:.4f}s ({total_time/len(texts):.4f}s each)")
    return results


def print_result(result: Dict):
    text = result['text'][:80] + "..." if len(result['text']) > 80 else result['text']
    print(f"\nText: {text}")
    print(f"Predicted: {result['predicted']} (confidence: {result['confidence']:.4f})")
    print("Top predictions:")
    for label, prob in result['top_k']:
        print(f"  {label}: {prob:.4f}")


def interactive_mode(model, top_k: int):
    print("\n" + "=" * 50)
    print("Interactive Mode (type 'quit' to exit)")
    print("=" * 50)
    
    while True:
        try:
            txt = input("\nEnter text: ")
            if txt.lower() in ['quit', 'exit', 'q']:
                break
            if txt.strip():
                result = predict_single(model, txt, top_k)
                print_result(result)
        except KeyboardInterrupt:
            break
    print("\nExiting...")


def file_mode(model, input_file: str, output_file: Optional[str], top_k: int):
    with open(input_file, 'r', encoding='utf-8') as f:
        texts = [line.strip() for line in f if line.strip()]
    
    print(f"Loaded {len(texts)} texts from {input_file}")
    results = predict_batch(model, texts, top_k)
    
    for i, r in enumerate(results):
        print(f"\n[{i+1}/{len(results)}]")
        print_result(r)
    
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {output_file}")


def parse_args():
    parser = argparse.ArgumentParser(
        description='Enhanced prediction script.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", type=str, default="outputs/model.pkl", help="Model path")
    parser.add_argument("--text", type=str, help="Single text to predict")
    parser.add_argument("--input", type=str, help="Input file (one text per line)")
    parser.add_argument("--output", type=str, help="Output JSON file")
    parser.add_argument("--top-k", type=int, default=3, help="Top predictions to show")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    return parser.parse_args()


def main():
    args = parse_args()
    
    if not os.path.exists(args.model):
        print(f"Error: Model not found: {args.model}")
        print("Train a model first: python -m lib.train_enhanced --data data")
        return
    
    model = load_model(args.model)
    
    if args.interactive:
        interactive_mode(model, args.top_k)
    elif args.text:
        result = predict_single(model, args.text, args.top_k)
        print_result(result)
    elif args.input:
        output = args.output or args.input.replace('.txt', '_predictions.json')
        file_mode(model, args.input, output, args.top_k)
    else:
        interactive_mode(model, args.top_k)


if __name__ == "__main__":
    main()
