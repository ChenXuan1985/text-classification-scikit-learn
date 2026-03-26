"""Enhanced prediction script for text classification."""
import argparse
import pickle
import time
from typing import List, Tuple, Dict, Any


def load_model(model_path: str = "results/model.pkl") -> Any:
    """Load trained model from file."""
    print(f"Loading model from: {model_path}")
    start_time = time.perf_counter()

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    load_time = time.perf_counter() - start_time
    print(f"Model loaded in {load_time:.4f} seconds")
    return model


def predict_single(model: Any, text: str, show_probabilities: bool = True,
                   top_n: int = 3) -> Tuple[str, List[Tuple[str, float]]]:
    """
    Predict language for a single text.

    Args:
        model: Trained classifier model
        text: Input text to classify
        show_probabilities: Whether to show probability scores
        top_n: Number of top predictions to show

    Returns:
        Tuple of (predicted_label, list of (label, probability) tuples)
    """
    start_time = time.perf_counter()

    # Make prediction
    prediction = model.predict([text])[0]

    # Get probabilities
    probs = []
    if show_probabilities and hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba([text])[0]
        classes = model.classes_

        # Sort by probability
        prob_list = [(classes[i], float(probabilities[i])) for i in range(len(classes))]
        prob_list.sort(key=lambda x: x[1], reverse=True)
        probs = prob_list[:top_n]

    pred_time = time.perf_counter() - start_time

    # Print results
    print("\n" + "-" * 60)
    print(f"Input text: {text}")
    print("-" * 60)
    print(f"Prediction: {prediction}")

    if probs:
        print("\nTop probabilities:")
        for label, prob in probs:
            print(f"  {label}: {prob:.4f}")

    print(f"\nPrediction time: {pred_time:.4f} seconds")
    print("-" * 60)

    return prediction, probs


def predict_batch(model: Any, texts: List[str], show_progress: bool = True) -> List[str]:
    """
    Predict language for a batch of texts.

    Args:
        model: Trained classifier model
        texts: List of texts to classify
        show_progress: Whether to show progress

    Returns:
        List of predicted labels
    """
    print(f"\nPredicting {len(texts)} texts...")
    start_time = time.perf_counter()

    predictions = model.predict(texts)

    pred_time = time.perf_counter() - start_time
    print(f"Batch prediction completed in {pred_time:.4f} seconds")
    print(f"Average time per text: {pred_time / len(texts):.6f} seconds")

    return predictions.tolist()


def predict_from_file(model: Any, input_path: str, output_path: str = None) -> List[Dict]:
    """
    Predict from a file with one text per line.

    Args:
        model: Trained classifier model
        input_path: Path to input file (one text per line)
        output_path: Optional path to save results

    Returns:
        List of dictionaries with text and prediction
    """
    print(f"\nReading input from: {input_path}")

    with open(input_path, 'r', encoding='utf-8') as f:
        texts = [line.strip() for line in f if line.strip()]

    if not texts:
        print("Warning: No valid text found in input file")
        return []

    predictions = predict_batch(model, texts)

    results = []
    for text, pred in zip(texts, predictions):
        results.append({"text": text, "prediction": pred})

    # Save to file if output path is provided
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            for result in results:
                f.write(f"{result['text']}\t{result['prediction']}\n")
        print(f"Results saved to: {output_path}")

    # Print summary
    print("\nPrediction Summary:")
    from collections import Counter
    pred_counts = Counter(predictions)
    for label, count in sorted(pred_counts.items()):
        print(f"  {label}: {count} ({count / len(predictions):.1%})")

    return results


def interactive_mode(model):
    """Interactive prediction mode."""
    print("\n" + "=" * 60)
    print("INTERACTIVE PREDICTION MODE")
    print("=" * 60)
    print("Enter text to classify (or 'quit' to exit)")
    print("-" * 60)

    while True:
        try:
            user_input = input("\nPlease enter text: ").strip()

            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Exiting interactive mode")
                break

            if not user_input:
                print("Please enter some text")
                continue

            predict_single(model, user_input)

        except KeyboardInterrupt:
            print("\n\nExiting interactive mode")
            break
        except EOFError:
            print("\n\nExiting interactive mode")
            break


def main():
    """Command line interface."""
    parser = argparse.ArgumentParser(description='Enhanced text classification prediction.')
    parser.add_argument("--model", type=str, default="results/model.pkl",
                        help="Path to trained model file (default: results/model.pkl)")
    parser.add_argument("--text", type=str, help="Single text to predict")
    parser.add_argument("--file", type=str, help="Input file with one text per line")
    parser.add_argument("--output", type=str, help="Output file for batch predictions")
    parser.add_argument("--top_n", type=int, default=3, help="Number of top probabilities to show (default: 3)")
    parser.add_argument("--interactive", action="store_true", help="Enter interactive mode")

    args = parser.parse_args()

    # Load model
    try:
        model = load_model(args.model)
    except FileNotFoundError:
        print(f"Error: Model file not found at {args.model}")
        print("Please train the model first or specify the correct model path")
        return

    # Determine mode
    if args.text:
        predict_single(model, args.text, top_n=args.top_n)
    elif args.file:
        predict_from_file(model, args.file, args.output)
    elif args.interactive or not (args.text or args.file):
        interactive_mode(model)
    else:
        print("Please specify either --text, --file, or --interactive")
        parser.print_help()


if __name__ == "__main__":
    main()
