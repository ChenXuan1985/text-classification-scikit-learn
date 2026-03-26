"""Enhanced training script for text classification."""
import argparse
import os
import pickle
import re
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn import model_selection

from lib.config import Config, get_default_config
from lib.metrics import MetricsCalculator, ReportGenerator, plot_confusion_matrix


@dataclass
class DataModel:
    """Data container for text corpus."""
    sample_texts: List[str] = None
    labels: List[str] = None

    def __post_init__(self):
        if self.sample_texts is None:
            self.sample_texts = []
        if self.labels is None:
            self.labels = []


def no_number_preprocessor(tokens: str) -> str:
    """Remove numbers from text tokens."""
    return re.sub(r'(\d)+', '', tokens)


def load_data(data_dir: str) -> Tuple[DataModel, List[str]]:
    """Load and prepare training data from directory."""
    if not os.path.exists(data_dir):
        raise ValueError(f"Data directory not found: {data_dir}")

    labels = [l for l in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, l))]
    if not labels:
        raise ValueError(f"No language subdirectories found in: {data_dir}")

    txt_corpus = DataModel()
    stats_total = {}

    for label in sorted(labels):
        sample_path = os.path.join(data_dir, label)
        samples = [s for s in os.listdir(sample_path) if os.path.isfile(os.path.join(sample_path, s))]

        for sample_file in samples:
            sample_file_path = os.path.join(sample_path, sample_file)
            with open(sample_file_path, 'r', encoding='utf-8') as reader:
                lines = reader.read().splitlines()
                for line in lines:
                    if line.strip():
                        txt_corpus.sample_texts.append(no_number_preprocessor(line))
                        txt_corpus.labels.append(label)

                if label in stats_total:
                    stats_total[label] += len(lines)
                else:
                    stats_total[label] = len(lines)

        print(f"Loaded {stats_total[label]:4d} samples for: {label}")

    print(f"\nTotal labels:  {len(labels)}")
    print(f"Total samples: {len(txt_corpus.sample_texts)}")

    return txt_corpus, labels


def create_model(config: Config) -> Pipeline:
    """Create model pipeline based on configuration."""
    vectorizers = []
    vec_config = config.vectorizer

    if vec_config.use_word:
        vec_word = TfidfVectorizer(
            analyzer='word',
            ngram_range=vec_config.ngram_range_word,
            lowercase=vec_config.lowercase
        )
        vectorizers.append(("vec_word", vec_word))

    if vec_config.use_char_wb:
        vec_char_wb = TfidfVectorizer(
            analyzer='char_wb',
            ngram_range=vec_config.ngram_range_char_wb,
            lowercase=vec_config.lowercase
        )
        vectorizers.append(("vec_char_wb", vec_char_wb))

    if vec_config.use_char:
        vec_char = TfidfVectorizer(
            analyzer='char',
            ngram_range=vec_config.ngram_range_char,
            lowercase=vec_config.lowercase
        )
        vectorizers.append(("vec_char", vec_char))

    if not vectorizers:
        raise ValueError("At least one vectorizer must be enabled")

    union = FeatureUnion(vectorizers)

    # Select classifier
    clf_config = config.classifier
    if clf_config.type == "ComplementNB":
        classifier = ComplementNB(alpha=clf_config.alpha)
    elif clf_config.type == "MultinomialNB":
        classifier = MultinomialNB(alpha=clf_config.alpha)
    else:
        raise ValueError(f"Unsupported classifier type: {clf_config.type}")

    pipeline = Pipeline([
        ('vect', union),
        ('clf', classifier)
    ])

    return pipeline


def perform_cross_validation(model: Pipeline, x_train: List[str], y_train: List[str],
                             config: Config) -> dict:
    """Perform cross-validation and return scores."""
    cv_scores = {}
    train_config = config.training

    print(f"\nPerforming {train_config.cv_folds}-fold cross-validation...")
    for scoring in train_config.scoring_metrics:
        scores = model_selection.cross_val_score(
            model, X=x_train, y=y_train,
            cv=train_config.cv_folds, scoring=scoring
        )
        cv_scores[scoring] = scores

        sigma_2 = scores.std() * 2
        print(f"  {scoring}: mean={scores.mean():.4f}, std={scores.std():.4f}, "
              f"range=[{scores.mean() - sigma_2:.4f}, {scores.mean() + sigma_2:.4f}]")

    return cv_scores


def save_model(model: Pipeline, path: str):
    """Save trained model to file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)

    model_size = os.path.getsize(path)
    print(f"\nModel saved to: {path}")
    print(f"Model size: {model_size / 1024:.2f} KiB ({model_size / (1024 * 1024):.2f} MiB)")


def train(config: Config = None) -> Tuple[Pipeline, dict]:
    """Main training function."""
    if config is None:
        config = get_default_config()

    print("=" * 60)
    print("TEXT CLASSIFICATION - ENHANCED TRAINING")
    print("=" * 60)

    # Load and prepare data
    print("\n[1/5] Loading data...")
    txt_corpus, unique_labels = load_data(config.data_dir)

    # Split data
    print("\n[2/5] Splitting data into train/test sets...")
    x_train, x_test, y_train, y_test = train_test_split(
        txt_corpus.sample_texts,
        txt_corpus.labels,
        stratify=txt_corpus.labels,
        test_size=config.training.test_size,
        random_state=config.training.random_state
    )
    print(f"  Train set: {len(x_train)} samples")
    print(f"  Test set:  {len(x_test)} samples")

    # Create model
    print("\n[3/5] Creating model pipeline...")
    model = create_model(config)
    print(f"  Classifier: {config.classifier.type}")
    print(f"  Alpha: {config.classifier.alpha}")

    # Cross-validation
    print("\n[4/5] Performing cross-validation...")
    cv_scores = perform_cross_validation(model, x_train, y_train, config)

    # Train model
    print("\n[5/5] Training final model...")
    start_time = time.perf_counter()
    model.fit(x_train, y_train)
    train_time = time.perf_counter() - start_time
    print(f"  Training completed in {train_time:.4f} seconds")

    # Evaluate on test set
    print("\nEvaluating on test set...")
    y_pred = model.predict(x_test)

    # Calculate metrics
    result = MetricsCalculator.calculate(y_test, y_pred, unique_labels)
    MetricsCalculator.add_cv_results(result, cv_scores)

    # Save outputs
    print("\nSaving results...")
    os.makedirs("results", exist_ok=True)

    # Save config
    config.save(config.output.config_path)

    # Save metrics
    result.save(config.output.metrics_path)

    # Save report
    model_info = {
        "Classifier": config.classifier.type,
        "Alpha": config.classifier.alpha,
        "Test Size": config.training.test_size,
        "Random State": config.training.random_state,
        "CV Folds": config.training.cv_folds,
        "Training Time (s)": f"{train_time:.4f}"
    }
    ReportGenerator.save_report(result, config.output.report_path, model_info)

    # Save confusion matrix plot
    try:
        plot_confusion_matrix(result, config.output.confusion_matrix_path)
        print(f"Confusion matrix saved to: {config.output.confusion_matrix_path}")
    except Exception:
        pass

    # Save model
    save_model(model, config.output.model_path)

    # Print summary
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"  Accuracy: {result.accuracy:.4f}")
    print(f"  F1 Score (weighted): {result.f1_weighted:.4f}")
    print(f"  Results saved to: results/")
    print("=" * 60)

    return model, result.to_dict()


def main():
    """Command line interface."""
    parser = argparse.ArgumentParser(description='Enhanced text classification training.')
    parser.add_argument("--data_dir", type=str, help="Path to data directory")
    parser.add_argument("--test_size", type=float, help="Test set ratio (default: 0.4)")
    parser.add_argument("--random_state", type=int, help="Random state for reproducibility (default: 42)")
    parser.add_argument("--cv_folds", type=int, help="Number of cross-validation folds (default: 5)")
    parser.add_argument("--classifier_type", type=str, choices=["MultinomialNB", "ComplementNB"],
                        help="Classifier type (default: MultinomialNB)")
    parser.add_argument("--alpha", type=float, help="Smoothing parameter for classifier (default: 1.0)")
    parser.add_argument("--config", type=str, help="Path to existing config JSON file")

    args = parser.parse_args()

    # Load or create config
    if args.config and os.path.exists(args.config):
        config = Config.load(args.config)
    else:
        config = Config.from_args(args)

    # Run training
    train(config)


if __name__ == "__main__":
    main()
