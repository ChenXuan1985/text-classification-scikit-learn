import argparse
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn import metrics
from sklearn import model_selection
import time
import pickle
import re
import json
from datetime import datetime
from typing import Dict, List
from dataclasses import dataclass, asdict, field


@dataclass
class TrainConfig:
    test_size: float = 0.4
    random_state: int = 42
    cv_folds: int = 5
    vectorizer_types: List[str] = field(default_factory=lambda: ["word", "char_wb", "char"])
    ngram_range: tuple = (1, 2)
    lowercase: bool = True
    classifier: str = "MultinomialNB"
    alpha: float = 1.0
    output_dir: str = "outputs"
    model_name: str = "model.pkl"

    def to_dict(self):
        d = asdict(self)
        d['ngram_range'] = list(self.ngram_range)
        return d

    @classmethod
    def from_dict(cls, d: dict):
        if 'ngram_range' in d and isinstance(d['ngram_range'], list):
            d['ngram_range'] = tuple(d['ngram_range'])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save(self, path: str):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> 'TrainConfig':
        with open(path, 'r', encoding='utf-8') as f:
            return cls.from_dict(json.load(f))


class DataModel:
    def __init__(self):
        self.sample_texts = []
        self.labels = []


class ResultSaver:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def save_model(self, model, filename: str = "model.pkl") -> str:
        path = os.path.join(self.output_dir, filename)
        with open(path, 'wb') as f:
            pickle.dump(model, f)
        size_bytes = os.path.getsize(path)
        print(f"Model saved: {path}")
        print(f"Model size: {size_bytes / 1024:.2f} KiB")
        return path

    def save_json(self, data: Dict, filename: str) -> str:
        path = os.path.join(self.output_dir, filename)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=self._json_serializer)
        print(f"Saved: {path}")
        return path

    def save_text(self, text: str, filename: str) -> str:
        path = os.path.join(self.output_dir, filename)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"Saved: {path}")
        return path

    @staticmethod
    def _json_serializer(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def prepare(data):
    labels = [l for l in os.listdir(data) if os.path.isdir(os.path.join(data, l))]
    txt_corpus = DataModel()

    for label in labels:
        sample_path = os.path.join(data, label)
        samples = [s for s in os.listdir(sample_path) if os.path.isfile(os.path.join(sample_path, s))]
        count = 0
        for sample_file in samples:
            sample_file = os.path.join(sample_path, sample_file)
            with open(sample_file, 'r', encoding='utf-8') as reader:
                lines = reader.read().splitlines()
                for line in lines:
                    if line.strip():
                        txt_corpus.sample_texts.append(re.sub(r'(\d)+', '', line))
                        txt_corpus.labels.append(label)
                        count += 1
        print(f"added {label} samples ({count})")

    print('labels: ', len(set(txt_corpus.labels)))
    print('samples: ', len(txt_corpus.sample_texts))
    return txt_corpus


def create_model(config: TrainConfig):
    vectorizers = []
    
    if "word" in config.vectorizer_types:
        vectorizers.append(("vec_word", TfidfVectorizer(
            analyzer='word', ngram_range=config.ngram_range, lowercase=config.lowercase)))
    if "char_wb" in config.vectorizer_types:
        vectorizers.append(("vec_char_wb", TfidfVectorizer(
            analyzer='char_wb', ngram_range=config.ngram_range, lowercase=config.lowercase)))
    if "char" in config.vectorizer_types:
        vectorizers.append(("vec_char", TfidfVectorizer(
            analyzer='char', ngram_range=config.ngram_range, lowercase=config.lowercase)))

    union = FeatureUnion(vectorizers)

    if config.classifier == "MultinomialNB":
        clf = MultinomialNB(alpha=config.alpha)
    elif config.classifier == "ComplementNB":
        clf = ComplementNB(alpha=config.alpha)
    else:
        raise ValueError(f"Unknown classifier: {config.classifier}")

    pipeline = Pipeline([('vect', union), ('clf', clf)])
    print("Model:", pipeline)
    return pipeline


def evaluate_cv(model, x_train, y_train, cv_folds: int) -> Dict:
    scoring_types = ['f1_weighted', 'accuracy', 'precision_weighted', 'recall_weighted']
    results = {}
    
    print(f"\n{'='*50}")
    print(f"Cross-Validation ({cv_folds} folds)")
    print(f"{'='*50}")
    
    for scoring in scoring_types:
        scores = model_selection.cross_val_score(model, x_train, y_train, cv=cv_folds, scoring=scoring)
        results[scoring] = {'mean': float(scores.mean()), 'std': float(scores.std())}
        print(f"{scoring}: {scores.mean():.4f} (+/- {scores.std()*2:.4f})")
    
    return results


def evaluate_test(model, x_test, y_test) -> Dict:
    y_pred = model.predict(x_test)
    
    print(f"\n{'='*50}")
    print("Test Set Evaluation")
    print(f"{'='*50}")
    print(metrics.classification_report(y_test, y_pred, digits=4))
    
    cm = metrics.confusion_matrix(y_test, y_pred)
    labels = sorted(set(y_test))
    
    print("\nConfusion Matrix:")
    print(" " * 8 + " ".join(f"{l:>6}" for l in labels))
    for i, label in enumerate(labels):
        print(f"{label:>6} " + " ".join(f"{cm[i][j]:>6}" for j in range(len(labels))))
    
    return {
        'accuracy': float(metrics.accuracy_score(y_test, y_pred)),
        'f1_weighted': float(metrics.f1_score(y_test, y_pred, average='weighted')),
        'confusion_matrix': cm.tolist(),
        'labels': labels
    }


def generate_report(config: TrainConfig, cv_results: Dict, test_results: Dict, 
                    training_time: float, feature_count: int) -> str:
    lines = [
        "=" * 60,
        "TRAINING REPORT",
        "=" * 60,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "--- Configuration ---",
    ]
    for k, v in config.to_dict().items():
        lines.append(f"  {k}: {v}")
    
    lines.extend([
        "",
        "--- Training Info ---",
        f"  Training time: {training_time:.2f}s",
        f"  Feature count: {feature_count}",
        "",
        "--- Cross-Validation ---",
    ])
    for metric, vals in cv_results.items():
        lines.append(f"  {metric}: {vals['mean']:.4f} (+/- {vals['std']*2:.4f})")
    
    lines.extend([
        "",
        "--- Test Set ---",
        f"  Accuracy: {test_results['accuracy']:.4f}",
        f"  F1 (weighted): {test_results['f1_weighted']:.4f}",
        "",
        "=" * 60,
    ])
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Enhanced training script with configurable parameters.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--data", type=str, default="data", help="Data directory")
    parser.add_argument("--config", type=str, default=None, help="Config JSON file")
    parser.add_argument("--test-size", type=float, default=0.4, help="Test set ratio")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--cv-folds", type=int, default=5, help="CV folds")
    parser.add_argument("--vectorizers", type=str, default="word,char_wb,char", help="Vectorizer types")
    parser.add_argument("--ngram-min", type=int, default=1)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--classifier", type=str, default="MultinomialNB", choices=["MultinomialNB", "ComplementNB"])
    parser.add_argument("--alpha", type=float, default=1.0, help="Smoothing parameter")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    return parser.parse_args()


def main():
    args = parse_args()
    
    if args.config and os.path.exists(args.config):
        config = TrainConfig.load(args.config)
    else:
        config = TrainConfig(
            test_size=args.test_size,
            random_state=args.random_state,
            cv_folds=args.cv_folds,
            vectorizer_types=[v.strip() for v in args.vectorizers.split(',')],
            ngram_range=(args.ngram_min, args.ngram_max),
            classifier=args.classifier,
            alpha=args.alpha,
            output_dir=args.output_dir
        )

    print(f"\n{'='*60}")
    print("ENHANCED TRAINING MODE")
    print(f"{'='*60}\n")
    print("Configuration:")
    for k, v in config.to_dict().items():
        print(f"  {k}: {v}")

    txt_corpus = prepare(args.data)
    x_train, x_test, y_train, y_test = train_test_split(
        txt_corpus.sample_texts, txt_corpus.labels,
        stratify=txt_corpus.labels, test_size=config.test_size, random_state=config.random_state
    )
    print(f"\nTrain: {len(x_train)}, Test: {len(x_test)}")

    model = create_model(config)
    
    cv_results = evaluate_cv(model, x_train, y_train, config.cv_folds)
    
    print("\nTraining...")
    start = time.perf_counter()
    model.fit(x_train, y_train)
    training_time = time.perf_counter() - start
    print(f"Training time: {training_time:.2f}s")
    
    feature_count = len(model['vect'].get_feature_names_out())
    print(f"Features: {feature_count}")
    
    test_results = evaluate_test(model, x_test, y_test)

    saver = ResultSaver(config.output_dir)
    saver.save_model(model, config.model_name)
    saver.save_json(config.to_dict(), "config.json")
    saver.save_json({'cv': cv_results, 'test': test_results}, "metrics.json")
    saver.save_text(generate_report(config, cv_results, test_results, training_time, feature_count), "report.txt")
    
    print(f"\n{'='*60}")
    print("TRAINING COMPLETED")
    print(f"Output: {config.output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
