"""
Enhanced training module for text classification.
Supports configurable vectorizers and classifiers with comprehensive evaluation.
"""

import os
import re
import time
import json
import pickle
from datetime import datetime
from typing import Dict, List, Tuple, Any
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn import metrics

from lib.config import ProjectConfig, VectorizerConfig, ClassifierConfig


class DataModel:
    """Data container for text samples and labels."""
    def __init__(self):
        self.sample_texts: List[str] = []
        self.labels: List[str] = []
        self.label_stats: Dict[str, int] = {}


def no_number_preprocessor(tokens: str) -> str:
    """Remove numbers from text."""
    return re.sub(r'(\d)+', '', tokens)


def prepare_data(data_dir: str) -> DataModel:
    """
    Load and prepare text data from directory structure.
    
    Args:
        data_dir: Directory containing subdirectories for each label
        
    Returns:
        DataModel containing texts and labels
    """
    labels = [l for l in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, l))]
    txt_corpus = DataModel()

    for label in labels:
        sample_path = os.path.join(data_dir, label)
        samples = [s for s in os.listdir(sample_path) if os.path.isfile(os.path.join(sample_path, s))]
        
        for sample_file in samples:
            sample_file_path = os.path.join(sample_path, sample_file)
            with open(sample_file_path, 'r', encoding='utf-8') as reader:
                lines = reader.read().splitlines()
                for line in lines:
                    if line.strip():  # Skip empty lines
                        txt_corpus.sample_texts.append(no_number_preprocessor(line))
                        txt_corpus.labels.append(label)

                txt_corpus.label_stats[label] = txt_corpus.label_stats.get(label, 0) + len(lines)

    for key, count in txt_corpus.label_stats.items():
        print(f"added {key} samples ({count})")

    print(f'labels: {len(set(txt_corpus.labels))}')
    print(f'samples: {len(txt_corpus.sample_texts)}')

    return txt_corpus


def create_vectorizer(config: VectorizerConfig) -> Any:
    """
    Create vectorizer based on configuration.
    
    Args:
        config: Vectorizer configuration
        
    Returns:
        Vectorizer or FeatureUnion of vectorizers
    """
    vectorizers = []
    
    vectorizer_class = TfidfVectorizer if config.vectorizer_type == "tfidf" else CountVectorizer
    
    common_params = {
        'ngram_range': config.ngram_range,
        'max_features': config.max_features,
        'min_df': config.min_df,
        'max_df': config.max_df,
        'lowercase': True
    }
    
    if config.use_word:
        vec_word = vectorizer_class(analyzer='word', **common_params)
        vectorizers.append(("vec_word", vec_word))
    
    if config.use_char_wb:
        vec_char_wb = vectorizer_class(analyzer='char_wb', **common_params)
        vectorizers.append(("vec_char_wb", vec_char_wb))
    
    if config.use_char:
        vec_char = vectorizer_class(analyzer='char', **common_params)
        vectorizers.append(("vec_char", vec_char))
    
    if len(vectorizers) == 1:
        return vectorizers[0][1]
    else:
        return FeatureUnion(vectorizers)


def create_classifier(config: ClassifierConfig):
    """
    Create classifier based on configuration.
    
    Args:
        config: Classifier configuration
        
    Returns:
        Classifier instance
    """
    if config.classifier_type == "multinomial_nb":
        return MultinomialNB(alpha=config.alpha)
    elif config.classifier_type == "complement_nb":
        return ComplementNB(alpha=config.alpha)
    elif config.classifier_type == "logistic_regression":
        return LogisticRegression(C=config.C, max_iter=config.max_iter, multi_class='auto')
    elif config.classifier_type == "linear_svc":
        return LinearSVC(C=config.C, max_iter=config.max_iter)
    else:
        raise ValueError(f"Unknown classifier type: {config.classifier_type}")


def create_pipeline(config: ProjectConfig) -> Pipeline:
    """
    Create complete pipeline from configuration.
    
    Args:
        config: Project configuration
        
    Returns:
        sklearn Pipeline
    """
    vectorizer = create_vectorizer(config.vectorizer)
    classifier = create_classifier(config.classifier)
    
    pipeline = Pipeline([
        ('vect', vectorizer),
        ('clf', classifier)
    ])
    
    print(f"Pipeline: {pipeline}")
    return pipeline


def split_data(data_model: DataModel, test_size: float, random_state: int) -> Tuple:
    """Split data into train and test sets."""
    x_train, x_test, y_train, y_test = train_test_split(
        data_model.sample_texts,
        data_model.labels,
        stratify=data_model.labels,
        test_size=test_size,
        random_state=random_state
    )
    
    print(f'train size (x, y): {len(x_train)}, {len(y_train)}')
    print(f'test size (x, y): {len(x_test)}, {len(y_test)}')
    
    return x_train, x_test, y_train, y_test


def train_model(pipeline: Pipeline, x_train: List[str], y_train: List[str]) -> Pipeline:
    """Train the model."""
    print("start fitting model")
    start = time.perf_counter()
    fitted_model = pipeline.fit(x_train, y_train)
    end = time.perf_counter()
    print(f"model fitting took {end - start:0.4f} seconds")
    return fitted_model


def evaluate_cross_validation(
    pipeline: Pipeline,
    x_train: List[str],
    y_train: List[str],
    cv_folds: int,
    scoring_metrics: List[str]
) -> Dict[str, Any]:
    """
    Evaluate model using cross-validation.
    
    Returns:
        Dictionary containing cross-validation results
    """
    cv_results = {}
    
    print(f"\n=== Cross-Validation ({cv_folds} folds) ===")
    
    for scoring in scoring_metrics:
        scores = cross_val_score(pipeline, X=x_train, y=y_train, cv=cv_folds, scoring=scoring)
        sigma_2 = scores.std() * 2
        
        cv_results[scoring] = {
            'scores': scores.tolist(),
            'mean': round(scores.mean(), 4),
            'std': round(scores.std(), 4),
            'min': round(scores.min(), 4),
            'max': round(scores.max(), 4),
            'range_95': [round(scores.mean() - sigma_2, 4), round(scores.mean() + sigma_2, 4)]
        }
        
        print(f"\n{scoring}:")
        print(f"  scores: {scores}")
        print(f"  mean: {scores.mean():0.4f}")
        print(f"  std: {scores.std():0.4f}")
        print(f"  range (+/- 2*std): [{cv_results[scoring]['range_95'][0]}, {cv_results[scoring]['range_95'][1]}]")
    
    return cv_results


def evaluate_test_set(
    model: Pipeline,
    x_test: List[str],
    y_test: List[str]
) -> Dict[str, Any]:
    """
    Evaluate model on test set.
    
    Returns:
        Dictionary containing test evaluation results
    """
    print("\n=== Test Set Evaluation ===")
    
    start = time.perf_counter()
    predicted = model.predict(x_test)
    end = time.perf_counter()
    
    # Calculate metrics
    accuracy = metrics.accuracy_score(y_test, predicted)
    f1_weighted = metrics.f1_score(y_test, predicted, average='weighted')
    f1_macro = metrics.f1_score(y_test, predicted, average='macro')
    
    # Classification report
    report = metrics.classification_report(y_test, predicted, output_dict=True, digits=4)
    report_str = metrics.classification_report(y_test, predicted, digits=4)
    
    # Confusion matrix
    cm = metrics.confusion_matrix(y_test, predicted)
    cm_labels = sorted(set(y_test))
    
    print(f"\nPrediction time: {end - start:0.4f} seconds")
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"F1 (weighted): {f1_weighted:.4f}")
    print(f"F1 (macro): {f1_macro:.4f}")
    print(f"\nClassification Report:\n{report_str}")
    
    return {
        'accuracy': round(accuracy, 4),
        'f1_weighted': round(f1_weighted, 4),
        'f1_macro': round(f1_macro, 4),
        'classification_report': report,
        'classification_report_str': report_str,
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_labels': cm_labels
    }


def show_top_features(model: Pipeline, n: int = 10) -> Dict[str, List[str]]:
    """Show top features for each class."""
    if not hasattr(model['clf'], 'feature_log_prob_'):
        print("Classifier does not support feature importance display")
        return {}
    
    feature_names = np.asarray(model['vect'].get_feature_names_out())
    top_features = {}
    
    print(f"\n=== Top {n} Features per Class ===")
    
    for i, label in enumerate(model['clf'].classes_):
        top_indices = np.argsort(model['clf'].feature_log_prob_[i])[-n:]
        top_features[label] = feature_names[top_indices].tolist()
        print(f"{label}: {top_features[label]}")
    
    print(f"\nTotal features: {len(feature_names)}")
    
    return top_features


def save_results(
    model: Pipeline,
    config: ProjectConfig,
    cv_results: Dict,
    test_results: Dict,
    top_features: Dict,
    output_dir: str
) -> Dict[str, str]:
    """
    Save all training results to files.
    
    Returns:
        Dictionary of saved file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    saved_files = {}
    
    # Save model
    model_path = os.path.join(output_dir, config.output.model_filename)
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    model_size = os.path.getsize(model_path)
    saved_files['model'] = model_path
    print(f"\nModel saved: {model_path}")
    print(f"Model size: {model_size / 1024:.2f} KiB")
    
    # Save config
    if config.output.save_config:
        config_path = os.path.join(output_dir, config.output.config_filename)
        config.save(config_path)
        saved_files['config'] = config_path
        print(f"Config saved: {config_path}")
    
    # Save metrics
    if config.output.save_metrics:
        metrics_data = {
            'timestamp': datetime.now().isoformat(),
            'cross_validation': cv_results,
            'test_evaluation': test_results,
            'top_features': top_features,
            'model_info': {
                'size_bytes': model_size,
                'size_kib': round(model_size / 1024, 2),
                'pipeline_steps': [name for name, _ in model.steps]
            }
        }
        metrics_path = os.path.join(output_dir, config.output.metrics_filename)
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_data, f, indent=2, ensure_ascii=False)
        saved_files['metrics'] = metrics_path
        print(f"Metrics saved: {metrics_path}")
    
    # Save classification report
    if config.output.save_report:
        report_path = os.path.join(output_dir, config.output.report_filename)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("TEXT CLASSIFICATION TRAINING REPORT\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n\n")
            f.write("CONFIGURATION:\n")
            f.write(f"  Vectorizer: {config.vectorizer.vectorizer_type}\n")
            f.write(f"  Classifier: {config.classifier.classifier_type}\n")
            f.write(f"  Test size: {config.training.test_size}\n")
            f.write(f"  CV folds: {config.training.cv_folds}\n\n")
            f.write("RESULTS:\n")
            f.write(f"  Test Accuracy: {test_results['accuracy']:.4f}\n")
            f.write(f"  Test F1 (weighted): {test_results['f1_weighted']:.4f}\n")
            f.write(f"  Test F1 (macro): {test_results['f1_macro']:.4f}\n\n")
            f.write("CLASSIFICATION REPORT:\n")
            f.write(test_results['classification_report_str'])
            f.write("\n\nCONFUSION MATRIX:\n")
            f.write(f"Labels: {test_results['confusion_matrix_labels']}\n")
            for row in test_results['confusion_matrix']:
                f.write(f"  {row}\n")
        saved_files['report'] = report_path
        print(f"Report saved: {report_path}")
    
    return saved_files


def run_training(config: ProjectConfig) -> Tuple[Pipeline, Dict]:
    """
    Run complete training pipeline.
    
    Args:
        config: Project configuration
        
    Returns:
        Tuple of (trained model, results dictionary)
    """
    print("=" * 60)
    print("TEXT CLASSIFICATION TRAINING")
    print("=" * 60)
    
    # Load data
    print(f"\n[1/6] Loading data from: {config.data_dir}")
    data_model = prepare_data(config.data_dir)
    
    # Split data
    print(f"\n[2/6] Splitting data (test_size={config.training.test_size})")
    x_train, x_test, y_train, y_test = split_data(
        data_model,
        config.training.test_size,
        config.training.random_state
    )
    
    # Create pipeline
    print(f"\n[3/6] Creating pipeline")
    pipeline = create_pipeline(config)
    
    # Cross-validation
    print(f"\n[4/6] Cross-validation")
    cv_results = evaluate_cross_validation(
        pipeline,
        x_train,
        y_train,
        config.training.cv_folds,
        config.training.scoring_metrics
    )
    
    # Train model
    print(f"\n[5/6] Training model")
    model = train_model(pipeline, x_train, y_train)
    
    # Show top features
    top_features = show_top_features(model, n=10)
    
    # Test evaluation
    print(f"\n[6/6] Test evaluation")
    test_results = evaluate_test_set(model, x_test, y_test)
    
    # Save results
    print(f"\n[7/7] Saving results to: {config.output.output_dir}")
    saved_files = save_results(
        model,
        config,
        cv_results,
        test_results,
        top_features,
        config.output.output_dir
    )
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    
    results = {
        'cv_results': cv_results,
        'test_results': test_results,
        'top_features': top_features,
        'saved_files': saved_files
    }
    
    return model, results
