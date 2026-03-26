"""
Configuration module for text classification training.
Supports configurable parameters for vectorization, classification, and evaluation.
"""

import json
import os
from dataclasses import dataclass, asdict
from typing import List, Optional


@dataclass
class VectorizerConfig:
    """Configuration for text vectorization."""
    vectorizer_type: str = "tfidf"  # Options: "tfidf", "count"
    ngram_range: tuple = (1, 2)
    max_features: Optional[int] = None
    min_df: int = 1
    max_df: float = 1.0
    use_word: bool = True
    use_char_wb: bool = True
    use_char: bool = True


@dataclass
class ClassifierConfig:
    """Configuration for classifier selection."""
    classifier_type: str = "multinomial_nb"  # Options: "multinomial_nb", "complement_nb", "logistic_regression", "linear_svc"
    alpha: float = 1.0  # For Naive Bayes
    C: float = 1.0  # For Logistic Regression and SVC
    max_iter: int = 1000  # For Logistic Regression


@dataclass
class TrainingConfig:
    """Configuration for training process."""
    test_size: float = 0.4
    random_state: int = 42
    cv_folds: int = 5
    scoring_metrics: List[str] = None

    def __post_init__(self):
        if self.scoring_metrics is None:
            self.scoring_metrics = ["f1_weighted", "accuracy"]


@dataclass
class OutputConfig:
    """Configuration for output files."""
    output_dir: str = "output"
    model_filename: str = "model.pkl"
    config_filename: str = "config.json"
    metrics_filename: str = "metrics.json"
    report_filename: str = "classification_report.txt"
    confusion_matrix_filename: str = "confusion_matrix.png"
    save_config: bool = True
    save_metrics: bool = True
    save_report: bool = True


@dataclass
class ProjectConfig:
    """Main project configuration."""
    data_dir: str = "data"
    vectorizer: VectorizerConfig = None
    classifier: ClassifierConfig = None
    training: TrainingConfig = None
    output: OutputConfig = None

    def __post_init__(self):
        if self.vectorizer is None:
            self.vectorizer = VectorizerConfig()
        if self.classifier is None:
            self.classifier = ClassifierConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.output is None:
            self.output = OutputConfig()

    def to_dict(self):
        """Convert configuration to dictionary."""
        return {
            "data_dir": self.data_dir,
            "vectorizer": asdict(self.vectorizer),
            "classifier": asdict(self.classifier),
            "training": asdict(self.training),
            "output": asdict(self.output)
        }

    def save(self, filepath: str):
        """Save configuration to JSON file."""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str):
        """Load configuration from JSON file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(
            data_dir=data.get("data_dir", "data"),
            vectorizer=VectorizerConfig(**data.get("vectorizer", {})),
            classifier=ClassifierConfig(**data.get("classifier", {})),
            training=TrainingConfig(**data.get("training", {})),
            output=OutputConfig(**data.get("output", {}))
        )


def get_default_config() -> ProjectConfig:
    """Get default project configuration."""
    return ProjectConfig()


def get_fast_config() -> ProjectConfig:
    """Get fast training configuration for quick testing."""
    config = ProjectConfig()
    config.vectorizer.max_features = 5000
    config.vectorizer.use_char = False
    config.training.cv_folds = 3
    return config


def get_high_accuracy_config() -> ProjectConfig:
    """Get high accuracy configuration with more features."""
    config = ProjectConfig()
    config.vectorizer.ngram_range = (1, 3)
    config.vectorizer.use_word = True
    config.vectorizer.use_char_wb = True
    config.vectorizer.use_char = True
    config.classifier.classifier_type = "complement_nb"
    config.training.cv_folds = 10
    return config
