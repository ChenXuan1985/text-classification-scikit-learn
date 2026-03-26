"""Configuration management for text classification training."""
import json
from dataclasses import dataclass, asdict
from typing import Optional, List


@dataclass
class VectorizerConfig:
    """Configuration for text vectorization."""
    use_word: bool = True
    use_char_wb: bool = True
    use_char: bool = True
    ngram_range_word: tuple = (1, 2)
    ngram_range_char_wb: tuple = (1, 2)
    ngram_range_char: tuple = (1, 2)
    lowercase: bool = True


@dataclass
class ClassifierConfig:
    """Configuration for classifier."""
    type: str = "MultinomialNB"  # MultinomialNB, ComplementNB
    alpha: float = 1.0


@dataclass
class TrainingConfig:
    """Configuration for training process."""
    test_size: float = 0.4
    random_state: int = 42
    cv_folds: int = 5
    scoring_metrics: List[str] = None

    def __post_init__(self):
        if self.scoring_metrics is None:
            self.scoring_metrics = ['f1_weighted', 'accuracy']


@dataclass
class OutputConfig:
    """Configuration for output files."""
    model_path: str = "results/model.pkl"
    metrics_path: str = "results/metrics.json"
    config_path: str = "results/config.json"
    report_path: str = "results/report.txt"
    confusion_matrix_path: str = "results/confusion_matrix.png"


@dataclass
class Config:
    """Main configuration class."""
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

    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            "data_dir": self.data_dir,
            "vectorizer": asdict(self.vectorizer),
            "classifier": asdict(self.classifier),
            "training": asdict(self.training),
            "output": asdict(self.output)
        }

    def save(self, path: str):
        """Save config to JSON file."""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> 'Config':
        """Load config from JSON file."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return cls(
            data_dir=data.get("data_dir", "data"),
            vectorizer=VectorizerConfig(**data.get("vectorizer", {})),
            classifier=ClassifierConfig(**data.get("classifier", {})),
            training=TrainingConfig(**data.get("training", {})),
            output=OutputConfig(**data.get("output", {}))
        )

    @classmethod
    def from_args(cls, args) -> 'Config':
        """Create config from command line arguments."""
        config = cls()
        
        if hasattr(args, 'test_size') and args.test_size is not None:
            config.training.test_size = args.test_size
        if hasattr(args, 'random_state') and args.random_state is not None:
            config.training.random_state = args.random_state
        if hasattr(args, 'cv_folds') and args.cv_folds is not None:
            config.training.cv_folds = args.cv_folds
        if hasattr(args, 'classifier_type') and args.classifier_type is not None:
            config.classifier.type = args.classifier_type
        if hasattr(args, 'alpha') and args.alpha is not None:
            config.classifier.alpha = args.alpha
        if hasattr(args, 'data_dir') and args.data_dir is not None:
            config.data_dir = args.data_dir
        
        return config


def get_default_config() -> Config:
    """Get default configuration."""
    return Config()
