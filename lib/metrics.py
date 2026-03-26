"""Metrics calculation and reporting for text classification."""
import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any

import numpy as np
from sklearn import metrics


@dataclass
class ClassificationResult:
    """Classification results container."""
    accuracy: float = 0.0
    precision_macro: float = 0.0
    recall_macro: float = 0.0
    f1_macro: float = 0.0
    precision_weighted: float = 0.0
    recall_weighted: float = 0.0
    f1_weighted: float = 0.0
    per_class_metrics: Dict[str, Dict[str, float]] = None
    confusion_matrix: List[List[int]] = None
    labels: List[str] = None
    cv_results: Dict[str, Dict[str, Any]] = None

    def __post_init__(self):
        if self.per_class_metrics is None:
            self.per_class_metrics = {}
        if self.confusion_matrix is None:
            self.confusion_matrix = []
        if self.labels is None:
            self.labels = []
        if self.cv_results is None:
            self.cv_results = {}

    def to_dict(self) -> dict:
        """Convert results to dictionary."""
        return asdict(self)

    def save(self, path: str):
        """Save results to JSON file."""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> 'ClassificationResult':
        """Load results from JSON file."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**data)


class MetricsCalculator:
    """Calculate classification metrics."""

    @staticmethod
    def calculate(y_true: List[str], y_pred: List[str], labels: List[str]) -> ClassificationResult:
        """Calculate all classification metrics."""
        result = ClassificationResult()
        result.labels = labels

        # Overall metrics
        result.accuracy = metrics.accuracy_score(y_true, y_pred)
        result.precision_macro = metrics.precision_score(y_true, y_pred, average='macro', zero_division=0)
        result.recall_macro = metrics.recall_score(y_true, y_pred, average='macro', zero_division=0)
        result.f1_macro = metrics.f1_score(y_true, y_pred, average='macro', zero_division=0)
        result.precision_weighted = metrics.precision_score(y_true, y_pred, average='weighted', zero_division=0)
        result.recall_weighted = metrics.recall_score(y_true, y_pred, average='weighted', zero_division=0)
        result.f1_weighted = metrics.f1_score(y_true, y_pred, average='weighted', zero_division=0)

        # Per-class metrics
        precision_per_class = metrics.precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = metrics.recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = metrics.f1_score(y_true, y_pred, average=None, zero_division=0)
        support_per_class = metrics.confusion_matrix(y_true, y_pred).sum(axis=1)

        for i, label in enumerate(labels):
            result.per_class_metrics[label] = {
                "precision": float(precision_per_class[i]),
                "recall": float(recall_per_class[i]),
                "f1": float(f1_per_class[i]),
                "support": int(support_per_class[i])
            }

        # Confusion matrix
        cm = metrics.confusion_matrix(y_true, y_pred, labels=labels)
        result.confusion_matrix = cm.tolist()

        return result

    @staticmethod
    def add_cv_results(result: ClassificationResult, cv_scores: Dict[str, List[float]]):
        """Add cross-validation results."""
        for metric_name, scores in cv_scores.items():
            result.cv_results[metric_name] = {
                "scores": [float(s) for s in scores],
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)),
                "min": float(np.min(scores)),
                "max": float(np.max(scores))
            }


class ReportGenerator:
    """Generate human-readable reports."""

    @staticmethod
    def generate_report(result: ClassificationResult, model_info: Optional[Dict] = None) -> str:
        """Generate comprehensive text report."""
        lines = []
        lines.append("=" * 60)
        lines.append("TEXT CLASSIFICATION RESULTS")
        lines.append("=" * 60)
        lines.append("")

        if model_info:
            lines.append("MODEL INFORMATION")
            lines.append("-" * 40)
            for key, value in model_info.items():
                lines.append(f"{key}: {value}")
            lines.append("")

        lines.append("OVERALL METRICS")
        lines.append("-" * 40)
        lines.append(f"Accuracy:        {result.accuracy:.4f}")
        lines.append("")
        lines.append("Macro Average:")
        lines.append(f"  Precision:     {result.precision_macro:.4f}")
        lines.append(f"  Recall:        {result.recall_macro:.4f}")
        lines.append(f"  F1 Score:      {result.f1_macro:.4f}")
        lines.append("")
        lines.append("Weighted Average:")
        lines.append(f"  Precision:     {result.precision_weighted:.4f}")
        lines.append(f"  Recall:        {result.recall_weighted:.4f}")
        lines.append(f"  F1 Score:      {result.f1_weighted:.4f}")
        lines.append("")

        if result.cv_results:
            lines.append("CROSS-VALIDATION RESULTS")
            lines.append("-" * 40)
            for metric_name, cv_data in result.cv_results.items():
                lines.append(f"{metric_name}:")
                lines.append(f"  Mean:          {cv_data['mean']:.4f} (±{cv_data['std'] * 2:.4f})")
                lines.append(f"  Range:         [{cv_data['min']:.4f}, {cv_data['max']:.4f}]")
            lines.append("")

        lines.append("PER-CLASS METRICS")
        lines.append("-" * 40)
        lines.append(f"{'Label':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Support':<10}")
        lines.append("-" * 50)
        for label, metrics_dict in result.per_class_metrics.items():
            lines.append(
                f"{label:<10} "
                f"{metrics_dict['precision']:<10.4f} "
                f"{metrics_dict['recall']:<10.4f} "
                f"{metrics_dict['f1']:<10.4f} "
                f"{metrics_dict['support']:<10d}"
            )
        lines.append("")

        lines.append("CONFUSION MATRIX")
        lines.append("-" * 40)
        lines.append(f"Labels: {result.labels}")
        lines.append("")
        for i, row in enumerate(result.confusion_matrix):
            lines.append(f"{result.labels[i]}: {row}")
        lines.append("")
        lines.append("=" * 60)

        return "\n".join(lines)

    @staticmethod
    def save_report(result: ClassificationResult, path: str, model_info: Optional[Dict] = None):
        """Save report to file."""
        report = ReportGenerator.generate_report(result, model_info)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(report)


def plot_confusion_matrix(result: ClassificationResult, path: str):
    """Plot and save confusion matrix (optional visualization)."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.figure(figsize=(10, 8))
        cm = np.array(result.confusion_matrix)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=result.labels,
                    yticklabels=result.labels)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        plt.savefig(path, dpi=300, bbox_inches='tight')
        plt.close()
    except ImportError:
        # matplotlib/seaborn not installed, skip visualization
        pass
