"""
Comparison Metrics for Model Evaluation

Metrics for comparing two classification models (e.g., Qwen3 vs Claude).
Includes Cohen's kappa, per-type metrics, and macro-averaged metrics.
"""

from typing import List, Dict, Any, Tuple
from collections import defaultdict, Counter
import numpy as np
from loguru import logger


class ComparisonMetrics:
    """Calculate comparison metrics between two models."""

    @staticmethod
    def cohens_kappa(y_true: List[str], y_pred: List[str]) -> float:
        """
        Calculate Cohen's kappa coefficient.

        Args:
            y_true: Ground truth labels (or Model A predictions)
            y_pred: Predicted labels (or Model B predictions)

        Returns:
            Cohen's kappa coefficient (-1 to 1)
        """
        if len(y_true) != len(y_pred):
            logger.warning("y_true and y_pred have different lengths")
            return 0.0

        if len(y_true) == 0:
            return 0.0

        # Get all unique labels
        labels = sorted(set(y_true) | set(y_pred))
        label_idx = {label: i for i, label in enumerate(labels)}
        k = len(labels)
        n = len(y_true)

        # Build confusion matrix
        conf_matrix = np.zeros((k, k), dtype=float)
        for yt, yp in zip(y_true, y_pred):
            i = label_idx[yt]
            j = label_idx[yp]
            conf_matrix[i][j] += 1

        # Calculate observed agreement
        po = np.trace(conf_matrix) / n

        # Calculate expected agreement
        row_sums = conf_matrix.sum(axis=1)
        col_sums = conf_matrix.sum(axis=0)
        pe = np.dot(row_sums, col_sums) / (n ** 2)

        # Calculate kappa
        kappa = (po - pe) / (1 - pe) if (1 - pe) != 0 else 0.0

        return kappa

    @staticmethod
    def calculate_per_type_metrics(
        y_true: List[str], y_pred: List[str], relationship_types: List[str]
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate precision, recall, F1 for each relationship type.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            relationship_types: List of all relationship types to evaluate

        Returns:
            Dictionary mapping type -> {precision, recall, f1, support}
        """
        metrics = {}

        for rel_type in relationship_types:
            # Calculate TP, FP, FN
            tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == rel_type and yp == rel_type)
            fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != rel_type and yp == rel_type)
            fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == rel_type and yp != rel_type)
            support = sum(1 for yt in y_true if yt == rel_type)

            # Calculate metrics
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2 * (precision * recall) / (precision + recall)
                if (precision + recall) > 0
                else 0.0
            )

            metrics[rel_type] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }

        return metrics

    @staticmethod
    def calculate_macro_metrics(per_type_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """
        Calculate macro-averaged metrics across all types.

        Args:
            per_type_metrics: Per-type metrics from calculate_per_type_metrics

        Returns:
            Dictionary with macro-averaged precision, recall, f1
        """
        if not per_type_metrics:
            return {"macro_precision": 0.0, "macro_recall": 0.0, "macro_f1": 0.0}

        macro_precision = np.mean([m["precision"] for m in per_type_metrics.values()])
        macro_recall = np.mean([m["recall"] for m in per_type_metrics.values()])
        macro_f1 = np.mean([m["f1"] for m in per_type_metrics.values()])

        return {
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
        }

    @staticmethod
    def calculate_confusion_matrix(
        y_true: List[str], y_pred: List[str]
    ) -> Tuple[Dict[str, Dict[str, int]], List[str]]:
        """
        Calculate confusion matrix.

        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels

        Returns:
            Tuple of (confusion_matrix_dict, labels_list)
        """
        labels = sorted(set(y_true) | set(y_pred))
        confusion = defaultdict(lambda: defaultdict(int))

        for yt, yp in zip(y_true, y_pred):
            confusion[yt][yp] += 1

        return dict(confusion), labels

    @staticmethod
    def calculate_agreement_stats(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
        """
        Calculate agreement statistics between two models.

        Args:
            y_true: Model A predictions (e.g., Qwen3)
            y_pred: Model B predictions (e.g., Claude)

        Returns:
            Dictionary with agreement statistics
        """
        if len(y_true) != len(y_pred):
            logger.warning("y_true and y_pred have different lengths")
            return {}

        total = len(y_true)
        agreements = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
        disagreements = total - agreements

        return {
            "total_samples": total,
            "agreements": agreements,
            "disagreements": disagreements,
            "agreement_rate": agreements / total if total > 0 else 0.0,
            "disagreement_rate": disagreements / total if total > 0 else 0.0,
        }

