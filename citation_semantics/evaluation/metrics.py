"""
Evaluation Metrics

Metrics for evaluating relationship extraction quality.
"""

from typing import List, Dict, Any
from collections import defaultdict
from loguru import logger


class EvaluationMetrics:
    """Calculate evaluation metrics for relationship extraction."""
    
    @staticmethod
    def calculate_accuracy(
        predictions: List[str],
        ground_truth: List[str]
    ) -> float:
        """
        Calculate accuracy.
        
        Args:
            predictions: List of predicted relationship types
            ground_truth: List of ground truth relationship types
            
        Returns:
            Accuracy score
        """
        if len(predictions) != len(ground_truth):
            logger.warning("Predictions and ground truth have different lengths")
            return 0.0
        
        correct = sum(p == g for p, g in zip(predictions, ground_truth))
        return correct / len(predictions) if predictions else 0.0
    
    @staticmethod
    def calculate_precision_recall_f1(
        predictions: List[str],
        ground_truth: List[str],
        relationship_type: str
    ) -> Dict[str, float]:
        """
        Calculate precision, recall, and F1 for a specific relationship type.
        
        Args:
            predictions: List of predicted relationship types
            ground_truth: List of ground truth relationship types
            relationship_type: The relationship type to evaluate
            
        Returns:
            Dictionary with precision, recall, and f1 scores
        """
        tp = sum(p == relationship_type and g == relationship_type 
                for p, g in zip(predictions, ground_truth))
        fp = sum(p == relationship_type and g != relationship_type 
                for p, g in zip(predictions, ground_truth))
        fn = sum(p != relationship_type and g == relationship_type 
                for p, g in zip(predictions, ground_truth))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    @staticmethod
    def calculate_macro_metrics(
        predictions: List[str],
        ground_truth: List[str]
    ) -> Dict[str, float]:
        """
        Calculate macro-averaged metrics across all relationship types.
        
        Args:
            predictions: List of predicted relationship types
            ground_truth: List of ground truth relationship types
            
        Returns:
            Dictionary with macro-averaged metrics
        """
        # Get unique relationship types
        all_types = set(predictions + ground_truth)
        
        metrics_by_type = {}
        for rel_type in all_types:
            metrics_by_type[rel_type] = EvaluationMetrics.calculate_precision_recall_f1(
                predictions, ground_truth, rel_type
            )
        
        # Calculate macro averages
        macro_precision = sum(m["precision"] for m in metrics_by_type.values()) / len(metrics_by_type)
        macro_recall = sum(m["recall"] for m in metrics_by_type.values()) / len(metrics_by_type)
        macro_f1 = sum(m["f1"] for m in metrics_by_type.values()) / len(metrics_by_type)
        
        return {
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "by_type": metrics_by_type
        }
    
    @staticmethod
    def calculate_confusion_matrix(
        predictions: List[str],
        ground_truth: List[str]
    ) -> Dict[str, Dict[str, int]]:
        """
        Calculate confusion matrix.
        
        Args:
            predictions: List of predicted relationship types
            ground_truth: List of ground truth relationship types
            
        Returns:
            Confusion matrix as nested dictionary
        """
        confusion = defaultdict(lambda: defaultdict(int))
        
        for pred, true in zip(predictions, ground_truth):
            confusion[true][pred] += 1
        
        return dict(confusion)

