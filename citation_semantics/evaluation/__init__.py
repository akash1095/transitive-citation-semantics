"""
Evaluation Module

Framework for evaluating relationship extraction quality:
- Claude Sonnet 4.5 as evaluator
- Evaluation metrics (precision, recall, F1)
- Agreement scores
- Result analysis
"""

from citation_semantics.evaluation.evaluator import Evaluator
from citation_semantics.evaluation.metrics import EvaluationMetrics
from citation_semantics.evaluation.anthropic_client import AnthropicClient

__all__ = [
    "Evaluator",
    "EvaluationMetrics",
    "AnthropicClient",
]

