"""
Evaluation module for measuring matching accuracy.
"""

from .metrics import evaluate_matches, calculate_precision_recall, MatchEvaluator

__all__ = [
    'evaluate_matches',
    'calculate_precision_recall',
    'MatchEvaluator',
]
