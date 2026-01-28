"""
Matching module for candidate generation, scoring, and resolution.
"""

from .candidates import generate_candidates
from .scoring import score_candidates, EdgeScorer
from .resolver import GlobalResolver, resolve_matches

__all__ = [
    'generate_candidates',
    'score_candidates',
    'EdgeScorer',
    'GlobalResolver',
    'resolve_matches',
]
