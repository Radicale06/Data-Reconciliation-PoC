"""
Ingestion module for loading and processing raw data.
Implements Bronze (raw) and Silver (canonical) layers.
"""

from .bronze import load_raw_orders, load_raw_trades
from .silver import canonicalize_orders, canonicalize_trades, filter_cleared_trades

__all__ = [
    'load_raw_orders',
    'load_raw_trades', 
    'canonicalize_orders',
    'canonicalize_trades',
    'filter_cleared_trades',
]
