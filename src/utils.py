"""
Utility functions for the Order-Trade Reconciliation PoC.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
import json


def safe_json_dumps(obj: Any, **kwargs) -> str:
    """JSON dumps with handling for numpy/pandas types."""
    def default_handler(o):
        if isinstance(o, (np.integer, np.floating)):
            return float(o)
        elif isinstance(o, np.ndarray):
            return o.tolist()
        elif isinstance(o, pd.Timestamp):
            return o.isoformat()
        elif pd.isna(o):
            return None
        return str(o)
    
    return json.dumps(obj, default=default_handler, **kwargs)


def flatten_dict(d: Dict, parent_key: str = '', sep: str = '_') -> Dict:
    """Flatten nested dictionary."""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def calculate_vwap(volumes: List[float], prices: List[float]) -> float:
    """Calculate volume-weighted average price."""
    if not volumes or not prices or len(volumes) != len(prices):
        return 0.0
    
    total_value = sum(v * p for v, p in zip(volumes, prices) if v > 0 and p > 0)
    total_volume = sum(v for v in volumes if v > 0)
    
    return total_value / total_volume if total_volume > 0 else 0.0


def format_currency(value: float, decimals: int = 4) -> str:
    """Format a currency value."""
    if pd.isna(value):
        return "N/A"
    return f"{value:,.{decimals}f}"


def format_volume(value: float) -> str:
    """Format a volume value."""
    if pd.isna(value):
        return "N/A"
    return f"{value:,.0f}"
