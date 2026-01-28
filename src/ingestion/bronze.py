"""Bronze Layer: Raw data loading."""

import pandas as pd
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_raw_orders(filepath: Path) -> pd.DataFrame:
    """Load raw orders from CSV."""
    logger.info(f"Loading raw orders from {filepath}")
    df = pd.read_csv(filepath, low_memory=False)
    df = df[df['RecordType'] == 'Order'].copy()
    logger.info(f"Loaded {len(df)} raw orders")
    return df


def load_raw_trades(filepath: Path) -> pd.DataFrame:
    """Load raw trades from CSV."""
    logger.info(f"Loading raw trades from {filepath}")
    df = pd.read_csv(filepath, low_memory=False)
    df = df[df['RecordType'] == 'Trade'].copy()
    logger.info(f"Loaded {len(df)} raw trades")
    return df
