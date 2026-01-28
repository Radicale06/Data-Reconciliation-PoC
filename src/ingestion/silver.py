"""Silver Layer: Data canonicalization."""

import pandas as pd
import numpy as np
import logging

from ..config import ORDER_COLUMNS, TRADE_COLUMNS

logger = logging.getLogger(__name__)


def _parse_datetime(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series([pd.NaT] * len(df))
    return pd.to_datetime(df[col], errors='coerce', dayfirst=True)


def _normalize_side(side: str) -> str:
    if pd.isna(side):
        return None
    side = str(side).strip().upper()
    if side in ['BUY', 'B', '1']:
        return 'Buy'
    elif side in ['SELL', 'S', '-1', '2']:
        return 'Sell'
    return side


def canonicalize_orders(df: pd.DataFrame, order_ids: list = None) -> pd.DataFrame:
    """Transform raw orders to canonical format."""
    logger.info("Canonicalizing orders...")
    
    canonical = pd.DataFrame()
    for raw_col, canonical_col in ORDER_COLUMNS.items():
        if raw_col in df.columns:
            canonical[canonical_col] = df[raw_col].copy()
        else:
            canonical[canonical_col] = None
    
    if order_ids is not None:
        canonical = canonical[canonical['order_id'].isin(order_ids)].copy()
    
    # Normalize types
    canonical['volume'] = pd.to_numeric(canonical['volume'], errors='coerce')
    canonical['price'] = pd.to_numeric(canonical['price'], errors='coerce')
    canonical['strike_price'] = pd.to_numeric(canonical['strike_price'], errors='coerce')
    canonical['side'] = canonical['side'].apply(_normalize_side)
    canonical['trade_datetime'] = _parse_datetime(df, 'TradeDateTime')
    canonical['product_code'] = canonical['product_code'].str.strip().str.upper()
    
    # Instrument key
    canonical['instrument_key'] = (
        canonical['product_code'].fillna('') + '_' +
        canonical['expiry'].fillna('').astype(str) + '_' +
        canonical['strike_price'].fillna('').astype(str) + '_' +
        canonical['option_type'].fillna('').astype(str)
    )
    
    logger.info(f"Canonicalized {len(canonical)} orders")
    return canonical.reset_index(drop=True)


def canonicalize_trades(df: pd.DataFrame, trade_ids: list = None) -> pd.DataFrame:
    """Transform raw trades to canonical format."""
    logger.info("Canonicalizing trades...")
    
    canonical = pd.DataFrame()
    for raw_col, canonical_col in TRADE_COLUMNS.items():
        if raw_col in df.columns:
            canonical[canonical_col] = df[raw_col].copy()
        else:
            canonical[canonical_col] = None
    
    if trade_ids is not None:
        canonical = canonical[canonical['trade_id'].isin(trade_ids)].copy()
    
    # Normalize types
    canonical['volume'] = pd.to_numeric(canonical['volume'], errors='coerce')
    canonical['price'] = pd.to_numeric(canonical['price'], errors='coerce')
    canonical['strike_price'] = pd.to_numeric(canonical['strike_price'], errors='coerce')
    canonical['side'] = canonical['side'].apply(_normalize_side)
    canonical['trade_datetime'] = _parse_datetime(df, 'TradeDateTime')
    canonical['product_code'] = canonical['product_code'].str.strip().str.upper()
    
    # Instrument key
    canonical['instrument_key'] = (
        canonical['product_code'].fillna('') + '_' +
        canonical['expiry'].fillna('').astype(str) + '_' +
        canonical['strike_price'].fillna('').astype(str) + '_' +
        canonical['option_type'].fillna('').astype(str)
    )
    
    logger.info(f"Canonicalized {len(canonical)} trades")
    return canonical.reset_index(drop=True)


def filter_cleared_trades(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to Cleared trades only, keep latest per TradeID."""
    logger.info("Filtering to cleared trades...")
    
    if 'business_state' in df.columns:
        cleared = df[df['business_state'] == 'Cleared'].copy()
    else:
        cleared = df.copy()
        logger.warning("No business_state column, using all trades")
    
    if 'trade_id' in cleared.columns and 'trade_datetime' in cleared.columns:
        cleared = cleared.sort_values('trade_datetime', ascending=False)
        cleared = cleared.drop_duplicates(subset=['trade_id'], keep='first')
    
    logger.info(f"Filtered to {len(cleared)} cleared trades")
    return cleared.reset_index(drop=True)
