"""Candidate Generation: Create shortlist of plausible order-trade pairs."""

import pandas as pd
import numpy as np
import logging

from ..config import CANDIDATE_TOP_K

logger = logging.getLogger(__name__)


def _instrument_similarity(order: pd.Series, trade: pd.Series) -> float:
    if order.get('product_code') != trade.get('product_code'):
        return 0.0
    
    score = 1.0
    if pd.notna(order.get('expiry')) and pd.notna(trade.get('expiry')):
        if order['expiry'] != trade['expiry']:
            score *= 0.5
    if pd.notna(order.get('option_type')) and pd.notna(trade.get('option_type')):
        if order['option_type'] != trade['option_type']:
            score *= 0.5
    return score


def _side_match(order: pd.Series, trade: pd.Series) -> bool:
    order_side = order.get('side', '').lower() if pd.notna(order.get('side')) else ''
    trade_side = trade.get('side', '').lower() if pd.notna(trade.get('side')) else ''
    return order_side == trade_side


def _volume_proximity(order_vol: float, trade_vol: float) -> float:
    if pd.isna(order_vol) or pd.isna(trade_vol) or order_vol == 0:
        return 0.0
    return min(order_vol, trade_vol) / max(order_vol, trade_vol)


def _price_proximity(order_price: float, trade_price: float) -> float:
    if pd.isna(order_price) or pd.isna(trade_price):
        return 0.5
    if order_price == 0 and trade_price == 0:
        return 1.0
    if order_price == 0 or trade_price == 0:
        return 0.0
    diff = abs(order_price - trade_price) / max(order_price, trade_price)
    return max(0.0, 1.0 - diff * 10)


def _token_overlap(order_tokens: list, trade_tokens: list) -> float:
    if not order_tokens or not trade_tokens:
        return 0.0
    order_set = set(str(t).lower() for t in order_tokens if pd.notna(t))
    trade_set = set(str(t).lower() for t in trade_tokens if pd.notna(t))
    if not order_set or not trade_set:
        return 0.0
    intersection = order_set.intersection(trade_set)
    union = order_set.union(trade_set)
    return len(intersection) / len(union) if union else 0.0


def generate_candidates(orders: pd.DataFrame, trades: pd.DataFrame, top_k: int = None) -> pd.DataFrame:
    """Generate candidate order-trade pairs for scoring."""
    if top_k is None:
        top_k = CANDIDATE_TOP_K
    
    logger.info(f"Generating candidates from {len(orders)} orders x {len(trades)} trades")
    
    candidates = []
    
    for trade_idx, trade in trades.iterrows():
        trade_candidates = []
        
        for order_idx, order in orders.iterrows():
            if not _side_match(order, trade):
                continue
            
            inst_score = _instrument_similarity(order, trade)
            if inst_score == 0:
                continue
            
            vol_score = _volume_proximity(order.get('volume', 0), trade.get('volume', 0))
            price_score = _price_proximity(order.get('price', 0), trade.get('price', 0))
            
            token_score = 0.0
            if 'normalized_tokens' in order and 'normalized_tokens' in trade:
                token_score = _token_overlap(
                    order.get('normalized_tokens', []),
                    trade.get('normalized_tokens', [])
                )
            
            coarse_score = inst_score * 0.3 + vol_score * 0.3 + price_score * 0.3 + token_score * 0.1
            
            trade_candidates.append({
                'order_id': order.get('order_id'),
                'trade_id': trade.get('trade_id'),
                'order_idx': order_idx,
                'trade_idx': trade_idx,
                'coarse_score': coarse_score,
                'instrument_score': inst_score,
                'volume_score': vol_score,
                'price_score': price_score,
                'token_score': token_score,
            })
        
        trade_candidates.sort(key=lambda x: x['coarse_score'], reverse=True)
        candidates.extend(trade_candidates[:top_k])
    
    candidates_df = pd.DataFrame(candidates)
    logger.info(f"Generated {len(candidates_df)} candidate pairs")
    return candidates_df
