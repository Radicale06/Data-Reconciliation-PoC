"""Probabilistic Edge Scoring for candidate pairs."""

import pandas as pd
import numpy as np
import logging
import json

from openai import OpenAI
from ..config import OPENAI_API_KEY, OPENAI_MODEL, PRICE_TOLERANCE_PCT

logger = logging.getLogger(__name__)


class EdgeScorer:
    """Scores candidate pairs using features + LLM reasoning."""
    
    def __init__(self, use_llm: bool = True, api_key: str = None, model: str = None):
        self.use_llm = use_llm
        self.api_key = api_key or OPENAI_API_KEY
        self.model = model or OPENAI_MODEL
        if use_llm:
            self.client = OpenAI(api_key=self.api_key)
        logger.info(f"Initialized EdgeScorer (use_llm={use_llm})")
    
    def _feature_score(self, order: pd.Series, trade: pd.Series, candidate: pd.Series) -> tuple:
        evidence = {}
        score = 0.0
        weights_sum = 0.0
        
        # Volume match (0.25)
        vol_order = order.get('volume', 0)
        vol_trade = trade.get('volume', 0)
        if vol_order > 0 and vol_trade > 0:
            vol_ratio = min(vol_order, vol_trade) / max(vol_order, vol_trade)
            vol_score = 1.0 if vol_order == vol_trade else vol_ratio
            score += vol_score * 0.25
            weights_sum += 0.25
            evidence['volume_match'] = {'order_vol': vol_order, 'trade_vol': vol_trade, 'score': vol_score}
        
        # Price match (0.25)
        price_order = order.get('price', 0)
        price_trade = trade.get('price', 0)
        if price_order > 0 and price_trade > 0:
            price_diff = abs(price_order - price_trade) / price_order
            if price_diff <= PRICE_TOLERANCE_PCT:
                price_score = 1.0 - (price_diff / PRICE_TOLERANCE_PCT) * 0.5
            else:
                price_score = max(0, 0.5 - price_diff)
            score += price_score * 0.25
            weights_sum += 0.25
            evidence['price_match'] = {'order_price': price_order, 'trade_price': price_trade, 'score': price_score}
        
        # Instrument match (0.2)
        inst_score = candidate.get('instrument_score', 0)
        score += inst_score * 0.2
        weights_sum += 0.2
        evidence['instrument_match'] = {'score': inst_score}
        
        # Token overlap (0.15)
        token_score = candidate.get('token_score', 0)
        score += token_score * 0.15
        weights_sum += 0.15
        evidence['token_overlap'] = {'score': token_score}
        
        # ID overlap (0.15)
        order_ids = set(str(x) for x in order.get('extracted_ids', []) if x)
        trade_ids = set(str(x) for x in trade.get('extracted_ids', []) if x)
        if order_ids and trade_ids:
            id_overlap = len(order_ids.intersection(trade_ids))
            id_score = id_overlap / max(len(order_ids), len(trade_ids))
            score += id_score * 0.15
            weights_sum += 0.15
            evidence['id_overlap'] = {'overlap': id_overlap, 'score': id_score}
        
        if weights_sum > 0:
            score = score / weights_sum
        
        return min(score, 1.0), evidence
    
    def _llm_score(self, order: pd.Series, trade: pd.Series, feature_evidence: dict) -> tuple:
        prompt = f"""Analyze whether this Order and Trade represent the same transaction.

ORDER: ID={order.get('order_id')}, {order.get('product_code')}, {order.get('side')}, Vol={order.get('volume')}, Price={order.get('price')}
TRADE: ID={trade.get('trade_id')}, {trade.get('product_code')}, {trade.get('side')}, Vol={trade.get('volume')}, Price={trade.get('price')}

FEATURES: {json.dumps(feature_evidence, default=str)}

Consider volume splits, aggregations, and VWAP scenarios.

Respond with JSON: {{"match_probability": 0-1, "reasoning": "brief why", "match_type": "exact_1to1|partial_split|aggregation_source|vwap_component|unlikely"}}"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a trade matching expert. Respond with valid JSON only."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=300
            )
            result = json.loads(response.choices[0].message.content)
            return result.get('match_probability', 0.5), result.get('reasoning', ''), result.get('match_type', 'unknown')
        except Exception as e:
            logger.error(f"LLM scoring error: {e}")
            return 0.5, str(e), 'error'
    
    def score_pair(self, order: pd.Series, trade: pd.Series, candidate: pd.Series) -> dict:
        """Score a single order-trade pair."""
        feature_score, evidence = self._feature_score(order, trade, candidate)
        
        result = {
            'order_id': order.get('order_id'),
            'trade_id': trade.get('trade_id'),
            'feature_score': feature_score,
            'evidence': evidence,
        }
        
        if self.use_llm:
            llm_prob, reasoning, match_type = self._llm_score(order, trade, evidence)
            combined_score = feature_score * 0.4 + llm_prob * 0.6
            result.update({
                'llm_probability': llm_prob,
                'llm_reasoning': reasoning,
                'match_type': match_type,
                'p_match': combined_score
            })
        else:
            result['p_match'] = feature_score
            result['match_type'] = 'feature_only'
        
        return result


def score_candidates(candidates: pd.DataFrame, orders: pd.DataFrame, trades: pd.DataFrame, use_llm: bool = True) -> pd.DataFrame:
    """Score all candidate pairs."""
    logger.info(f"Scoring {len(candidates)} candidate pairs...")
    
    scorer = EdgeScorer(use_llm=use_llm)
    orders_lookup = orders.set_index('order_id')
    trades_lookup = trades.set_index('trade_id')
    
    scored_edges = []
    
    for idx, candidate in candidates.iterrows():
        order_id = candidate['order_id']
        trade_id = candidate['trade_id']
        
        if order_id not in orders_lookup.index or trade_id not in trades_lookup.index:
            continue
        
        order = orders_lookup.loc[order_id]
        trade = trades_lookup.loc[trade_id]
        
        logger.info(f"Scoring pair {idx+1}/{len(candidates)}: Order {order_id} <-> Trade {trade_id}")
        
        result = scorer.score_pair(order, trade, candidate)
        result['coarse_score'] = candidate['coarse_score']
        scored_edges.append(result)
    
    scored_df = pd.DataFrame(scored_edges)
    if 'p_match' in scored_df.columns:
        scored_df = scored_df.sort_values('p_match', ascending=False)
    
    logger.info(f"Scored {len(scored_df)} edges")
    return scored_df
