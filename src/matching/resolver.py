"""Global Resolution: Solve optimal N:M matching assignment."""

import pandas as pd
import logging
import json

from openai import OpenAI
from ..config import OPENAI_API_KEY, OPENAI_MODEL, MATCH_CONFIDENCE_THRESHOLD, VOLUME_TOLERANCE

logger = logging.getLogger(__name__)


class GlobalResolver:
    """Resolves N:M matching using LLM reasoning with volume validation."""
    
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or OPENAI_API_KEY
        self.model = model or OPENAI_MODEL
        self.client = OpenAI(api_key=self.api_key)
        logger.info("Initialized GlobalResolver")
    
    def _validate_volume_balance(self, order_ids: list, trade_ids: list, 
                                  orders_data: list, trades_data: list) -> tuple:
        """Validate that order volumes = trade volumes (with tolerance)."""
        orders_lookup = {o['order_id']: o['volume'] for o in orders_data}
        trades_lookup = {t['trade_id']: t['volume'] for t in trades_data}
        
        order_vol = sum(orders_lookup.get(oid, 0) for oid in order_ids)
        trade_vol = sum(trades_lookup.get(tid, 0) for tid in trade_ids)
        
        is_valid = abs(order_vol - trade_vol) <= VOLUME_TOLERANCE
        return is_valid, order_vol, trade_vol
    
    def _llm_resolve_group(self, orders_data: list, trades_data: list, product_code: str, side: str) -> dict:
        prompt = f"""You are a trade reconciliation expert. Match orders to trades.

Product: {product_code}, Side: {side}

ORDERS: {json.dumps(orders_data)}
TRADES: {json.dumps(trades_data)}

CRITICAL RULES:
1. SUM of matched order volumes MUST EQUAL sum of matched trade volumes (tolerance: 1 unit)
2. Do NOT match if volumes don't balance
3. 1:1 = exact volume match
4. N:1 = multiple orders aggregate to ONE trade (order sum = trade volume)
5. 1:N = one order splits into multiple trades (order volume = trade sum)
6. Only match if volume balance is satisfied

For each match group, verify: sum(order_volumes) == sum(trade_volumes)

Respond with JSON:
{{
    "matches": [
        {{"order_ids": [...], "trade_ids": [...], "match_confidence": 0-1, "reasoning": "why", "order_volume_sum": X, "trade_volume_sum": Y}}
    ],
    "unmatched_orders": [],
    "unmatched_trades": []
}}"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a trade reconciliation expert. CRITICAL: Only match when order volume sum equals trade volume sum. Respond with valid JSON only."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=1500
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            logger.error(f"LLM resolution error: {e}")
            return {
                "matches": [],
                "unmatched_orders": [o['order_id'] for o in orders_data],
                "unmatched_trades": [t['trade_id'] for t in trades_data],
            }
    
    def resolve_by_group(self, orders: pd.DataFrame, trades: pd.DataFrame, scored_edges: pd.DataFrame = None) -> dict:
        """Resolve matches by grouping orders/trades by instrument."""
        logger.info("Resolving matches by instrument groups...")
        
        all_matches = []
        all_unmatched_orders = []
        all_unmatched_trades = []
        review_queue = []
        
        order_groups = orders.groupby(['product_code', 'side'])
        trade_groups = trades.groupby(['product_code', 'side'])
        
        for (product, side), order_group in order_groups:
            logger.info(f"Processing group: {product} / {side}")
            
            if (product, side) not in trade_groups.groups:
                logger.warning(f"No trades for {product}/{side}")
                all_unmatched_orders.extend(order_group['order_id'].tolist())
                continue
            
            trade_group = trade_groups.get_group((product, side))
            
            orders_data = [{'order_id': o['order_id'], 'volume': float(o['volume']), 'price': float(o['price'])} 
                          for _, o in order_group.iterrows()]
            trades_data = [{'trade_id': t['trade_id'], 'volume': float(t['volume']), 'price': float(t['price'])} 
                          for _, t in trade_group.iterrows()]
            
            resolution = self._llm_resolve_group(orders_data, trades_data, product, side)
            
            used_order_ids = set()
            used_trade_ids = set()
            
            for match in resolution.get('matches', []):
                order_ids = match.get('order_ids', [])
                trade_ids = match.get('trade_ids', [])
                
                # VALIDATE volume balance
                is_valid, order_vol, trade_vol = self._validate_volume_balance(
                    order_ids, trade_ids, orders_data, trades_data
                )
                
                if not is_valid:
                    logger.warning(f"Rejecting match - volume mismatch: orders={order_vol}, trades={trade_vol}")
                    continue
                
                # Determine match type
                n_orders, n_trades = len(order_ids), len(trade_ids)
                if n_orders == 1 and n_trades == 1:
                    match_type = "1-to-1"
                elif n_orders > 1 and n_trades == 1:
                    match_type = "many-to-1"
                elif n_orders == 1 and n_trades > 1:
                    match_type = "1-to-many"
                else:
                    match_type = "many-to-many"
                
                match_record = {
                    'product_code': product,
                    'side': side,
                    'order_ids': order_ids,
                    'trade_ids': trade_ids,
                    'match_type': match_type,
                    'confidence': match.get('match_confidence', 0.0),
                    'reasoning': match.get('reasoning', ''),
                    'order_volume': order_vol,
                    'trade_volume': trade_vol,
                }
                
                used_order_ids.update(order_ids)
                used_trade_ids.update(trade_ids)
                
                if match_record['confidence'] < MATCH_CONFIDENCE_THRESHOLD:
                    review_queue.append(match_record)
                else:
                    all_matches.append(match_record)
            
            # Track unmatched from this group
            group_order_ids = set(o['order_id'] for o in orders_data)
            group_trade_ids = set(t['trade_id'] for t in trades_data)
            all_unmatched_orders.extend(group_order_ids - used_order_ids)
            all_unmatched_trades.extend(group_trade_ids - used_trade_ids)
        
        # Find orphan trades (products with no orders)
        all_trade_keys = set(trades.apply(lambda x: (x['product_code'], x['side']), axis=1))
        all_order_keys = set(orders.apply(lambda x: (x['product_code'], x['side']), axis=1))
        for key in (all_trade_keys - all_order_keys):
            orphan_trades = trades[(trades['product_code'] == key[0]) & (trades['side'] == key[1])]['trade_id'].tolist()
            all_unmatched_trades.extend(orphan_trades)
        
        return {
            'matches': all_matches,
            'unmatched_orders': list(all_unmatched_orders),
            'unmatched_trades': list(all_unmatched_trades),
            'review_queue': review_queue,
            'total_matched': len(all_matches),
        }


def resolve_matches(orders: pd.DataFrame, trades: pd.DataFrame, scored_edges: pd.DataFrame = None) -> dict:
    """Resolve matches using global resolver."""
    resolver = GlobalResolver()
    return resolver.resolve_by_group(orders, trades, scored_edges)
