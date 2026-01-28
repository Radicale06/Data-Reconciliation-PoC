"""
Evaluation Metrics for Order-Trade Reconciliation.
Compares predicted matches against ground truth.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Set, Tuple

logger = logging.getLogger(__name__)


class MatchEvaluator:
    """
    Evaluates matching results against ground truth test scenarios.
    """
    
    def __init__(self, ground_truth: Dict):
        """
        Initialize evaluator with ground truth.
        
        Args:
            ground_truth: Dictionary from load_test_scenarios()
        """
        self.ground_truth = ground_truth
        self._build_expected_matches()
        
        logger.info(f"Initialized MatchEvaluator with {len(ground_truth)} scenarios")
    
    def _build_expected_matches(self):
        """Build expected match sets from ground truth."""
        self.expected_matches = {}
        self.expected_groups = {}
        
        for scenario_name, scenario in self.ground_truth.items():
            order_ids = set()
            trade_ids = set()
            
            for order in scenario['orders']:
                if pd.notna(order.get('order_id')):
                    order_ids.add(order['order_id'])
            
            for trade in scenario['trades']:
                if pd.notna(trade.get('trade_id')):
                    trade_ids.add(trade['trade_id'])
            
            # The expected match is that ALL orders in this group match ALL trades
            self.expected_groups[scenario_name] = {
                'order_ids': order_ids,
                'trade_ids': trade_ids,
                'match_type': self._infer_match_type(scenario_name, order_ids, trade_ids)
            }
            
            # Store individual expected pairs (for 1:1 or cartesian for N:M)
            for order_id in order_ids:
                for trade_id in trade_ids:
                    key = (order_id, trade_id)
                    self.expected_matches[key] = scenario_name
    
    def _infer_match_type(self, name: str, order_ids: Set, trade_ids: Set) -> str:
        """Infer match type from scenario name and counts."""
        name_lower = name.lower()
        
        n_orders = len(order_ids)
        n_trades = len(trade_ids)
        
        if n_orders == 1 and n_trades == 1:
            return "1-to-1"
        elif n_orders > 1 and n_trades == 1:
            return "many-to-1"
        elif n_orders == 1 and n_trades > 1:
            return "1-to-many"
        else:
            return "many-to-many"
    
    def evaluate(self, predicted_matches: List[Dict]) -> Dict:
        """
        Evaluate predicted matches against ground truth.
        
        Args:
            predicted_matches: List of match dictionaries with order_ids and trade_ids
            
        Returns:
            Evaluation results dictionary
        """
        logger.info(f"Evaluating {len(predicted_matches)} predicted matches...")
        
        # Build predicted pairs set
        predicted_pairs = set()
        predicted_groups = []
        
        for match in predicted_matches:
            order_ids = match.get('order_ids', [])
            trade_ids = match.get('trade_ids', [])
            
            predicted_groups.append({
                'order_ids': set(order_ids),
                'trade_ids': set(trade_ids),
            })
            
            for order_id in order_ids:
                for trade_id in trade_ids:
                    predicted_pairs.add((order_id, trade_id))
        
        # Calculate pair-level metrics
        expected_pairs = set(self.expected_matches.keys())
        
        true_positives = predicted_pairs.intersection(expected_pairs)
        false_positives = predicted_pairs - expected_pairs
        false_negatives = expected_pairs - predicted_pairs
        
        precision = len(true_positives) / len(predicted_pairs) if predicted_pairs else 0.0
        recall = len(true_positives) / len(expected_pairs) if expected_pairs else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Calculate group-level metrics (scenario matching)
        scenario_results = {}
        
        for scenario_name, expected in self.expected_groups.items():
            expected_orders = expected['order_ids']
            expected_trades = expected['trade_ids']
            
            # Find the predicted group that best matches this scenario
            best_match = None
            best_order_overlap = 0
            best_trade_overlap = 0
            
            for pred_group in predicted_groups:
                order_overlap = len(pred_group['order_ids'].intersection(expected_orders))
                trade_overlap = len(pred_group['trade_ids'].intersection(expected_trades))
                
                if order_overlap > best_order_overlap or (
                    order_overlap == best_order_overlap and trade_overlap > best_trade_overlap
                ):
                    best_order_overlap = order_overlap
                    best_trade_overlap = trade_overlap
                    best_match = pred_group
            
            # Calculate scenario accuracy
            if best_match:
                order_precision = best_order_overlap / len(best_match['order_ids']) if best_match['order_ids'] else 0
                order_recall = best_order_overlap / len(expected_orders) if expected_orders else 0
                trade_precision = best_trade_overlap / len(best_match['trade_ids']) if best_match['trade_ids'] else 0
                trade_recall = best_trade_overlap / len(expected_trades) if expected_trades else 0
                
                exact_match = (
                    best_match['order_ids'] == expected_orders and
                    best_match['trade_ids'] == expected_trades
                )
            else:
                order_precision = order_recall = trade_precision = trade_recall = 0.0
                exact_match = False
            
            scenario_results[scenario_name] = {
                'expected_orders': len(expected_orders),
                'expected_trades': len(expected_trades),
                'match_type': expected['match_type'],
                'order_precision': order_precision,
                'order_recall': order_recall,
                'trade_precision': trade_precision,
                'trade_recall': trade_recall,
                'exact_match': exact_match,
            }
        
        # Overall scenario accuracy
        exact_matches = sum(1 for r in scenario_results.values() if r['exact_match'])
        scenario_accuracy = exact_matches / len(scenario_results) if scenario_results else 0.0
        
        results = {
            'pair_metrics': {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'true_positives': len(true_positives),
                'false_positives': len(false_positives),
                'false_negatives': len(false_negatives),
            },
            'scenario_results': scenario_results,
            'scenario_accuracy': scenario_accuracy,
            'exact_matches': exact_matches,
            'total_scenarios': len(scenario_results),
        }
        
        logger.info(f"Evaluation complete: P={precision:.2%}, R={recall:.2%}, F1={f1:.2%}")
        logger.info(f"Scenario accuracy: {scenario_accuracy:.2%} ({exact_matches}/{len(scenario_results)})")
        
        return results
    
    def print_report(self, results: Dict):
        """Print a formatted evaluation report."""
        print("\n" + "="*60)
        print("RECONCILIATION EVALUATION REPORT")
        print("="*60)
        
        print("\n📊 PAIR-LEVEL METRICS:")
        pm = results['pair_metrics']
        print(f"  Precision:      {pm['precision']:.2%}")
        print(f"  Recall:         {pm['recall']:.2%}")
        print(f"  F1 Score:       {pm['f1_score']:.2%}")
        print(f"  True Positives:  {pm['true_positives']}")
        print(f"  False Positives: {pm['false_positives']}")
        print(f"  False Negatives: {pm['false_negatives']}")
        
        print("\n📋 SCENARIO RESULTS:")
        for name, sr in results['scenario_results'].items():
            status = "✓" if sr['exact_match'] else "✗"
            print(f"\n  {status} {name}")
            print(f"    Type: {sr['match_type']}")
            print(f"    Orders: {sr['expected_orders']}, Trades: {sr['expected_trades']}")
            print(f"    Order P/R: {sr['order_precision']:.0%}/{sr['order_recall']:.0%}")
            print(f"    Trade P/R: {sr['trade_precision']:.0%}/{sr['trade_recall']:.0%}")
        
        print("\n" + "-"*60)
        print(f"📈 OVERALL SCENARIO ACCURACY: {results['scenario_accuracy']:.1%}")
        print(f"   ({results['exact_matches']}/{results['total_scenarios']} scenarios matched exactly)")
        print("="*60 + "\n")


def calculate_precision_recall(
    predicted: Set[Tuple],
    expected: Set[Tuple]
) -> Dict:
    """
    Calculate precision, recall, and F1 for pair sets.
    
    Args:
        predicted: Set of predicted (order_id, trade_id) pairs
        expected: Set of expected (order_id, trade_id) pairs
        
    Returns:
        Dictionary with metrics
    """
    tp = len(predicted.intersection(expected))
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'true_positives': tp,
        'false_positives': fp,
        'false_negatives': fn,
    }


def evaluate_matches(
    predicted_matches: List[Dict],
    ground_truth: Dict
) -> Dict:
    """
    Convenience function to evaluate matches.
    
    Args:
        predicted_matches: List of predicted matches
        ground_truth: Ground truth from load_test_scenarios()
        
    Returns:
        Evaluation results
    """
    evaluator = MatchEvaluator(ground_truth)
    return evaluator.evaluate(predicted_matches)
