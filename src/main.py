"""Main Pipeline Orchestration for Order-Trade Reconciliation."""

import logging
import json
from datetime import datetime

import pandas as pd

from .config import ORDERS_RAW_FILE, TRADES_RAW_FILE, OUTPUT_DIR, POC_SAMPLE_SIZE
from .ingestion import load_raw_orders, load_raw_trades, canonicalize_orders, canonicalize_trades, filter_cleared_trades
from .enrichment import SemanticEnricher, enrich_orders, enrich_trades
from .matching import generate_candidates, score_candidates, resolve_matches

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ReconciliationPipeline:
    """End-to-end reconciliation pipeline."""
    
    def __init__(self, use_llm: bool = True, sample_size: int = None):
        self.use_llm = use_llm
        self.sample_size = sample_size if sample_size is not None else POC_SAMPLE_SIZE
        self.enricher = SemanticEnricher() if use_llm else None
        
        self.raw_orders = None
        self.raw_trades = None
        self.canonical_orders = None
        self.canonical_trades = None
        self.enriched_orders = None
        self.enriched_trades = None
        self.candidates = None
        self.scored_edges = None
        self.resolution = None
        
        logger.info(f"Initialized pipeline (use_llm={use_llm}, sample_size={self.sample_size})")
    
    def run_bronze_layer(self):
        logger.info("=" * 60)
        logger.info("STEP 1: BRONZE LAYER")
        logger.info("=" * 60)
        
        self.raw_orders = load_raw_orders(ORDERS_RAW_FILE)
        self.raw_trades = load_raw_trades(TRADES_RAW_FILE)
        logger.info(f"Loaded {len(self.raw_orders)} orders, {len(self.raw_trades)} trades")
        return self
    
    def run_silver_layer(self):
        logger.info("=" * 60)
        logger.info("STEP 2: SILVER LAYER")
        logger.info("=" * 60)
        
        self.canonical_orders = canonicalize_orders(self.raw_orders)
        self.canonical_trades = canonicalize_trades(self.raw_trades)
        self.canonical_trades = filter_cleared_trades(self.canonical_trades)
        
        if self.sample_size and self.sample_size > 0:
            logger.info(f"Sampling {self.sample_size} orders...")
            self.canonical_orders = self.canonical_orders.head(self.sample_size)
            order_keys = set(self.canonical_orders.apply(lambda x: (x['product_code'], x['side']), axis=1))
            self.canonical_trades = self.canonical_trades[
                self.canonical_trades.apply(lambda x: (x['product_code'], x['side']) in order_keys, axis=1)
            ]
        
        logger.info(f"Canonical: {len(self.canonical_orders)} orders, {len(self.canonical_trades)} trades")
        return self
    
    def run_enrichment(self):
        logger.info("=" * 60)
        logger.info("STEP 3: SEMANTIC ENRICHMENT")
        logger.info("=" * 60)
        
        if self.use_llm:
            self.enriched_orders = enrich_orders(self.canonical_orders, self.enricher)
            self.enriched_trades = enrich_trades(self.canonical_trades, self.enricher)
        else:
            self.enriched_orders = self.canonical_orders.copy()
            self.enriched_trades = self.canonical_trades.copy()
            for col in ['extracted_ids', 'counterparty', 'participant_tags', 'normalized_tokens', 'context_hints', 'enrichment_confidence']:
                self.enriched_orders[col] = None
                self.enriched_trades[col] = None
            logger.info("Skipping LLM enrichment")
        return self
    
    def run_candidate_generation(self):
        logger.info("=" * 60)
        logger.info("STEP 4: CANDIDATE GENERATION")
        logger.info("=" * 60)
        
        self.candidates = generate_candidates(self.enriched_orders, self.enriched_trades)
        logger.info(f"Generated {len(self.candidates)} candidate pairs")
        return self
    
    def run_scoring(self):
        logger.info("=" * 60)
        logger.info("STEP 5: EDGE SCORING")
        logger.info("=" * 60)
        
        self.scored_edges = score_candidates(self.candidates, self.enriched_orders, self.enriched_trades, use_llm=self.use_llm)
        logger.info(f"Scored {len(self.scored_edges)} edges")
        return self
    
    def run_resolution(self):
        logger.info("=" * 60)
        logger.info("STEP 6: GLOBAL RESOLUTION")
        logger.info("=" * 60)
        
        self.resolution = resolve_matches(self.enriched_orders, self.enriched_trades, self.scored_edges)
        logger.info(f"Resolved {self.resolution['total_matched']} match groups")
        logger.info(f"Unmatched: {len(self.resolution['unmatched_orders'])} orders, {len(self.resolution['unmatched_trades'])} trades")
        return self
    
    def save_results(self):
        logger.info("=" * 60)
        logger.info("SAVING RESULTS")
        logger.info("=" * 60)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.enriched_orders.to_csv(OUTPUT_DIR / f"enriched_orders_{timestamp}.csv", index=False)
        self.enriched_trades.to_csv(OUTPUT_DIR / f"enriched_trades_{timestamp}.csv", index=False)
        self.candidates.to_csv(OUTPUT_DIR / f"candidates_{timestamp}.csv", index=False)
        
        if self.scored_edges is not None and len(self.scored_edges) > 0:
            self.scored_edges.to_csv(OUTPUT_DIR / f"scored_edges_{timestamp}.csv", index=False)
        
        with open(OUTPUT_DIR / f"resolution_{timestamp}.json", 'w') as f:
            json.dump({
                'matches': self.resolution['matches'],
                'unmatched_orders': list(self.resolution['unmatched_orders']),
                'unmatched_trades': list(self.resolution['unmatched_trades']),
                'review_queue': self.resolution['review_queue'],
                'total_matched': self.resolution['total_matched'],
                'total_orders_processed': len(self.enriched_orders),
                'total_trades_processed': len(self.enriched_trades),
            }, f, indent=2, default=str)
        
        with open(OUTPUT_DIR / f"summary_{timestamp}.txt", 'w') as f:
            f.write("ORDER-TRADE RECONCILIATION RESULTS\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Timestamp: {timestamp}\n")
            f.write(f"Orders: {len(self.enriched_orders)}, Trades: {len(self.enriched_trades)}\n")
            f.write(f"Matches: {self.resolution['total_matched']}\n")
            f.write(f"Unmatched: {len(self.resolution['unmatched_orders'])} orders, {len(self.resolution['unmatched_trades'])} trades\n\n")
            
            f.write("MATCHES:\n" + "-" * 60 + "\n")
            for i, m in enumerate(self.resolution['matches'], 1):
                f.write(f"\n#{i}: {m.get('product_code')} / {m.get('side')} [{m.get('match_type')}]\n")
                f.write(f"  Orders: {m.get('order_ids')}\n")
                f.write(f"  Trades: {m.get('trade_ids')}\n")
                f.write(f"  Reason: {m.get('reasoning')}\n")
        
        logger.info(f"Results saved to {OUTPUT_DIR}")
        return self
    
    def print_summary(self):
        print("\n" + "=" * 60)
        print("RECONCILIATION SUMMARY")
        print("=" * 60)
        print(f"Orders: {len(self.enriched_orders)}, Trades: {len(self.enriched_trades)}")
        print(f"Matches: {self.resolution['total_matched']}")
        print(f"Unmatched: {len(self.resolution['unmatched_orders'])} orders, {len(self.resolution['unmatched_trades'])} trades")
        
        print("\n" + "-" * 60)
        for i, m in enumerate(self.resolution['matches'], 1):
            print(f"[{i}] {m.get('product_code')}/{m.get('side')} - {m.get('match_type')}")
            print(f"    Orders: {m.get('order_ids')}")
            print(f"    Trades: {m.get('trade_ids')}")
        print("=" * 60 + "\n")
        return self
    
    def run(self):
        logger.info("STARTING RECONCILIATION PIPELINE")
        try:
            self.run_bronze_layer()
            self.run_silver_layer()
            self.run_enrichment()
            self.run_candidate_generation()
            self.run_scoring()
            self.run_resolution()
            self.save_results()
            self.print_summary()
            logger.info("PIPELINE COMPLETED")
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise
        return self


def run_pipeline(use_llm: bool = True, sample_size: int = None):
    """Run the full reconciliation pipeline."""
    return ReconciliationPipeline(use_llm=use_llm, sample_size=sample_size).run()
