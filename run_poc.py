#!/usr/bin/env python
"""
Run the Order-Trade Reconciliation PoC.

This PoC processes order and trade data INDEPENDENTLY, without using
any pre-defined test scenarios. You will validate the output manually.

Usage:
    python run_poc.py [--no-llm] [--sample N] [--all]

Options:
    --no-llm      Disable LLM enrichment and scoring (faster, less accurate)
    --sample N    Process N orders (default: 50 for cost control)
    --all         Process all data (warning: expensive with LLM)
"""

import sys
import argparse
import logging

# Add src to path
sys.path.insert(0, '.')

from src.main import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description='Order-Trade Reconciliation PoC using GenAI'
    )
    parser.add_argument(
        '--no-llm',
        action='store_true',
        help='Disable LLM for enrichment and scoring'
    )
    parser.add_argument(
        '--sample',
        type=int,
        default=None,
        help='Number of orders to process (default: config value)'
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Process all data (no sampling)'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Determine sample size
    if args.all:
        sample_size = 0  # 0 means no limit
    elif args.sample:
        sample_size = args.sample
    else:
        sample_size = None  # Use config default
    
    print("\n" + "="*70)
    print("ORDER-TRADE RECONCILIATION PoC")
    print("GenAI-First Approach with LLM Semantic Enrichment")
    print("="*70 + "\n")
    
    print("Configuration:")
    print(f"  - LLM Enabled: {not args.no_llm}")
    print(f"  - Sample Size: {'All data' if args.all else sample_size or 'Default (50)'}")
    print()
    
    print("NOTE: This PoC runs independently without using test scenarios.")
    print("      You will validate the output against your expected results.")
    print()
    
    # Run the pipeline
    pipeline = run_pipeline(
        use_llm=not args.no_llm,
        sample_size=sample_size if not args.all else 0
    )
    
    # Summary
    print("\n" + "="*70)
    print("PoC COMPLETE - Please validate results in output/ folder")
    print("="*70)
    print("\nFiles generated:")
    print("  - resolution_<timestamp>.json  (match results)")
    print("  - summary_<timestamp>.txt      (human-readable summary)")
    print("  - enriched_orders_*.csv        (LLM-enriched orders)")
    print("  - enriched_trades_*.csv        (LLM-enriched trades)")
    print("  - scored_edges_*.csv           (pair-wise match scores)")
    print()
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
