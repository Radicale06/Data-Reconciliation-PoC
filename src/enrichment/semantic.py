"""Semantic Enrichment using GPT-4."""

import json
import logging
import pandas as pd
from openai import OpenAI

from ..config import OPENAI_API_KEY, OPENAI_MODEL

logger = logging.getLogger(__name__)

ENRICHMENT_PROMPT = """You are a financial data analyst specializing in trade reconciliation.
Analyze the following {record_type} record and extract structured information.

Record Data:
{record_data}

Extract:
1. extracted_ids: Any order IDs, trade IDs, or reference numbers
2. counterparty: Client or broker identifiers
3. participant_tags: Desk, book, broker codes
4. normalized_tokens: Clean tokens for matching (lowercase, no punctuation)
5. context_hints: Trade type hints (e.g., "VWAP batch", "partial fill", "split")
6. extraction_confidence: Confidence 0.0 to 1.0

Respond with valid JSON only."""


class SemanticEnricher:
    """GPT-4 semantic enrichment for messy reference fields."""
    
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or OPENAI_API_KEY
        self.model = model or OPENAI_MODEL
        self.client = OpenAI(api_key=self.api_key)
        self._cache = {}
        logger.info(f"Initialized SemanticEnricher with model: {self.model}")
    
    def _build_record_string(self, record: dict) -> str:
        lines = []
        for key, value in record.items():
            if pd.notna(value) and value != '' and value != 'nan':
                lines.append(f"  {key}: {value}")
        return "\n".join(lines)
    
    def enrich_record(self, record: dict, record_type: str = "record") -> dict:
        """Enrich a single record using GPT-4."""
        cache_key = json.dumps(record, sort_keys=True, default=str)
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        record_str = self._build_record_string(record)
        prompt = ENRICHMENT_PROMPT.format(record_type=record_type, record_data=record_str)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a financial data extraction assistant. Always respond with valid JSON only."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=500
            )
            result = json.loads(response.choices[0].message.content)
            result = self._validate_result(result)
            self._cache[cache_key] = result
            return result
        except Exception as e:
            logger.error(f"Error enriching record: {e}")
            return self._empty_profile()
    
    def _validate_result(self, result: dict) -> dict:
        defaults = {
            "extracted_ids": [],
            "counterparty": None,
            "participant_tags": [],
            "normalized_tokens": [],
            "context_hints": [],
            "extraction_confidence": 0.0
        }
        for key, default in defaults.items():
            if key not in result or result[key] is None:
                result[key] = default
        return result
    
    def _empty_profile(self) -> dict:
        return {
            "extracted_ids": [],
            "counterparty": None,
            "participant_tags": [],
            "normalized_tokens": [],
            "context_hints": [],
            "extraction_confidence": 0.0
        }
    
    def enrich_batch(self, records: list, record_type: str = "record") -> list:
        """Enrich a batch of records."""
        profiles = []
        for i, record in enumerate(records):
            logger.info(f"Enriching {record_type} {i+1}/{len(records)}")
            profile = self.enrich_record(record, record_type)
            profiles.append(profile)
        return profiles


def enrich_orders(df: pd.DataFrame, enricher: SemanticEnricher = None) -> pd.DataFrame:
    """Enrich orders with semantic profiles."""
    logger.info(f"Enriching {len(df)} orders...")
    
    if enricher is None:
        enricher = SemanticEnricher()
    
    fields = ['order_id', 'product_code', 'side', 'volume', 'price',
              'client', 'trader', 'broker_ref', 'client_ref1', 'client_ref2', 'client_ref3']
    fields = [f for f in fields if f in df.columns]
    
    records = df[fields].to_dict('records')
    profiles = enricher.enrich_batch(records, "order")
    
    enriched = df.copy()
    enriched['semantic_profile'] = profiles
    enriched['extracted_ids'] = [p['extracted_ids'] for p in profiles]
    enriched['counterparty'] = [p['counterparty'] for p in profiles]
    enriched['participant_tags'] = [p['participant_tags'] for p in profiles]
    enriched['normalized_tokens'] = [p['normalized_tokens'] for p in profiles]
    enriched['context_hints'] = [p['context_hints'] for p in profiles]
    enriched['enrichment_confidence'] = [p['extraction_confidence'] for p in profiles]
    
    logger.info(f"Enriched {len(enriched)} orders")
    return enriched


def enrich_trades(df: pd.DataFrame, enricher: SemanticEnricher = None) -> pd.DataFrame:
    """Enrich trades with semantic profiles."""
    logger.info(f"Enriching {len(df)} trades...")
    
    if enricher is None:
        enricher = SemanticEnricher()
    
    fields = ['trade_id', 'product_code', 'side', 'volume', 'price',
              'client', 'trader', 'giveup_ref1', 'giveup_ref2', 'exch_ref1']
    fields = [f for f in fields if f in df.columns]
    
    records = df[fields].to_dict('records')
    profiles = enricher.enrich_batch(records, "trade")
    
    enriched = df.copy()
    enriched['semantic_profile'] = profiles
    enriched['extracted_ids'] = [p['extracted_ids'] for p in profiles]
    enriched['counterparty'] = [p['counterparty'] for p in profiles]
    enriched['participant_tags'] = [p['participant_tags'] for p in profiles]
    enriched['normalized_tokens'] = [p['normalized_tokens'] for p in profiles]
    enriched['context_hints'] = [p['context_hints'] for p in profiles]
    enriched['enrichment_confidence'] = [p['extraction_confidence'] for p in profiles]
    
    logger.info(f"Enriched {len(enriched)} trades")
    return enriched
