"""Configuration for Order-Trade Reconciliation PoC."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT
OUTPUT_DIR = PROJECT_ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Data files
ORDERS_RAW_FILE = DATA_DIR / "OrderTradesCombined_Order_RAW_20260121.csv"
TRADES_RAW_FILE = DATA_DIR / "OrderTradesCombined_Trade_RAW_20260121.csv"

# Sample size (set to None for all data)
POC_SAMPLE_SIZE = 50

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = "gpt-4o-mini"

# Thresholds
CANDIDATE_TOP_K = 10
MATCH_CONFIDENCE_THRESHOLD = 0.7
REVIEW_THRESHOLD = 0.5
PRICE_TOLERANCE_PCT = 0.01
VOLUME_TOLERANCE = 1

# Column mappings
ORDER_COLUMNS = {
    'Order_OrderId': 'order_id',
    'Exchange': 'exchange',
    'TradeDate': 'trade_date',
    'TradeDateTime': 'trade_datetime',
    'ProductCode': 'product_code',
    'BuySell': 'side',
    'Volume': 'volume',
    'Price': 'price',
    'StrikePrice': 'strike_price',
    'Expiry': 'expiry',
    'Client': 'client',
    'Trader': 'trader',
    'OptionType': 'option_type',
    'InstrumentType': 'instrument_type',
    'Order_ClientRef1': 'client_ref1',
    'Order_ClientRef2': 'client_ref2',
    'Order_ClientRef3': 'client_ref3',
    'Order_BrokerRef': 'broker_ref',
    'ExchOrderNo': 'exch_order_no',
}

TRADE_COLUMNS = {
    'TradeID': 'trade_id',
    'Exchange': 'exchange',
    'TradeDate': 'trade_date',
    'TradeDateTime': 'trade_datetime',
    'ProductCode': 'product_code',
    'BuySell': 'side',
    'Volume': 'volume',
    'Price': 'price',
    'StrikePrice': 'strike_price',
    'Expiry': 'expiry',
    'Client': 'client',
    'Trader': 'trader',
    'OptionType': 'option_type',
    'InstrumentType': 'instrument_type',
    'Trade_BussinessState': 'business_state',
    'Trade_GiveupRef1': 'giveup_ref1',
    'Trade_GiveupRef2': 'giveup_ref2',
    'Trade_ExchRef1': 'exch_ref1',
    'ExchTradeNo': 'exch_trade_no',
}
