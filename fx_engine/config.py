"""Global constants and data symbol mappings.

Single source of truth for the universe, transaction costs, and external data symbols.
Adapted from the original DataStore vault to use Yahoo Finance + FRED + CFTC public APIs.
"""

G10_PAIRS = [
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "NZDUSD",
    "USDCAD", "USDCHF", "USDNOK", "USDSEK",
]

YAHOO_FX = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "AUDUSD": "AUDUSD=X",
    "NZDUSD": "NZDUSD=X",
    "USDCAD": "CAD=X",
    "USDCHF": "CHF=X",
    "USDNOK": "NOK=X",
    "USDSEK": "SEK=X",
}

YAHOO_MACRO = {
    "VIX": "^VIX",
    "MOVE": "^MOVE",
    "DXY": "DX-Y.NYB",
    "US2Y": "^IRX",
    "US10Y": "^TNX",
}

FRED_SHORT_RATES = {
    "USD": "DFF",
    "EUR": "ECBDFR",
    "GBP": "IUDSOIA",
    "JPY": "IRSTCB01JPM156N",
    "AUD": "IR3TIB01AUM156N",
    "NZD": "IR3TIB01NZM156N",
    "CAD": "IRSTCI01CAM156N",
    "CHF": "IR3TIB01CHM156N",
    "NOK": "IR3TIB01NOM156N",
    "SEK": "IR3TIB01SEM156N",
}

PAIR_TO_CCY = {
    "EURUSD": ("EUR", "USD"),
    "GBPUSD": ("GBP", "USD"),
    "USDJPY": ("USD", "JPY"),
    "AUDUSD": ("AUD", "USD"),
    "NZDUSD": ("NZD", "USD"),
    "USDCAD": ("USD", "CAD"),
    "USDCHF": ("USD", "CHF"),
    "USDNOK": ("USD", "NOK"),
    "USDSEK": ("USD", "SEK"),
}

CFTC_CODES = {
    "EURUSD": "099741",
    "GBPUSD": "096742",
    "USDJPY": "097741",
    "AUDUSD": "232741",
    "NZDUSD": "112741",
    "USDCAD": "090741",
    "USDCHF": "092741",
}

HALF_SPREADS = {
    "EURUSD": 0.5e-4, "GBPUSD": 0.5e-4, "USDJPY": 0.5e-4,
    "AUDUSD": 0.7e-4, "NZDUSD": 0.7e-4, "USDCAD": 0.7e-4, "USDCHF": 0.7e-4,
    "USDNOK": 1.5e-4, "USDSEK": 1.5e-4,
}

DEFAULT_START = "2010-01-01"
DEFAULT_END = "2024-12-31"
IS_END = "2019-12-31"
OOS_START = "2020-01-01"
