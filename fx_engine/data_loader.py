"""Data loading from Yahoo Finance, FRED, and CFTC public APIs.

Replaces the original DataStore vault. All series are cached as Parquet
under data/raw/ so subsequent runs are offline-friendly.
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from .config import (
    CFTC_CODES,
    FRED_SHORT_RATES,
    G10_PAIRS,
    PAIR_TO_CCY,
    YAHOO_FX,
    YAHOO_MACRO,
)

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def to_foreign_value_usd(fx_spot: pd.DataFrame) -> pd.DataFrame:
    """Convert market-convention quotes to 'foreign-currency value in USD' uniformly.

    For EUR-led pairs (EURUSD, GBPUSD, AUDUSD, NZDUSD), the quote is already
    'USD per foreign'. For USD-led pairs (USDJPY, USDCAD, etc.) the quote is
    'foreign per USD', so we invert.

    Output: price[t] up ⇒ foreign currency strengthened vs USD ⇒ long-the-pair P&L positive.
    """
    out = fx_spot.copy()
    for pair in out.columns:
        if pair.startswith("USD"):
            out[pair] = 1.0 / out[pair]
    return out


class DataLoader:
    def __init__(self, cache_dir: str | Path = "data/raw"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, name: str) -> Path:
        return self.cache_dir / f"{name}.parquet"

    def _load_cache(self, name: str) -> Optional[pd.DataFrame]:
        p = self._cache_path(name)
        if p.exists():
            try:
                return pd.read_parquet(p)
            except Exception:
                return None
        return None

    def _save_cache(self, name: str, df: pd.DataFrame) -> None:
        try:
            df.to_parquet(self._cache_path(name))
        except Exception:
            pass

    def fetch_fx_spot(
        self,
        start: str = "2010-01-01",
        end: str = "2024-12-31",
        force: bool = False,
    ) -> pd.DataFrame:
        cache_name = f"fx_spot_{start}_{end}"
        if not force:
            cached = self._load_cache(cache_name)
            if cached is not None:
                return cached

        tickers = list(YAHOO_FX.values())
        raw = yf.download(
            tickers,
            start=start,
            end=end,
            progress=False,
            auto_adjust=False,
            group_by="ticker",
            threads=True,
        )

        out = pd.DataFrame(index=raw.index)
        for pair, ticker in YAHOO_FX.items():
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    out[pair] = raw[ticker]["Close"]
                else:
                    out[pair] = raw["Close"]
            except KeyError:
                continue

        out = out.dropna(how="all").ffill().sort_index()
        out.index.name = "date"
        self._save_cache(cache_name, out)
        return out

    def fetch_macro(
        self,
        start: str = "2010-01-01",
        end: str = "2024-12-31",
        force: bool = False,
    ) -> pd.DataFrame:
        cache_name = f"macro_{start}_{end}"
        if not force:
            cached = self._load_cache(cache_name)
            if cached is not None:
                return cached

        tickers = list(YAHOO_MACRO.values())
        raw = yf.download(
            tickers, start=start, end=end, progress=False,
            auto_adjust=False, group_by="ticker", threads=True,
        )

        out = pd.DataFrame(index=raw.index)
        for name, ticker in YAHOO_MACRO.items():
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    out[name] = raw[ticker]["Close"]
                else:
                    out[name] = raw["Close"]
            except KeyError:
                continue

        if "US10Y" in out and "US2Y" in out:
            out["US_2s10s"] = out["US10Y"] - out["US2Y"]

        out = out.dropna(how="all").ffill().sort_index()
        out.index.name = "date"
        self._save_cache(cache_name, out)
        return out

    def fetch_fred_series(self, series_id: str, force: bool = False) -> Optional[pd.Series]:
        cache_name = f"fred_{series_id}"
        if not force:
            cached = self._load_cache(cache_name)
            if cached is not None and not cached.empty:
                return cached.iloc[:, 0]

        url = FRED_CSV.format(series=series_id)
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
        except Exception:
            return None

        date_col = df.columns[0]
        val_col = df.columns[1]
        df[date_col] = pd.to_datetime(df[date_col])
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[val_col]).set_index(date_col).sort_index()
        df.columns = [series_id]
        self._save_cache(cache_name, df)
        return df[series_id]

    def fetch_short_rates(
        self,
        start: str = "2010-01-01",
        end: str = "2024-12-31",
    ) -> pd.DataFrame:
        idx = pd.bdate_range(start=start, end=end)
        out = pd.DataFrame(index=idx)
        for ccy, series_id in FRED_SHORT_RATES.items():
            s = self.fetch_fred_series(series_id)
            if s is None or s.empty:
                out[ccy] = np.nan
                continue
            s = s.reindex(idx).ffill()
            out[ccy] = s
        out.index.name = "date"
        return out

    def fetch_cot_pair(self, pair: str, force: bool = False) -> Optional[pd.DataFrame]:
        if pair not in CFTC_CODES:
            return None
        code = CFTC_CODES[pair]
        cache_name = f"cot_{pair}"
        if not force:
            cached = self._load_cache(cache_name)
            if cached is not None:
                return cached

        url = (
            "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
            f"?cftc_contract_market_code={code}&$limit=5000"
        )
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            data = r.json()
        except Exception:
            return None

        if not data:
            return None

        df = pd.DataFrame(data)
        date_col = "report_date_as_yyyy_mm_dd"
        if date_col not in df.columns:
            return None
        df[date_col] = pd.to_datetime(df[date_col])
        for c in ["noncomm_positions_long_all", "noncomm_positions_short_all"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        df["cot_net"] = (
            df.get("noncomm_positions_long_all", 0)
            - df.get("noncomm_positions_short_all", 0)
        )
        df = df[[date_col, "cot_net"]].rename(columns={date_col: "date"})
        df = df.set_index("date").sort_index()
        self._save_cache(cache_name, df)
        return df

    def fetch_cot_all(
        self,
        start: str = "2010-01-01",
        end: str = "2024-12-31",
    ) -> pd.DataFrame:
        idx = pd.bdate_range(start=start, end=end)
        out = pd.DataFrame(index=idx)
        for pair in G10_PAIRS:
            df = self.fetch_cot_pair(pair)
            if df is None or df.empty:
                out[pair] = np.nan
                continue
            s = df["cot_net"].reindex(idx, method="ffill")
            out[pair] = s
        out.index.name = "date"
        return out

    def carry_diff(
        self,
        short_rates: pd.DataFrame,
    ) -> pd.DataFrame:
        """Foreign-currency rate minus USD rate for every pair.

        Uniform 'foreign-currency vs USD' frame: positive = foreign yields
        more than USD = bullish foreign (i.e. expect long-the-pair returns).
        """
        out = pd.DataFrame(index=short_rates.index)
        for pair, (base, quote) in PAIR_TO_CCY.items():
            foreign = quote if base == "USD" else base
            if foreign in short_rates.columns and "USD" in short_rates.columns:
                out[pair] = short_rates[foreign] - short_rates["USD"]
            else:
                out[pair] = np.nan
        return out
