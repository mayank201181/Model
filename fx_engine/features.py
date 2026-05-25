"""Feature engineering — transforms raw spot/rates/macro into ~30 features per pair.

All features are strictly backward-looking. Adapted from the original ~55-feature
spec to fit the Yahoo + FRED + CFTC data available freely. Substitutions:
  - REER → long-window deviation of nominal spot (PPP-style proxy)
  - Options IV → realized vol from daily log returns
  - Forward-implied carry → policy/short rate differential from FRED
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import G10_PAIRS
from .data_loader import to_foreign_value_usd


def _log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices / prices.shift(1))


def _rolling_z(s: pd.Series, window: int) -> pd.Series:
    mu = s.rolling(window, min_periods=max(window // 4, 20)).mean()
    sd = s.rolling(window, min_periods=max(window // 4, 20)).std()
    return (s - mu) / sd.replace(0, np.nan)


def _ma_deviation(s: pd.Series, window: int) -> pd.Series:
    ma = s.rolling(window, min_periods=max(window // 4, 5)).mean()
    return (s - ma) / ma.replace(0, np.nan)


def _realized_vol(ret: pd.Series, window: int) -> pd.Series:
    return ret.rolling(window, min_periods=max(window // 2, 5)).std() * np.sqrt(252)


class FeatureBuilder:
    def __init__(
        self,
        fx_spot: pd.DataFrame,
        carry: pd.DataFrame,
        cot: pd.DataFrame | None = None,
    ):
        self.fx_spot = fx_spot
        self.fv_usd = to_foreign_value_usd(fx_spot)
        self.carry = carry
        self.cot = cot if cot is not None else pd.DataFrame(index=fx_spot.index)

    def build_pair(self, pair: str) -> pd.DataFrame:
        if pair not in self.fx_spot.columns:
            raise KeyError(f"pair {pair} not in spot data")

        idx = self.fx_spot.index
        df = pd.DataFrame(index=idx)
        df.index.name = "date"

        px = self.fv_usd[pair]
        ret = _log_returns(px)
        df["spot"] = self.fx_spot[pair]
        df["ret_1d"] = ret

        for h in (1, 5, 21, 63, 126, 252):
            df[f"mom_{h}d"] = np.log(px / px.shift(h))
        for w in (21, 63, 126, 252):
            df[f"ma_dev_{w}d"] = _ma_deviation(px, w)

        if pair in self.carry.columns:
            c = self.carry[pair]
            df["carry_diff"] = c
            df["carry_1m"] = c
            df["carry_3m"] = c.rolling(63, min_periods=10).mean()
            df["carry_1m_z252d"] = _rolling_z(df["carry_1m"], 252)
            df["carry_1m_z756d"] = _rolling_z(df["carry_1m"], 756)
            df["carry_3m_z252d"] = _rolling_z(df["carry_3m"], 252)
            df["carry_3m_z756d"] = _rolling_z(df["carry_3m"], 756)
        else:
            for c in (
                "carry_diff", "carry_1m", "carry_3m",
                "carry_1m_z252d", "carry_1m_z756d",
                "carry_3m_z252d", "carry_3m_z756d",
            ):
                df[c] = np.nan

        for h, name in ((21, "rv_1m"), (63, "rv_3m")):
            rv = _realized_vol(ret, h)
            df[name] = rv
            df[f"{name}_z1y"] = _rolling_z(rv, 252)
        df["iv_ratio_1m3m"] = df["rv_1m"] / df["rv_3m"].replace(0, np.nan)
        df["iv_momentum_21d"] = df["rv_1m"] - df["rv_1m"].shift(21)
        df["atm_iv_1m_z1y"] = df["rv_1m_z1y"]
        df["atm_iv_3m_z1y"] = df["rv_3m_z1y"]

        df["reer_proxy"] = px
        for m, h in (("1m", 21), ("3m", 63), ("6m", 126), ("12m", 252)):
            df[f"reer_mom_{m}"] = np.log(px / px.shift(h))
        for y, h in (("1y", 252), ("2y", 504), ("5y", 1260)):
            df[f"reer_dev_{y}"] = -_ma_deviation(px, h)

        if pair in self.cot.columns and self.cot[pair].notna().any():
            cot = self.cot[pair]
            df["cot_net"] = cot
            df["cot_chg1w"] = cot - cot.shift(5)
            df["cot_chg4w"] = cot - cot.shift(21)
            df["cot_z1y"] = _rolling_z(cot, 252)
            df["cot_z3y"] = _rolling_z(cot, 756)
            df["cot_pct1y"] = cot.rolling(252, min_periods=60).rank(pct=True)
        else:
            for c in ("cot_net", "cot_chg1w", "cot_chg4w", "cot_z1y", "cot_z3y", "cot_pct1y"):
                df[c] = np.nan

        df["fwd_ret_5d"] = -np.log(px / px.shift(-5))
        df["fwd_ret_21d"] = -np.log(px / px.shift(-21))

        return df

    def build_all(self, pairs: list[str] | None = None) -> dict[str, pd.DataFrame]:
        pairs = pairs or G10_PAIRS
        return {p: self.build_pair(p) for p in pairs if p in self.fx_spot.columns}

    def save(self, features: dict[str, pd.DataFrame], out_dir: str | Path = "data/features") -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for pair, df in features.items():
            df.to_parquet(out / f"{pair}.parquet")

    @staticmethod
    def load(in_dir: str | Path = "data/features") -> dict[str, pd.DataFrame]:
        d = Path(in_dir)
        out = {}
        for f in d.glob("*.parquet"):
            out[f.stem] = pd.read_parquet(f)
        return out

    @staticmethod
    def feature_panel(features: dict[str, pd.DataFrame], feat: str) -> pd.DataFrame:
        return pd.DataFrame({p: df[feat] for p, df in features.items() if feat in df.columns})
