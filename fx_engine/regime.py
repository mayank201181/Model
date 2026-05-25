"""Market regime classifier — risk / trend / rate dimensions.

Each business day is mapped to one of three tertiles per dimension using
rolling-3Y percentile rank. Outputs an integer panel: -1 / 0 / +1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RISK_OFF = -1
RISK_NEUTRAL = 0
RISK_ON = 1

TREND_DOWN = -1
TREND_FLAT = 0
TREND_UP = 1

RATE_FLAT = -1
RATE_NORMAL = 0
RATE_STEEP = 1


def _rolling_z(s: pd.Series, window: int = 756) -> pd.Series:
    mu = s.rolling(window, min_periods=window // 4).mean()
    sd = s.rolling(window, min_periods=window // 4).std()
    return (s - mu) / sd.replace(0, np.nan)


def _tertile(s: pd.Series, window: int = 756, invert: bool = False) -> pd.Series:
    rank = s.rolling(window, min_periods=window // 4).rank(pct=True)
    out = pd.Series(np.nan, index=s.index)
    out[rank <= 1 / 3] = -1
    out[(rank > 1 / 3) & (rank <= 2 / 3)] = 0
    out[rank > 2 / 3] = 1
    if invert:
        out = -out
    return out


class RegimeClassifier:
    def __init__(self, macro: pd.DataFrame):
        self.macro = macro

    def classify(self, window: int = 756) -> pd.DataFrame:
        out = pd.DataFrame(index=self.macro.index)

        if "VIX" in self.macro.columns:
            vix_z = _rolling_z(self.macro["VIX"], window)
        else:
            vix_z = pd.Series(np.nan, index=self.macro.index)

        if "MOVE" in self.macro.columns:
            move_z = _rolling_z(self.macro["MOVE"], window)
        else:
            move_z = pd.Series(np.nan, index=self.macro.index)

        vol_composite = pd.concat([vix_z, move_z], axis=1).mean(axis=1)
        out["risk_regime"] = -_tertile(vol_composite, window=window)

        if "DXY" in self.macro.columns:
            dxy_mom = np.log(self.macro["DXY"] / self.macro["DXY"].shift(63))
            out["trend_regime"] = _tertile(dxy_mom, window=window)
        else:
            out["trend_regime"] = 0

        if "US_2s10s" in self.macro.columns:
            out["rate_regime"] = _tertile(self.macro["US_2s10s"], window=window)
        else:
            out["rate_regime"] = 0

        out = out.fillna(0).astype(int)
        return out
