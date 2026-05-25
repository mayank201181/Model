"""Signal combiner — IC-weighted blend across 5 families with regime conditioning.

Pipeline (per date):
  1. Apply sign convention to each feature.
  2. Cross-sectional z-score each signal across all pairs.
  3. Average within family → 5 family scores.
  4. Apply risk-regime multiplier (carry only).
  5. Apply trend-family multiplier (volatility only, ×1.5 in TREND_FLAT).
  6. Weighted sum across families → final cross-sectional z-score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .regime import RISK_OFF, RISK_NEUTRAL, RISK_ON, TREND_DOWN, TREND_FLAT, TREND_UP

SIGNAL_SPECS = [
    ("carry_1m_z756d", "carry", +1),
    ("carry_3m_z756d", "carry", +1),
    ("mom_63d", "reversal", -1),
    ("ma_dev_63d", "reversal", -1),
    ("reer_mom_3m", "valuation", +1),
    ("reer_dev_1y", "valuation", +1),
    ("atm_iv_3m_z1y", "volatility", +1),
    ("atm_iv_1m_z1y", "volatility", +1),
    ("cot_chg4w", "positioning", -1),
    ("cot_z1y", "positioning", -1),
]

FAMILY_BASE_WEIGHTS = {
    "carry": 0.1357,
    "reversal": 1.2726,
    "valuation": 1.4014,
    "volatility": 0.9418,
    "positioning": 1.2485,
}

REGIME_MULTS = {
    "carry": {RISK_OFF: 0.3, RISK_NEUTRAL: 1.0, RISK_ON: 0.5},
}

TREND_FAMILY_MULTS = {
    "volatility": {TREND_DOWN: 1.0, TREND_FLAT: 1.5, TREND_UP: 1.0},
}

TREND_LEVERAGE_MULTS = {TREND_DOWN: 1.0, TREND_FLAT: 1.0, TREND_UP: 1.5}


def _cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0, np.nan)
    return df.sub(mu, axis=0).div(sd, axis=0)


def _family_specs() -> dict[str, list[tuple[str, int]]]:
    out: dict[str, list[tuple[str, int]]] = {}
    for feat, fam, sign in SIGNAL_SPECS:
        out.setdefault(fam, []).append((feat, sign))
    return out


class SignalCombiner:
    def __init__(
        self,
        features: dict[str, pd.DataFrame],
        family_weights: dict[str, float] | None = None,
    ):
        self.features = features
        self.weights = family_weights or FAMILY_BASE_WEIGHTS
        self.specs_by_family = _family_specs()

    def _feature_panel(self, feat: str) -> pd.DataFrame:
        return pd.DataFrame({p: df[feat] for p, df in self.features.items() if feat in df.columns})

    def family_score(self, family: str) -> pd.DataFrame:
        specs = self.specs_by_family[family]
        zs = []
        for feat, sign in specs:
            panel = self._feature_panel(feat) * sign
            if panel.empty:
                continue
            zs.append(_cs_zscore(panel))
        if not zs:
            return pd.DataFrame()
        stacked = pd.concat([z.stack() for z in zs], axis=1).mean(axis=1)
        return stacked.unstack()

    def combine(
        self,
        risk_regime: pd.Series | None = None,
        trend_regime: pd.Series | None = None,
    ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        family_scores: dict[str, pd.DataFrame] = {}
        for fam in self.specs_by_family:
            fs = self.family_score(fam)
            if fs.empty:
                continue

            if fam in REGIME_MULTS and risk_regime is not None:
                mults = risk_regime.map(REGIME_MULTS[fam]).reindex(fs.index).fillna(1.0)
                fs = fs.mul(mults, axis=0)

            if fam in TREND_FAMILY_MULTS and trend_regime is not None:
                mults = trend_regime.map(TREND_FAMILY_MULTS[fam]).reindex(fs.index).fillna(1.0)
                fs = fs.mul(mults, axis=0)

            family_scores[fam] = fs

        if not family_scores:
            raise RuntimeError("no family scores computed")

        common_idx = None
        common_cols = None
        for fs in family_scores.values():
            common_idx = fs.index if common_idx is None else common_idx.union(fs.index)
            common_cols = fs.columns if common_cols is None else common_cols.union(fs.columns)

        composite = pd.DataFrame(0.0, index=common_idx, columns=common_cols)
        for fam, fs in family_scores.items():
            w = self.weights.get(fam, 0.0)
            composite = composite.add(fs.reindex(index=common_idx, columns=common_cols) * w, fill_value=0)

        composite = _cs_zscore(composite)
        return composite, family_scores
