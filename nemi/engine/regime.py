"""
Market regime engine (brief §13).

Regime is modelled as two orthogonal dimensions rather than one flat enum:

    trend   ∈ {UP, DOWN, RANGE, UNKNOWN}
    volatility ∈ {LOW, NORMAL, HIGH, UNKNOWN}

Collapsing these into a single label loses real information — "trending and
calm" and "trending and violent" call for very different position sizes, and a
flat enum forces an arbitrary choice about which fact wins. The brief allows for
combining dimensions (§13); this keeps both and derives a combined label for
display only.

UNKNOWN is a first-class outcome. When the features a classification depends on
are still in warmup, the regime is unknown, and that must not be silently
rendered as RANGE or NORMAL — Apex's habit of defaulting missing readings to a
plausible-looking value is precisely what makes a system trade on nothing.

All classification is deterministic and vectorised: the same features always
produce the same regime, and the whole history is classified in one pass so the
backtester can ask what the regime was on any past bar.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd


class TrendRegime(str, Enum):
    UP = "TREND_UP"
    DOWN = "TREND_DOWN"
    RANGE = "RANGE"
    UNKNOWN = "UNCERTAIN"


class VolRegime(str, Enum):
    LOW = "LOW_VOLATILITY"
    NORMAL = "NORMAL_VOLATILITY"
    HIGH = "HIGH_VOLATILITY"
    UNKNOWN = "UNCERTAIN"


@dataclass(frozen=True)
class RegimeConfig:
    """
    Thresholds are initial hypotheses, not settled values (brief §18, §39).
    They are swept by the optimiser, and what matters is that a *region* of
    values behaves consistently — not that one point looks best.
    """
    # |trend_strength| below this is not a trend, it is churn.
    #
    # Calibrated against real data, not synthetic. Synthetic trends score ER 1.0
    # and would justify almost any threshold; actual daily equity data has large
    # noise relative to net progress, so its ER distribution is far lower.
    # Measured over 11,780 bars (SPY/AAPL/NVDA, 1d and 1h):
    #
    #     median 0.13   p75 0.24   p90 0.33   p95 0.41   max 0.69
    #
    # 0.35 therefore sits near the 90th percentile: roughly 10% of market time
    # is classified as trending, and the rest as range. That is the honest
    # reading — sustained trends are rare — and it is why NEMI will say NO TRADE
    # far more often than it acts (§20).
    #
    # It is also a stable region rather than a tuned point (§39): p90 measured
    # separately per series lands at 0.30, 0.31, 0.33, 0.34, 0.35, 0.36 — across
    # different symbols *and* different timeframes. The backtester should still
    # sweep it, but it is not balanced on a knife edge.
    trend_threshold: float = 0.35
    # Minimum EMA slope (fractional change per bar) to count as directional.
    min_slope: float = 0.0004
    # Volatility percentile boundaries.
    low_vol_percentile: float = 0.25
    high_vol_percentile: float = 0.75
    # Weights deciding *direction* only — whether a trend exists at all is
    # decided by the efficiency ratio, not by these.
    weight_stack: float = 0.5
    weight_slope: float = 0.5


def trend_strength(features: pd.DataFrame, cfg: RegimeConfig) -> pd.Series:
    """
    Signed trend conviction in [-1, 1]: magnitude says whether a trend exists,
    sign says which way.

    The two questions are answered by different features, and conflating them
    was the original mistake here:

      * MAGNITUDE — the efficiency ratio. Net progress over distance travelled.
        This is the only component that genuinely discriminates: a 50-bar sine
        scores 0.01 and a random walk 0.08, while a real trend scores near 1.0.
      * DIRECTION — EMA stack and slope. These are reliable about *which way*
        and nearly useless about *whether*: on 400 bars the stack is fully
        ordered 82% of the time on a sine and 77% on pure noise.

    An earlier version blended stack, slope and price-vs-EMA200 into one score
    and gated on that. Because the stack is almost always ordered, it classified
    77% of a pure oscillation as trending. Multiplying a directional sign by an
    honest magnitude is both simpler and correct.

    NaN wherever any component is undefined — a partially warmed blend would
    read as RANGE, which is a confident-looking wrong answer rather than an
    honest "unknown".
    """
    stack = features.get("ema_stack")
    slope = features.get("ema_fast_slope")
    er = features.get("efficiency_ratio")

    if stack is None or slope is None or er is None:
        return pd.Series(np.nan, index=features.index)

    # Slope normalised against its own threshold, saturating at +/-1 so one
    # violent bar cannot dominate the direction vote.
    slope_norm = (slope / cfg.min_slope).clip(-1.0, 1.0)
    total = cfg.weight_stack + cfg.weight_slope
    direction = (cfg.weight_stack * stack + cfg.weight_slope * slope_norm) / total

    return (np.sign(direction) * er).where(
        stack.notna() & slope.notna() & er.notna()
    )


def classify(features: pd.DataFrame, cfg: RegimeConfig | None = None) -> pd.DataFrame:
    """
    Classify every bar. Returns a frame on the same index with columns:

        trend_strength  float, signed conviction, NaN when undefined
        trend_regime    TrendRegime value
        vol_regime      VolRegime value
        regime          combined label, for display and logging
    """
    cfg = cfg or RegimeConfig()

    if features is None or features.empty:
        return pd.DataFrame(
            columns=["trend_strength", "trend_regime", "vol_regime", "regime"],
            index=features.index if features is not None else None,
        )

    strength = trend_strength(features, cfg)
    slope = features.get("ema_fast_slope")
    if slope is None:
        slope = pd.Series(np.nan, index=features.index)

    known = strength.notna() & slope.notna()

    # A trend requires both conviction AND actual movement. Requiring the slope
    # separately stops a stale but well-ordered EMA stack from reading as a
    # trend long after price has gone sideways.
    is_up = known & (strength >= cfg.trend_threshold) & (slope > cfg.min_slope)
    is_down = known & (strength <= -cfg.trend_threshold) & (slope < -cfg.min_slope)

    trend = pd.Series(
        np.select(
            [~known, is_up, is_down],
            [TrendRegime.UNKNOWN.value, TrendRegime.UP.value, TrendRegime.DOWN.value],
            default=TrendRegime.RANGE.value,
        ),
        index=features.index,
    )

    pct = features.get("vol_percentile")
    if pct is None:
        pct = pd.Series(np.nan, index=features.index)
    vol_known = pct.notna()

    vol = pd.Series(
        np.select(
            [
                ~vol_known,
                pct < cfg.low_vol_percentile,
                pct > cfg.high_vol_percentile,
            ],
            [
                VolRegime.UNKNOWN.value,
                VolRegime.LOW.value,
                VolRegime.HIGH.value,
            ],
            default=VolRegime.NORMAL.value,
        ),
        index=features.index,
    )

    out = pd.DataFrame(index=features.index)
    out["trend_strength"] = strength
    out["trend_regime"] = trend
    out["vol_regime"] = vol
    out["regime"] = np.where(
        (trend == TrendRegime.UNKNOWN.value) | (vol == VolRegime.UNKNOWN.value),
        TrendRegime.UNKNOWN.value,
        trend.str.replace("TREND_", "", regex=False) + " / " + vol.str.replace(
            "_VOLATILITY", " VOL", regex=False
        ),
    )
    return out


def regime_risk_multiplier(
    trend: str, vol: str, favourable_direction: int = 1
) -> float:
    """
    How much of the profile's normal risk this regime justifies (brief §13, §24).

    Deliberately conservative and deliberately simple: an unknown regime gets
    zero, because "we cannot classify this market" is a reason not to trade, not
    a reason to trade at normal size.

    `favourable_direction` is +1 for a long, -1 for a short. Trading against the
    prevailing trend is permitted but sized down; it is not forbidden, because
    mean-reversion in a range is a legitimate setup the backtester should be
    free to evaluate.

    These are starting values. The backtester decides whether they help.
    """
    if trend == TrendRegime.UNKNOWN.value or vol == VolRegime.UNKNOWN.value:
        return 0.0

    if trend == TrendRegime.UP.value:
        base = 1.0 if favourable_direction > 0 else 0.35
    elif trend == TrendRegime.DOWN.value:
        base = 1.0 if favourable_direction < 0 else 0.35
    else:
        base = 0.6  # range: tradeable, but with less directional conviction

    vol_mult = {
        VolRegime.LOW.value: 1.0,
        VolRegime.NORMAL.value: 1.0,
        VolRegime.HIGH.value: 0.5,
    }.get(vol, 0.0)

    return round(base * vol_mult, 4)
