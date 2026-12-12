"""
Setup library (brief §14).

A setup is a named, independently testable pattern. Each declares the regime it
applies to, detects itself vectorised over full history, and emits a structured
signal — direction, entry, stop, target and component scores — never a bare BUY.

Why several setups rather than one
----------------------------------
Trade frequency should come from breadth, not from lower standards. The regime
engine measures roughly 10% of market time as trending, which means a
trend-only system ignores 90% of the data and then feels pressure to loosen its
thresholds to compensate. That pressure is exactly what produced Apex Capital's
four forced-trade paths.

The honest way to act more often is to have more *kinds* of legitimate
opportunity, each held to the same standard:

    TREND_UP    -> pullback-continuation, breakout          (long)
    TREND_DOWN  -> pullback-continuation, breakdown         (short)
    RANGE       -> mean reversion from the edges            (both)

Range reversion is not a consolation prize. Ranges are where price spends most
of its time, and fading extremes within one is a well-defined edge hypothesis
with a natural stop (beyond the range) and a natural target (the middle).

Every setup here is a HYPOTHESIS. None has been validated yet. The backtester
decides which survive and which are deleted; being in this file is not evidence
that a pattern works.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

from nemi.engine.regime import TrendRegime


class Direction(int, Enum):
    LONG = 1
    SHORT = -1


@dataclass(frozen=True)
class SetupConfig:
    # Pullback: how close price must come back to the fast average, in ATR.
    pullback_atr: float = 1.0
    # Breakout: minimum relative volume to treat a break as real.
    breakout_volume: float = 1.15
    # Range reversion: RSI extremes that define an edge.
    reversion_rsi_low: float = 32.0
    reversion_rsi_high: float = 68.0
    # Range reversion: how close to an edge price must sit, as a fraction of
    # range width. 0.2 means the lower/upper fifth of the range.
    reversion_edge: float = 0.20
    # A range must be at least this many ATR wide to be worth fading; narrower
    # than this and the "edges" are just noise.
    min_range_atr: float = 3.0
    # Reject reversion when ATR exceeds this multiple of its own recent average:
    # a widening range is a breakout forming, and fading one is how
    # mean-reversion systems die.
    max_atr_expansion: float = 1.5
    # Stop distance in ATR that DEFINES the setup's own signal — this is the
    # stop the backtester and decision engine actually trade on, and it does
    # NOT vary by strategy profile. `StrategyProfile.atr_stop_mult` is a
    # separate, currently unwired hypothesis for a profile-scaled stop (see
    # `risk.stops.initial_stop`); nothing in the backtest or live decision
    # path calls it today, so changing a profile's `atr_stop_mult` has no
    # effect on trade risk. Treat that field as not yet implemented rather
    # than as a per-profile override of this one.
    stop_atr: float = 1.75
    # Minimum reward:risk for a signal to be emitted at all.
    min_rr: float = 1.5


@dataclass(frozen=True)
class Signal:
    """One structured setup occurrence (brief §14)."""
    symbol: str
    ts: pd.Timestamp
    setup: str
    direction: int
    entry: float
    stop: float
    target: float
    rr_ratio: float
    atr: float
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def risk_per_share(self) -> float:
        return abs(self.entry - self.stop)

    def __str__(self) -> str:
        side = "LONG " if self.direction > 0 else "SHORT"
        return (
            f"{self.symbol:<6} {side} {self.setup:<18} "
            f"entry={self.entry:.2f} stop={self.stop:.2f} "
            f"target={self.target:.2f} R:R={self.rr_ratio:.2f}"
        )


# ─── Component scores ────────────────────────────────────────────────────────

def _score_components(
    f: pd.DataFrame, r: pd.DataFrame, direction: int, setup_name: str
) -> pd.DataFrame:
    """
    Per-bar component scores in [0, 100], signed by intended direction.

    Kept separate from detection so the decision engine can weigh a setup's
    quality independently of whether it fired, and so the backtester can test
    whether each component carries information (brief §12).

    A component that is constant across signals ranks nothing. Two here had to
    be reworked after measurement showed exactly that: `regime_fit` was scoring
    trend alignment even for range setups (median 0 across 94% of signals), and
    `structure` saturated at its cap (median 100).
    """
    out = pd.DataFrame(index=f.index)

    # Regime fit: how well conditions match what THIS setup needs. A continuation
    # setup wants efficient directional movement; a reversion setup wants the
    # opposite. Scoring both against "trendiness" made the component useless for
    # the dominant setup class.
    er = f["efficiency_ratio"]
    if setup_name.startswith("range_reversion"):
        # Cleaner range (lower ER) is a better reversion environment.
        out["regime_fit"] = ((1.0 - er) * 100).clip(0, 100)
    else:
        aligned = np.sign(r["trend_strength"]) == direction
        out["regime_fit"] = (er * 100 / 0.6).clip(0, 100).where(aligned, 0.0)

    # Momentum, judged against what the setup is trying to do. A long reversion
    # buys oversold RSI — that is the setup, not a weakness, and scoring it as
    # weak momentum penalised reversion signals for their defining property
    # (median 32 across real signals). The same error as `regime_fit` above.
    if setup_name.startswith("range_reversion"):
        # Reversion wants an extreme to fade: the further from neutral, the better.
        out["momentum"] = ((f["rsi"] - 50.0).abs() * 2.5).clip(0, 100)
    else:
        # Continuation wants momentum aligned with the trade.
        out["momentum"] = (50.0 + (f["rsi"] - 50.0) * direction).clip(0, 100)

    # Volatility: prefer normal conditions. Extremes in either direction are
    # penalised — calm markets do not move, violent ones stop you out.
    out["volatility"] = (100.0 - (f["vol_percentile"] - 0.5).abs() * 200).clip(0, 100)

    # Volume: participation confirming the move, saturating at 2x average.
    out["volume"] = ((f["volume_ratio"] - 0.5) * 66.7).clip(0, 100)

    # Structure: room to the opposing level measured against the risk taken to
    # get there, which is the ratio that actually matters. Scaling by ATR alone
    # saturated at the cap for most signals and discriminated nothing.
    room = pd.Series(
        np.where(
            direction > 0,
            f["swing_high"] - f["close"],
            f["close"] - f["swing_low"],
        ),
        index=f.index,
    )
    risk = (f["atr"] * 1.75).replace(0.0, np.nan)
    # 5x room-to-risk scores full marks. Scaled from the observed distribution:
    # at 3x the median signal pinned near the cap, which compresses the top of
    # the range and costs the component its ability to rank.
    out["structure"] = (room / risk * 20.0).clip(0, 100)

    return out


def _rr(entry: pd.Series, stop: pd.Series, target: pd.Series) -> pd.Series:
    risk = (entry - stop).abs()
    reward = (target - entry).abs()
    return reward / risk.replace(0.0, np.nan)


# ─── Setup detectors ─────────────────────────────────────────────────────────
#
# Each returns a boolean Series aligned to the feature index. All conditions are
# evaluated on the current bar only, so they inherit the causality guarantees of
# the feature engine — no shifting into the future anywhere.

def trend_pullback(
    f: pd.DataFrame, r: pd.DataFrame, direction: int, cfg: SetupConfig
) -> pd.Series:
    """
    Continuation: an established trend that has paused near its fast average.

    Requires the trend to still be structurally intact (price on the correct
    side of the mid average) — this buys a pause, not a reversal.
    """
    want = TrendRegime.UP.value if direction > 0 else TrendRegime.DOWN.value
    in_regime = r["trend_regime"] == want

    near_fast = (f["close"] - f["ema_fast"]).abs() <= cfg.pullback_atr * f["atr"]

    if direction > 0:
        intact = f["close"] > f["ema_mid"]
        turning = f["macd_hist"] > f["macd_hist"].shift(1)
    else:
        intact = f["close"] < f["ema_mid"]
        turning = f["macd_hist"] < f["macd_hist"].shift(1)

    return (in_regime & near_fast & intact & turning).fillna(False)


def trend_breakout(
    f: pd.DataFrame, r: pd.DataFrame, direction: int, cfg: SetupConfig
) -> pd.Series:
    """
    Continuation: price clearing the last confirmed swing on real volume.

    The swing level is causally confirmed (see `confirmed_swings`), so this is a
    break of a level that was actually visible beforehand.
    """
    want = TrendRegime.UP.value if direction > 0 else TrendRegime.DOWN.value
    in_regime = r["trend_regime"] == want
    volume_ok = f["volume_ratio"] >= cfg.breakout_volume

    if direction > 0:
        broke = (f["close"] > f["swing_high"]) & (
            f["close"].shift(1) <= f["swing_high"].shift(1)
        )
    else:
        broke = (f["close"] < f["swing_low"]) & (
            f["close"].shift(1) >= f["swing_low"].shift(1)
        )

    return (in_regime & broke & volume_ok).fillna(False)


def range_reversion(
    f: pd.DataFrame, r: pd.DataFrame, direction: int, cfg: SetupConfig
) -> pd.Series:
    """
    Mean reversion from the edge of a range.

    This is the setup class that makes the other ~90% of market time usable.

    Position is measured as a fraction of RANGE WIDTH, and price must be
    bracketed by both edges. An earlier version used "within 0.5 ATR of the last
    confirmed swing" instead, which produced five times as many shorts as longs:
    in a market with upward drift price sits at or above its last swing high
    constantly, so that condition was not detecting a range top at all — it was
    fading breakouts.

    Three guards keep this from becoming a falling-knife catcher:

      * price must be INSIDE the range. Beyond an edge is a breakout, and the
        breakout setup owns that case;
      * the range must be genuinely wide relative to ATR, or its "edges" are
        noise;
      * the range must not be EXPANDING — a widening range is a breakout
        forming, and fading one is how mean-reversion systems die.

    Note the third guard tests expansion, not volatility level. Filtering on
    level (`vol_regime != HIGH`) looks equivalent and is not: `atr_pct` divides
    by price, so it reads higher whenever price is low, and the filter then
    silently suppresses long reversions. On a symmetric oscillation that
    produced 2 longs against 59 shorts — from a filter with no directional term
    in it at all.
    """
    in_regime = r["trend_regime"] == TrendRegime.RANGE.value
    not_expanding = f["atr_expansion"] <= cfg.max_atr_expansion

    width = f["swing_high"] - f["swing_low"]
    real_range = width >= cfg.min_range_atr * f["atr"]
    bracketed = (f["close"] > f["swing_low"]) & (f["close"] < f["swing_high"])
    position = (f["close"] - f["swing_low"]) / width.replace(0.0, np.nan)

    if direction > 0:
        extended = (f["rsi"] <= cfg.reversion_rsi_low) & (position <= cfg.reversion_edge)
    else:
        extended = (f["rsi"] >= cfg.reversion_rsi_high) & (
            position >= 1.0 - cfg.reversion_edge
        )

    return (in_regime & not_expanding & real_range & bracketed & extended).fillna(False)


# Registry: (name, detector, direction, applicable regime label)
SETUPS: tuple[tuple[str, object, int], ...] = (
    ("trend_pullback_long", trend_pullback, Direction.LONG.value),
    ("trend_pullback_short", trend_pullback, Direction.SHORT.value),
    ("trend_breakout_long", trend_breakout, Direction.LONG.value),
    ("trend_breakdown_short", trend_breakout, Direction.SHORT.value),
    ("range_reversion_long", range_reversion, Direction.LONG.value),
    ("range_reversion_short", range_reversion, Direction.SHORT.value),
)


# ─── Level construction ──────────────────────────────────────────────────────

def _levels(
    f: pd.DataFrame, direction: int, setup_name: str, cfg: SetupConfig
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Entry, stop and target per bar.

    Stops are structural where a structure exists and volatility-based
    otherwise — brief §21 rejects arbitrary fixed percentages. Targets differ by
    setup class because the exits are genuinely different: a continuation trade
    runs, a reversion trade is finished when price returns to the middle.
    """
    entry = f["close"]
    atr_stop = cfg.stop_atr * f["atr"]

    if setup_name.startswith("range_reversion"):
        # Stop beyond the range edge; target the range middle.
        if direction > 0:
            stop = pd.concat([f["swing_low"] - 0.5 * f["atr"], entry - atr_stop],
                             axis=1).min(axis=1)
            target = f["ema_mid"]
        else:
            stop = pd.concat([f["swing_high"] + 0.5 * f["atr"], entry + atr_stop],
                             axis=1).max(axis=1)
            target = f["ema_mid"]
    else:
        # Continuation: structural stop behind the trade, R-multiple target.
        if direction > 0:
            stop = pd.concat([f["swing_low"], entry - atr_stop], axis=1).min(axis=1)
            target = entry + 2.5 * (entry - stop)
        else:
            stop = pd.concat([f["swing_high"], entry + atr_stop], axis=1).max(axis=1)
            target = entry - 2.5 * (stop - entry)

    return entry, stop, target


# ─── Scanning ────────────────────────────────────────────────────────────────

def detect_all(
    features: pd.DataFrame,
    regimes: pd.DataFrame,
    symbol: str,
    cfg: SetupConfig | None = None,
) -> pd.DataFrame:
    """
    Run every setup over full history. Returns one row per (bar, setup) hit.

    Vectorised over the whole series rather than evaluated at the latest bar, so
    the backtester can replay the identical detections the live scanner would
    have produced.
    """
    cfg = cfg or SetupConfig()

    if features is None or features.empty or regimes is None or regimes.empty:
        return _empty_signals()

    rows = []
    for name, detector, direction in SETUPS:
        hits = detector(features, regimes, direction, cfg)
        if not hits.any():
            continue

        entry, stop, target = _levels(features, direction, name, cfg)
        rr = _rr(entry, stop, target)
        scores = _score_components(features, regimes, direction, name)

        # A signal with an undefined or unfavourable stop is not a signal.
        valid = (
            hits
            & entry.notna() & stop.notna() & target.notna()
            & (rr >= cfg.min_rr)
            & (((entry - stop) * direction) > 0)   # stop on the correct side
        )
        if not valid.any():
            continue

        idx = features.index[valid]
        block = pd.DataFrame({
            "symbol": symbol,
            "ts": idx,
            "setup": name,
            "direction": direction,
            "entry": entry[valid].to_numpy(),
            "stop": stop[valid].to_numpy(),
            "target": target[valid].to_numpy(),
            "rr_ratio": rr[valid].to_numpy(),
            "atr": features["atr"][valid].to_numpy(),
            "regime": regimes["trend_regime"][valid].to_numpy(),
            "vol_regime": regimes["vol_regime"][valid].to_numpy(),
        })
        for col in scores.columns:
            block[f"score_{col}"] = scores[col][valid].to_numpy()
        rows.append(block)

    if not rows:
        return _empty_signals()

    out = pd.concat(rows, ignore_index=True)
    return out.sort_values("ts").reset_index(drop=True)


def _empty_signals() -> pd.DataFrame:
    cols = [
        "symbol", "ts", "setup", "direction", "entry", "stop", "target",
        "rr_ratio", "atr", "regime", "vol_regime",
        "score_regime_fit", "score_momentum", "score_volatility",
        "score_volume", "score_structure",
    ]
    return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})
