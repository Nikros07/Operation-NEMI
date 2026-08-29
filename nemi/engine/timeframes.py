"""
Multi-timeframe alignment (brief §11).

Confluence across timeframes is only meaningful if the higher-timeframe reading
was actually available at the moment the lower-timeframe decision was made. That
is the single most common way a multi-timeframe backtest fools itself:

    daily_features.reindex(hourly_index).ffill()

looks harmless and leaks the whole of today's daily bar — including its close —
into every hour of today, starting at the open. The resulting equity curve is
spectacular and completely fictitious.

The fix is mechanical once stated. A higher-timeframe bar opening at T covers
[T, T + interval) and is only knowable at T + interval. So we stamp each HTF row
with its CLOSE time and then take, for each base bar, the last HTF row whose
close is at or before it. `merge_asof` does exactly that.

Consequence worth expecting: at any moment the daily context NEMI sees is
yesterday's completed daily bar, not today's forming one. That is not a
limitation to work around — it is what was genuinely knowable.
"""
from __future__ import annotations

import pandas as pd

from nemi.config import Timeframe
from nemi.engine.technical import IndicatorConfig, compute_features


def to_close_time(index: pd.DatetimeIndex, timeframe: Timeframe) -> pd.DatetimeIndex:
    """Convert bar-open timestamps to the instant the bar became knowable."""
    return index + pd.Timedelta(seconds=timeframe.seconds)


def align_to_base(
    htf_frame: pd.DataFrame,
    htf: Timeframe,
    base_index: pd.DatetimeIndex,
    prefix: str | None = None,
) -> pd.DataFrame:
    """
    Project higher-timeframe features onto a base-timeframe index, causally.

    Each base bar receives the most recent HTF row that had *closed* by the base
    bar's own open time. Base bars before the first HTF close are NaN — there
    was no context yet, and inventing one would defeat the purpose.

    `prefix` namespaces the columns (e.g. "d1_ema_fast") so several timeframes
    can be joined without collision.
    """
    prefix = prefix or f"{htf.value}_"

    if htf_frame is None or htf_frame.empty or len(base_index) == 0:
        return pd.DataFrame(index=base_index)

    right = htf_frame.copy()
    right.index = to_close_time(right.index, htf)
    right = right.sort_index()

    left = pd.DataFrame(index=pd.DatetimeIndex(base_index).sort_values())

    merged = pd.merge_asof(
        left.reset_index(names="ts"),
        right.reset_index(names="htf_close"),
        left_on="ts",
        right_on="htf_close",
        direction="backward",   # last HTF bar closed at or before this base bar
        allow_exact_matches=True,
    ).set_index("ts")

    # Keep the HTF close time: it is the audit trail for which bar was used, and
    # makes a leak visible rather than invisible.
    merged = merged.rename(columns={"htf_close": "close_ts"})
    merged.columns = [f"{prefix}{c}" for c in merged.columns]
    merged.index.name = base_index.name
    return merged


def build_multi_timeframe(
    frames: dict[Timeframe, pd.DataFrame],
    base: Timeframe,
    cfg: IndicatorConfig | None = None,
) -> pd.DataFrame:
    """
    Compute features per timeframe and align everything onto `base`.

    `frames` maps timeframe -> raw OHLCV. The base timeframe's own features keep
    their bare names; higher timeframes are prefixed.

    Timeframes finer than `base` are ignored rather than silently upsampled —
    projecting a 5-minute reading onto an hourly bar would either repeat it or
    require aggregation the caller did not ask for.
    """
    cfg = cfg or IndicatorConfig()

    if base not in frames or frames[base] is None or frames[base].empty:
        return pd.DataFrame()

    base_df = frames[base]
    out = compute_features(base_df, base, cfg)

    for tf, df in frames.items():
        if tf is base or df is None or df.empty:
            continue
        if tf.seconds <= base.seconds:
            continue
        htf_features = compute_features(df, tf, cfg)
        aligned = align_to_base(htf_features, tf, out.index)
        out = out.join(aligned)

    return out


def confluence_score(
    row: pd.Series,
    base_prefix: str = "",
    htf_prefixes: tuple[str, ...] = ("1h_", "4h_", "1d_"),
) -> float | None:
    """
    Fraction of available timeframes whose trend agrees, in [-1, 1].

    Positive means aligned bullish, negative aligned bearish, near zero means
    the timeframes disagree. Returns None when no timeframe has a defined
    reading — the caller must treat that as "unknown", never as neutral.

    Brief §11 is explicit that confluence is a hypothesis to be tested, not an
    assumption. This produces the measurement; whether it earns its place in the
    final score is for the backtester to decide.
    """
    votes: list[float] = []
    for prefix in (base_prefix, *htf_prefixes):
        stack = row.get(f"{prefix}ema_stack")
        if stack is not None and pd.notna(stack):
            votes.append(float(stack))

    if not votes:
        return None
    return sum(votes) / len(votes)
