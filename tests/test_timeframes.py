"""
Multi-timeframe alignment tests.

`test_htf_value_not_visible_before_close` is the one that matters: it is the
direct check that a daily reading cannot leak into its own morning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nemi.config import Timeframe
from nemi.engine.regime import RegimeConfig, TrendRegime, classify
from nemi.engine.technical import IndicatorConfig, compute_features
from nemi.engine.timeframes import (
    align_to_base,
    build_multi_timeframe,
    confluence_score,
    to_close_time,
)

CFG = IndicatorConfig()


def hourly_frame(days: int = 40, seed: int = 3) -> pd.DataFrame:
    """Continuous hourly bars — simple and unambiguous for alignment maths."""
    rng = np.random.default_rng(seed)
    n = days * 24
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.004, n)))
    spread = np.abs(rng.normal(0.003, 0.001, n)) * close
    return pd.DataFrame(
        {
            "open": close, "high": close + spread, "low": close - spread,
            "close": close, "volume": rng.lognormal(12, 0.3, n),
        },
        index=idx,
    )


def daily_from_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    return hourly.resample("1D", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min",
         "close": "last", "volume": "sum"}
    ).dropna()


# ─── The leak test ───────────────────────────────────────────────────────────

def test_htf_value_not_visible_before_close():
    """
    A daily bar opening at 2024-01-02 00:00 closes at 2024-01-03 00:00. Every
    hourly bar during 2024-01-02 must therefore still see 2024-01-01's daily
    value, not that day's own.

    The naive `reindex().ffill()` fails exactly here, and the resulting backtest
    looks excellent while being worthless.
    """
    hourly = hourly_frame(10)
    daily = daily_from_hourly(hourly)

    marker = pd.DataFrame({"day_close": daily["close"]}, index=daily.index)
    aligned = align_to_base(marker, Timeframe.D1, hourly.index, prefix="d1_")

    day2 = pd.Timestamp("2024-01-02", tz="UTC")
    day1 = pd.Timestamp("2024-01-01", tz="UTC")

    during_day2 = aligned.loc[
        (aligned.index >= day2) & (aligned.index < day2 + pd.Timedelta(days=1))
    ]
    assert (during_day2["d1_day_close"] == daily.loc[day1, "close"]).all()
    assert (during_day2["d1_day_close"] != daily.loc[day2, "close"]).all()

    # At exactly 2024-01-03 00:00 the day-2 bar has closed and becomes visible.
    at_close = aligned.loc[day2 + pd.Timedelta(days=1), "d1_day_close"]
    assert at_close == daily.loc[day2, "close"]


def test_naive_ffill_would_have_leaked():
    """
    Demonstrates the bug this module exists to prevent, so the contrast is
    pinned rather than merely described in a comment.
    """
    hourly = hourly_frame(10)
    daily = daily_from_hourly(hourly)
    day2 = pd.Timestamp("2024-01-02", tz="UTC")

    naive = daily[["close"]].reindex(hourly.index, method="ffill")
    during_day2 = naive.loc[
        (naive.index >= day2) & (naive.index < day2 + pd.Timedelta(days=1))
    ]
    # The naive approach shows day 2's close during day 2 — future information.
    assert (during_day2["close"] == daily.loc[day2, "close"]).all()


def test_close_time_conversion():
    idx = pd.date_range("2024-01-01", periods=3, freq="1D", tz="UTC")
    closes = to_close_time(idx, Timeframe.D1)
    assert closes[0] == pd.Timestamp("2024-01-02", tz="UTC")


def test_bars_before_first_htf_close_are_nan():
    """No context yet is NaN, never a fabricated default."""
    hourly = hourly_frame(5)
    daily = daily_from_hourly(hourly)
    marker = pd.DataFrame({"x": daily["close"]}, index=daily.index)

    aligned = align_to_base(marker, Timeframe.D1, hourly.index, prefix="d1_")
    first_day = aligned.loc[aligned.index < pd.Timestamp("2024-01-02", tz="UTC")]
    assert first_day["d1_x"].isna().all()


def test_alignment_preserves_base_index():
    hourly = hourly_frame(10)
    daily = daily_from_hourly(hourly)
    features = compute_features(daily, Timeframe.D1, CFG)
    aligned = align_to_base(features, Timeframe.D1, hourly.index)
    assert aligned.index.equals(hourly.index)


def test_close_ts_audit_column_present():
    """Which HTF bar was used must be inspectable, not implicit."""
    hourly = hourly_frame(10)
    daily = daily_from_hourly(hourly)
    marker = pd.DataFrame({"x": daily["close"]}, index=daily.index)
    aligned = align_to_base(marker, Timeframe.D1, hourly.index, prefix="d1_")

    assert "d1_close_ts" in aligned.columns
    known = aligned.dropna(subset=["d1_close_ts"])
    # Every recorded HTF close must be at or before the base bar using it.
    assert (known["d1_close_ts"] <= known.index).all()


# ─── Builder ─────────────────────────────────────────────────────────────────

def test_build_multi_timeframe_namespaces_columns():
    hourly = hourly_frame(60)
    daily = daily_from_hourly(hourly)

    out = build_multi_timeframe(
        {Timeframe.H1: hourly, Timeframe.D1: daily}, base=Timeframe.H1, cfg=CFG
    )

    assert "ema_fast" in out.columns        # base, bare
    assert "1d_ema_fast" in out.columns     # higher, prefixed
    assert out.index.equals(hourly.index)


def test_build_ignores_finer_timeframes():
    """Upsampling a finer series onto a coarser base is not silently invented."""
    hourly = hourly_frame(60)
    daily = daily_from_hourly(hourly)

    out = build_multi_timeframe(
        {Timeframe.H1: hourly, Timeframe.D1: daily}, base=Timeframe.D1, cfg=CFG
    )
    assert not any(c.startswith("1h_") for c in out.columns)
    assert out.index.equals(daily.index)


def test_build_no_lookahead_end_to_end():
    """Truncating the input must not change earlier multi-timeframe values."""
    hourly = hourly_frame(60)
    cut = 900

    full = build_multi_timeframe(
        {Timeframe.H1: hourly, Timeframe.D1: daily_from_hourly(hourly)},
        base=Timeframe.H1, cfg=CFG,
    )
    trunc_hourly = hourly.iloc[:cut]
    truncated = build_multi_timeframe(
        {Timeframe.H1: trunc_hourly, Timeframe.D1: daily_from_hourly(trunc_hourly)},
        base=Timeframe.H1, cfg=CFG,
    )

    common = [c for c in full.columns if c in truncated.columns]
    pd.testing.assert_frame_equal(
        full[common].iloc[:cut], truncated[common], check_exact=False, rtol=1e-9
    )


def test_confluence_score_bounds_and_unknown():
    assert confluence_score(pd.Series({"ema_stack": 1.0, "1d_ema_stack": 1.0})) == 1.0
    assert confluence_score(pd.Series({"ema_stack": -1.0, "1d_ema_stack": -1.0})) == -1.0
    assert confluence_score(pd.Series({"ema_stack": 1.0, "1d_ema_stack": -1.0})) == 0.0
    # No defined reading anywhere must be "unknown", not "neutral".
    assert confluence_score(pd.Series({"ema_stack": np.nan})) is None


# ─── Regime ──────────────────────────────────────────────────────────────────

def trend_frame(n: int, rate: float) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC")
    close = 100 * (rate ** np.arange(n))
    return pd.DataFrame(
        {"open": close, "high": close * 1.002, "low": close * 0.998,
         "close": close, "volume": np.full(n, 1e6)},
        index=idx,
    )


def test_regime_detects_uptrend_and_downtrend():
    up = compute_features(trend_frame(400, 1.004), Timeframe.D1, CFG)
    assert classify(up)["trend_regime"].iloc[-1] == TrendRegime.UP.value

    down = compute_features(trend_frame(400, 0.996), Timeframe.D1, CFG)
    assert classify(down)["trend_regime"].iloc[-1] == TrendRegime.DOWN.value


def oscillating_frame(n: int, period_bars: float) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC")
    close = 100 + 3 * np.sin(np.arange(n) / (period_bars / (2 * np.pi)))
    return pd.DataFrame(
        {"open": close, "high": close * 1.002, "low": close * 0.998,
         "close": close, "volume": np.full(n, 1e6)},
        index=idx,
    )


@pytest.mark.parametrize("period_bars", [15, 50])
def test_regime_detects_range(period_bars):
    """
    Oscillations must not read as trends. An earlier classifier blended the EMA
    stack into the trend gate and called 77% of a 50-bar sine a trend, because
    the stack is ordered ~80% of the time regardless of what price does.
    """
    df = oscillating_frame(400, period_bars)
    regimes = classify(compute_features(df, Timeframe.D1, CFG))["trend_regime"]
    tail = regimes.iloc[-100:]
    assert (tail == TrendRegime.RANGE.value).mean() > 0.9


def test_random_walk_is_mostly_range():
    """
    An efficient market is close to a random walk. If the classifier calls that
    a trend, NEMI will chase noise — so this is the honesty check that matters
    most for real data.
    """
    n = 400
    rng = np.random.default_rng(9)
    idx = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, n)))
    df = pd.DataFrame(
        {"open": close, "high": close * 1.004, "low": close * 0.996,
         "close": close, "volume": np.full(n, 1e6)},
        index=idx,
    )
    regimes = classify(compute_features(df, Timeframe.D1, CFG))["trend_regime"]
    tail = regimes.iloc[-100:]
    assert (tail == TrendRegime.RANGE.value).mean() > 0.8


def test_warmup_is_uncertain_not_range():
    """
    The critical honesty property: an unclassifiable market must not be
    rendered as a confident RANGE.
    """
    features = compute_features(trend_frame(400, 1.004), Timeframe.D1, CFG)
    regimes = classify(features)
    assert regimes["trend_regime"].iloc[0] == TrendRegime.UNKNOWN.value
    assert regimes["trend_regime"].iloc[10] == TrendRegime.UNKNOWN.value


def test_unknown_regime_gets_zero_risk():
    from nemi.engine.regime import VolRegime, regime_risk_multiplier

    assert regime_risk_multiplier(
        TrendRegime.UNKNOWN.value, VolRegime.NORMAL.value
    ) == 0.0
    assert regime_risk_multiplier(
        TrendRegime.UP.value, VolRegime.UNKNOWN.value
    ) == 0.0


def test_risk_multiplier_ordering():
    from nemi.engine.regime import VolRegime, regime_risk_multiplier

    with_trend = regime_risk_multiplier(TrendRegime.UP.value, VolRegime.NORMAL.value, 1)
    against = regime_risk_multiplier(TrendRegime.UP.value, VolRegime.NORMAL.value, -1)
    high_vol = regime_risk_multiplier(TrendRegime.UP.value, VolRegime.HIGH.value, 1)

    assert with_trend > against          # counter-trend is sized down
    assert with_trend > high_vol         # volatility reduces size
    assert against > 0                   # but counter-trend is not forbidden


def test_classify_is_deterministic():
    features = compute_features(trend_frame(300, 1.003), Timeframe.D1, CFG)
    pd.testing.assert_frame_equal(classify(features), classify(features))


def test_regime_no_lookahead():
    df = trend_frame(400, 1.004)
    cut = 300
    full = classify(compute_features(df, Timeframe.D1, CFG))
    trunc = classify(compute_features(df.iloc[:cut], Timeframe.D1, CFG))
    pd.testing.assert_frame_equal(
        full.iloc[:cut], trunc, check_exact=False, rtol=1e-12
    )
