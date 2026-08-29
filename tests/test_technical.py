"""
Technical engine tests.

`test_no_lookahead_*` are the load-bearing ones. Everything the backtester
concludes rests on features at bar i depending only on bars <= i, and the
cheapest way to be certain is to recompute on a truncated frame and demand the
overlap match exactly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nemi.config import Timeframe
from nemi.engine.technical import (
    IndicatorConfig,
    atr,
    compute_features,
    confirmed_swings,
    ema,
    macd,
    realised_volatility,
    rolling_slope,
    rsi,
    warmup_bars,
)

CFG = IndicatorConfig()


def make_ohlcv(n: int = 400, seed: int = 7) -> pd.DataFrame:
    """Random-walk OHLCV with realistic structure — trends, pullbacks, noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC")

    steps = rng.normal(0.0005, 0.015, n)
    close = 100.0 * np.exp(np.cumsum(steps))
    spread = np.abs(rng.normal(0.006, 0.003, n)) * close

    high = close + spread
    low = close - spread
    open_ = close - rng.normal(0, 0.004, n) * close
    # Keep every bar structurally valid.
    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])

    return pd.DataFrame(
        {
            "open": open_, "high": high, "low": low, "close": close,
            "volume": rng.lognormal(13, 0.4, n),
        },
        index=idx,
    )


# ─── Causality ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cut", [220, 300, 350, 399])
def test_no_lookahead_full_feature_set(cut):
    """
    Recomputing on data truncated at `cut` must reproduce the first `cut` rows
    of the full computation exactly. Any future dependence shows up as a
    mismatch here.
    """
    df = make_ohlcv(400)

    full = compute_features(df, Timeframe.D1, CFG)
    truncated = compute_features(df.iloc[:cut], Timeframe.D1, CFG)

    assert list(full.columns) == list(truncated.columns)
    pd.testing.assert_frame_equal(
        full.iloc[:cut], truncated, check_exact=False, rtol=1e-12,
    )


def test_no_lookahead_swings_specifically():
    """
    Swing detection is centred by nature and is the most likely place for a
    leak. Pinned separately so a regression here is unambiguous.
    """
    df = make_ohlcv(300)
    cut = 250

    hi_full, lo_full = confirmed_swings(df["high"], df["low"], 5)
    hi_cut, lo_cut = confirmed_swings(df["high"].iloc[:cut], df["low"].iloc[:cut], 5)

    pd.testing.assert_series_equal(hi_full.iloc[:cut], hi_cut)
    pd.testing.assert_series_equal(lo_full.iloc[:cut], lo_cut)


def test_swing_is_only_visible_after_confirmation():
    """
    A pivot high must not appear at the bar it occurred on — only `lookback`
    bars later, once it could actually have been confirmed.
    """
    n, lookback = 40, 3
    idx = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC")
    # Gently declining, so no bar ties the rolling max and bar 20 is the only
    # pivot. A perfectly flat series would make every bar a pivot by tie.
    high = pd.Series(100.0 - 0.1 * np.arange(n), index=idx)
    low = pd.Series(90.0 - 0.1 * np.arange(n), index=idx)
    high.iloc[20] = 150.0  # unambiguous pivot

    swing_high, _ = confirmed_swings(high, low, lookback)

    assert pd.isna(swing_high.iloc[20]) or swing_high.iloc[20] != 150.0
    assert swing_high.iloc[20 + lookback - 1] != 150.0
    assert swing_high.iloc[20 + lookback] == 150.0
    assert swing_high.iloc[-1] == 150.0  # persists via ffill


# ─── Warmup honesty ──────────────────────────────────────────────────────────

def test_warmup_stays_nan():
    """
    Apex substituted `current_price` for NaN indicators, turning "unknown" into
    a confident-looking reading. Warmup must remain NaN.
    """
    df = make_ohlcv(400)
    f = compute_features(df, Timeframe.D1, CFG)

    assert f["ema_slow"].iloc[:CFG.ema_slow - 1].isna().all()
    assert pd.notna(f["ema_slow"].iloc[CFG.ema_slow])
    assert f["rsi"].iloc[:CFG.rsi_period - 1].isna().all()
    assert f["atr"].iloc[:CFG.atr_period - 1].isna().all()


def test_features_defined_after_warmup():
    df = make_ohlcv(500)
    f = compute_features(df, Timeframe.D1, CFG)
    tail = f.iloc[warmup_bars(CFG):]

    never_defined = [c for c in tail.columns if tail[c].isna().all()]
    assert not never_defined, f"columns never produce a value: {never_defined}"


def test_empty_input_returns_empty():
    empty = pd.DataFrame(
        {c: pd.Series(dtype="float64")
         for c in ("open", "high", "low", "close", "volume")}
    )
    empty.index = pd.DatetimeIndex([], tz="UTC")
    assert compute_features(empty, Timeframe.D1, CFG).empty


# ─── Indicator correctness ───────────────────────────────────────────────────

def test_rsi_bounds_and_extremes():
    idx = pd.date_range("2024-01-01", periods=60, freq="1D", tz="UTC")

    rising = pd.Series(np.linspace(100, 200, 60), index=idx)
    assert rsi(rising, 14).iloc[-1] == pytest.approx(100.0)

    falling = pd.Series(np.linspace(200, 100, 60), index=idx)
    assert rsi(falling, 14).iloc[-1] == pytest.approx(0.0)

    noisy = pd.Series(100 + np.random.default_rng(3).normal(0, 2, 60), index=idx)
    vals = rsi(noisy, 14).dropna()
    assert vals.between(0, 100).all()


def test_rsi_flat_series_is_neutral():
    """A perfectly flat series has neither gains nor losses — 50, not NaN or 100."""
    idx = pd.date_range("2024-01-01", periods=40, freq="1D", tz="UTC")
    flat = pd.Series(np.full(40, 100.0), index=idx)
    assert rsi(flat, 14).iloc[-1] == pytest.approx(50.0)


def test_atr_matches_manual_true_range():
    idx = pd.date_range("2024-01-01", periods=5, freq="1D", tz="UTC")
    high = pd.Series([10.0, 12.0, 11.0, 13.0, 12.5], index=idx)
    low = pd.Series([9.0, 10.5, 10.0, 11.0, 11.5], index=idx)
    close = pd.Series([9.5, 11.5, 10.5, 12.5, 12.0], index=idx)

    # Wilder ATR(2), seeded by the ewm recursion.
    result = atr(high, low, close, 2)
    # TR: bar0 = 1.0; bar1 = max(1.5, |12-9.5|, |10.5-9.5|) = 2.5
    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == pytest.approx((1.0 + 2.5) / 2, abs=0.3)
    assert (result.dropna() > 0).all()


def test_ema_tracks_and_lags():
    idx = pd.date_range("2024-01-01", periods=100, freq="1D", tz="UTC")
    rising = pd.Series(np.linspace(100, 200, 100), index=idx)
    e = ema(rising, 20)
    assert e.iloc[-1] < rising.iloc[-1]        # lags a rising series
    assert e.iloc[-1] > rising.iloc[-20]       # but tracks it


def test_macd_histogram_is_difference():
    df = make_ohlcv(200)
    line, sig, hist = macd(df["close"])
    pd.testing.assert_series_equal(hist, line - sig, check_names=False)


def test_slope_sign_follows_direction():
    idx = pd.date_range("2024-01-01", periods=60, freq="1D", tz="UTC")
    up = pd.Series(np.linspace(100, 150, 60), index=idx)
    down = pd.Series(np.linspace(150, 100, 60), index=idx)

    assert rolling_slope(up, 20).iloc[-1] > 0
    assert rolling_slope(down, 20).iloc[-1] < 0


def test_slope_is_scale_invariant():
    """A 1%/bar trend must read the same whether the price is 30 or 700."""
    idx = pd.date_range("2024-01-01", periods=60, freq="1D", tz="UTC")
    cheap = pd.Series(30 * (1.01 ** np.arange(60)), index=idx)
    dear = pd.Series(700 * (1.01 ** np.arange(60)), index=idx)

    assert rolling_slope(cheap, 20).iloc[-1] == pytest.approx(
        rolling_slope(dear, 20).iloc[-1], rel=1e-9
    )


def test_realised_vol_scales_with_noise():
    idx = pd.date_range("2024-01-01", periods=200, freq="1D", tz="UTC")
    rng = np.random.default_rng(11)
    calm = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.002, 200))), index=idx)
    wild = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.020, 200))), index=idx)

    v_calm = realised_volatility(calm, 20, Timeframe.D1).iloc[-1]
    v_wild = realised_volatility(wild, 20, Timeframe.D1).iloc[-1]
    assert v_wild > v_calm * 3


def test_vol_percentile_is_self_normalising():
    """Bounded 0-1 so volatility regime needs no hard-coded thresholds."""
    df = make_ohlcv(400)
    f = compute_features(df, Timeframe.D1, CFG)
    vals = f["vol_percentile"].dropna()
    assert not vals.empty
    assert vals.between(0.0, 1.0).all()


def test_volume_ratio_centres_on_one():
    df = make_ohlcv(400)
    f = compute_features(df, Timeframe.D1, CFG)
    ratio = f["volume_ratio"].dropna()
    assert 0.5 < ratio.median() < 1.5


def test_ema_stack_detects_alignment():
    """Stack is +1 in a clean uptrend, -1 in a clean downtrend."""
    n = 400
    idx = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC")
    up = 100 * (1.004 ** np.arange(n))
    df = pd.DataFrame(
        {"open": up, "high": up * 1.002, "low": up * 0.998, "close": up,
         "volume": np.full(n, 1e6)},
        index=idx,
    )
    assert compute_features(df, Timeframe.D1, CFG)["ema_stack"].iloc[-1] == 1.0

    down = 100 * (0.996 ** np.arange(n))
    df2 = pd.DataFrame(
        {"open": down, "high": down * 1.002, "low": down * 0.998, "close": down,
         "volume": np.full(n, 1e6)},
        index=idx,
    )
    assert compute_features(df2, Timeframe.D1, CFG)["ema_stack"].iloc[-1] == -1.0
