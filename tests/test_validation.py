"""
Validation gate tests.

These pin down the behaviour brief §47 requires: bad data must be detectable and
must produce a refusal to trade, never a silently degraded signal.
"""
from __future__ import annotations

import pandas as pd
import pytest

from nemi.config import DataQualityConfig, Timeframe
from nemi.data.validation import Severity, is_tradeable, validate_frame

CFG = DataQualityConfig(min_bars_for_indicators=10, max_staleness_ratio=1.5)


def make_frame(n: int = 50, end: str = "2026-08-28 00:00", freq: str = "1D",
               start_price: float = 100.0) -> pd.DataFrame:
    """A clean, well-formed OHLCV frame with a mild uptrend."""
    idx = pd.date_range(end=pd.Timestamp(end, tz="UTC"), periods=n, freq=freq)
    close = [start_price * (1.001 ** i) for i in range(n)]
    return pd.DataFrame(
        {
            "open": [c * 0.999 for c in close],
            "high": [c * 1.005 for c in close],
            "low": [c * 0.995 for c in close],
            "close": close,
            "volume": [1_000_000.0] * n,
        },
        index=idx,
    )


NOW = pd.Timestamp("2026-08-28 00:00", tz="UTC")


# ─── Mechanical validation ───────────────────────────────────────────────────

def test_clean_frame_passes():
    df = make_frame()
    clean, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)
    assert not report.fatal
    assert len(clean) == len(df)
    assert report.rows_out == 50


def test_empty_frame_is_fatal():
    clean, report = validate_frame(pd.DataFrame(), "TEST", Timeframe.D1, CFG, now=NOW)
    assert report.fatal
    assert clean.empty
    allowed, reason = is_tradeable(report, CFG)
    assert not allowed and "fatal" in reason


def test_missing_columns_is_fatal():
    df = make_frame().drop(columns=["volume"])
    _, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)
    assert report.fatal
    assert any(f.code == "SCHEMA" for f in report.findings)


def test_impossible_bars_are_dropped_not_repaired():
    df = make_frame()
    df.iloc[5, df.columns.get_loc("high")] = 1.0     # high < low
    df.iloc[9, df.columns.get_loc("close")] = 1e6    # close above high

    clean, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)

    assert len(clean) == len(df) - 2
    finding = next(f for f in report.findings if f.code == "IMPOSSIBLE_BAR")
    assert finding.count == 2
    # A dropped bar must leave a hole, never an interpolated value.
    assert df.index[5] not in clean.index
    assert df.index[9] not in clean.index


def test_negative_and_zero_prices_rejected():
    df = make_frame()
    df.iloc[3, df.columns.get_loc("low")] = -5.0
    clean, _ = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)
    assert df.index[3] not in clean.index


def test_duplicate_timestamps_keep_last():
    """A refetched bar supersedes the earlier copy of the same timestamp."""
    df = make_frame(n=20)
    dup = df.iloc[[10]].copy()
    # Must stay structurally valid, or the impossible-bar filter removes it
    # before the dedup result can be observed.
    dup["volume"] = 999_999.0
    df = pd.concat([df, dup])

    clean, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)

    assert clean.index.is_unique
    assert any(f.code == "DUPLICATE_TS" for f in report.findings)
    assert clean.loc[df.index[10], "volume"] == 999_999.0


def test_naive_index_is_localised_to_utc():
    df = make_frame()
    df.index = df.index.tz_localize(None)
    clean, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)
    assert clean.index.tz is not None
    assert not report.fatal


def test_price_spike_flagged_but_bar_retained():
    df = make_frame()
    # Simulate an unadjusted 4:1 split: price collapses 75% in one bar.
    df.iloc[30:, df.columns.get_loc("close")] /= 4.0
    df.iloc[30:, df.columns.get_loc("open")] /= 4.0
    df.iloc[30:, df.columns.get_loc("high")] /= 4.0
    df.iloc[30:, df.columns.get_loc("low")] /= 4.0

    clean, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)

    # The bar is structurally valid, so it stays; the anomaly is reported.
    assert len(clean) == len(df)
    assert any(f.code == "PRICE_SPIKE" for f in report.findings)


# ─── Trade-eligibility policy ────────────────────────────────────────────────

def test_insufficient_history_blocks_trading():
    df = make_frame(n=5)
    _, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)
    allowed, reason = is_tradeable(report, CFG)
    assert not allowed
    assert "insufficient history" in reason


def test_stale_data_blocks_trading():
    df = make_frame(n=50, end="2026-08-20 00:00")
    _, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)

    assert report.staleness_intervals is not None
    assert report.staleness_intervals > 3
    allowed, reason = is_tradeable(report, CFG)
    assert not allowed
    assert "stale" in reason


def test_overnight_gap_does_not_make_intraday_stale():
    """
    Regression: hourly US equity bars are ~17 nominal intervals old every night.
    Gating on nominal intervals refused every intraday symbol outside the
    session — including at the open, when the data is perfectly current.
    """
    days = pd.bdate_range(end=pd.Timestamp("2026-08-27", tz="UTC"), periods=20)
    idx = pd.DatetimeIndex(
        [d + pd.Timedelta(hours=h) for d in days for h in range(14, 21)]
    )
    df = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6},
        index=idx,
    )

    # 08:00 UTC the next morning — 15h after the last bar, pre-market.
    now = idx[-1] + pd.Timedelta(hours=15)
    _, report = validate_frame(df, "TEST", Timeframe.H1, CFG, now=now)

    assert report.staleness_intervals > 3        # naive measure says "stale"
    assert report.staleness_ratio < 1.5          # session-aware measure does not
    allowed, reason = is_tradeable(report, CFG)
    assert allowed, reason


def test_genuine_intraday_outage_is_still_stale():
    """The session tolerance above must not hide a real feed failure."""
    days = pd.bdate_range(end=pd.Timestamp("2026-08-27", tz="UTC"), periods=20)
    idx = pd.DatetimeIndex(
        [d + pd.Timedelta(hours=h) for d in days for h in range(14, 21)]
    )
    df = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6},
        index=idx,
    )

    now = idx[-1] + pd.Timedelta(days=6)  # well beyond a weekend
    _, report = validate_frame(df, "TEST", Timeframe.H1, CFG, now=now)

    assert report.staleness_ratio > 1.5
    allowed, reason = is_tradeable(report, CFG)
    assert not allowed
    assert "stale" in reason


def test_fresh_data_is_tradeable():
    df = make_frame(n=50)
    _, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)
    allowed, reason = is_tradeable(report, CFG)
    assert allowed, reason


def test_recent_price_spike_blocks_trading():
    """A fresh spike suggests an unrecorded split — refuse rather than guess."""
    df = make_frame(n=50)
    # Divide the whole bar, not just close: dividing close alone would put it
    # below low and the bar would be dropped as impossible before it can spike.
    for col in ("open", "high", "low", "close"):
        df.iloc[45:, df.columns.get_loc(col)] /= 4.0

    _, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)
    assert report.last_spike_bars_ago == 4
    allowed, reason = is_tradeable(report, CFG)
    assert not allowed
    assert "spike" in reason


def test_old_price_spike_does_not_block_forever():
    """
    Prices are split-adjusted on read, so an old spike is more likely a genuine
    crash than a data fault. Blocking on it permanently would disqualify any
    symbol that ever had one bad day.
    """
    df = make_frame(n=300)
    for col in ("open", "high", "low", "close"):
        df.iloc[50:, df.columns.get_loc(col)] /= 4.0

    _, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)

    assert report.last_spike_bars_ago == 249
    assert any(f.code == "PRICE_SPIKE" for f in report.findings)  # still recorded
    allowed, reason = is_tradeable(report, CFG)
    assert allowed, reason


@pytest.mark.parametrize("tf,seconds", [
    (Timeframe.M1, 60), (Timeframe.M5, 300), (Timeframe.M15, 900),
    (Timeframe.H1, 3600), (Timeframe.H4, 14400), (Timeframe.D1, 86400),
])
def test_timeframe_seconds(tf, seconds):
    assert tf.seconds == seconds


def test_completeness_robust_to_weekends():
    """
    Daily bars skip weekends. Naive interval maths would call every equity
    series ~30% incomplete and block all trading.
    """
    idx = pd.bdate_range(end=pd.Timestamp("2026-08-28", tz="UTC"), periods=60)
    df = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6},
        index=idx,
    )
    _, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)
    assert report.completeness > 0.95
    assert not any(f.code == "SPARSE" for f in report.findings)


def test_real_gap_is_detected():
    """
    The weekend-tolerance above must not blind the check to genuine outages —
    a three-month hole would silently corrupt every indicator built over it.
    """
    idx = pd.bdate_range(end=pd.Timestamp("2026-08-28", tz="UTC"), periods=120)
    keep = idx[:40].append(idx[100:])  # ~60 business days missing in the middle
    df = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6},
        index=keep,
    )

    _, report = validate_frame(df, "TEST", Timeframe.D1, CFG, now=NOW)

    assert report.completeness < 0.75
    assert any(f.code == "SPARSE" for f in report.findings)
    allowed, reason = is_tradeable(report, CFG)
    assert not allowed
    assert "sparse" in reason


def test_intraday_session_breaks_are_not_holes():
    """
    Hourly bars have 17h overnight and 65h weekend gaps by construction. Those
    are routine, and must not read as missing data.
    """
    days = pd.bdate_range(end=pd.Timestamp("2026-08-28", tz="UTC"), periods=20)
    stamps = [
        d + pd.Timedelta(hours=h) for d in days for h in range(14, 21)
    ]  # 7 hourly bars per session
    idx = pd.DatetimeIndex(stamps)
    df = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6},
        index=idx,
    )

    _, report = validate_frame(df, "TEST", Timeframe.H1, CFG, now=idx[-1])
    assert report.completeness > 0.95
