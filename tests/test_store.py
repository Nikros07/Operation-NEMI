"""
Archive tests.

The load-bearing property here is the no-look-ahead gate (brief §33). If
`load_bars(as_of=T)` can ever return a bar that had not closed by T, every
backtest built on this store is worthless — so it is tested directly.
"""
from __future__ import annotations

import pandas as pd
import pytest

from nemi.config import Timeframe
from nemi.data.store import BarStore


@pytest.fixture
def store(tmp_path):
    return BarStore(tmp_path / "test.db")


def make_frame(n: int = 10, start: str = "2026-08-01", freq: str = "1D",
               price: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range(start=pd.Timestamp(start, tz="UTC"), periods=n, freq=freq)
    return pd.DataFrame(
        {
            "open": [price + i for i in range(n)],
            "high": [price + i + 1 for i in range(n)],
            "low": [price + i - 1 for i in range(n)],
            "close": [price + i + 0.5 for i in range(n)],
            "volume": [1000.0 * (i + 1) for i in range(n)],
        },
        index=idx,
    )


FUTURE = pd.Timestamp("2027-01-01", tz="UTC")


# ─── Round-trip ──────────────────────────────────────────────────────────────

def test_roundtrip_preserves_values(store):
    df = make_frame(10)
    written = store.upsert_bars("AAPL", Timeframe.D1, df, now=FUTURE)
    assert written == 10

    out = store.load_bars("AAPL", Timeframe.D1, adjust="raw")
    assert len(out) == 10
    assert out.index.tz is not None
    pd.testing.assert_series_equal(
        out["close"].reset_index(drop=True),
        df["close"].reset_index(drop=True),
        check_names=False,
    )


def test_upsert_is_idempotent(store):
    df = make_frame(10)
    store.upsert_bars("AAPL", Timeframe.D1, df, now=FUTURE)
    store.upsert_bars("AAPL", Timeframe.D1, df, now=FUTURE)
    assert store.coverage("AAPL", Timeframe.D1).bar_count == 10


def test_upsert_corrects_existing_bar(store):
    """A bar first stored while forming must be correctable once it closes."""
    df = make_frame(5)
    store.upsert_bars("AAPL", Timeframe.D1, df, now=FUTURE)

    revised = df.copy()
    revised.iloc[-1, revised.columns.get_loc("close")] = 999.0
    store.upsert_bars("AAPL", Timeframe.D1, revised, now=FUTURE)

    out = store.load_bars("AAPL", Timeframe.D1, adjust="raw")
    assert out["close"].iloc[-1] == 999.0
    assert len(out) == 5


def test_timeframes_are_isolated(store):
    store.upsert_bars("AAPL", Timeframe.D1, make_frame(10), now=FUTURE)
    store.upsert_bars("AAPL", Timeframe.H1, make_frame(5, freq="1h"), now=FUTURE)
    assert store.coverage("AAPL", Timeframe.D1).bar_count == 10
    assert store.coverage("AAPL", Timeframe.H1).bar_count == 5


def test_coverage_on_empty_archive(store):
    cov = store.coverage("NOPE", Timeframe.D1)
    assert cov.is_empty
    assert cov.last_ts is None


def test_load_empty_returns_well_formed_frame(store):
    out = store.load_bars("NOPE", Timeframe.D1)
    assert out.empty
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.tz is not None


# ─── No-look-ahead gate ──────────────────────────────────────────────────────

def test_as_of_excludes_bars_that_had_not_closed(store):
    """
    Bars open 2026-08-01..08-10 (daily). At as_of = 08-05 00:00, the bar that
    OPENED on 08-04 closes at 08-05 00:00 and is knowable; the bar that opened
    on 08-05 has not closed and must be invisible.
    """
    store.upsert_bars("AAPL", Timeframe.D1, make_frame(10), now=FUTURE)

    as_of = pd.Timestamp("2026-08-05 00:00", tz="UTC")
    out = store.load_bars("AAPL", Timeframe.D1, as_of=as_of, adjust="raw")

    assert out.index.max() == pd.Timestamp("2026-08-04", tz="UTC")
    assert pd.Timestamp("2026-08-05", tz="UTC") not in out.index


def test_as_of_is_monotonic(store):
    """Advancing the clock never removes previously visible bars."""
    store.upsert_bars("AAPL", Timeframe.D1, make_frame(20), now=FUTURE)

    seen = 0
    for day in range(2, 20):
        as_of = pd.Timestamp(f"2026-08-{day:02d}", tz="UTC")
        n = len(store.load_bars("AAPL", Timeframe.D1, as_of=as_of, adjust="raw"))
        assert n >= seen
        seen = n


def test_provisional_bars_excluded_by_default(store):
    """
    A bar whose interval has not elapsed at write time is provisional, and must
    not reach the decision path.
    """
    df = make_frame(10)
    # Clock sits inside the final bar's interval.
    now = df.index[-1] + pd.Timedelta(hours=6)
    store.upsert_bars("AAPL", Timeframe.D1, df, now=now)

    default = store.load_bars("AAPL", Timeframe.D1, adjust="raw")
    with_prov = store.load_bars(
        "AAPL", Timeframe.D1, adjust="raw", include_provisional=True
    )

    assert len(default) == 9
    assert len(with_prov) == 10
    assert df.index[-1] not in default.index


def test_provisional_flips_to_final_on_refetch(store):
    df = make_frame(10)
    store.upsert_bars("AAPL", Timeframe.D1, df, now=df.index[-1] + pd.Timedelta(hours=6))
    assert len(store.load_bars("AAPL", Timeframe.D1, adjust="raw")) == 9

    store.upsert_bars("AAPL", Timeframe.D1, df, now=FUTURE)
    assert len(store.load_bars("AAPL", Timeframe.D1, adjust="raw")) == 10


def test_limit_returns_most_recent_oldest_first(store):
    store.upsert_bars("AAPL", Timeframe.D1, make_frame(20), now=FUTURE)
    out = store.load_bars("AAPL", Timeframe.D1, limit=5, adjust="raw")

    assert len(out) == 5
    assert out.index.is_monotonic_increasing
    assert out.index.max() == pd.Timestamp("2026-08-20", tz="UTC")


# ─── Corporate actions ───────────────────────────────────────────────────────

def test_split_adjustment_removes_artificial_gap(store):
    """
    A 4:1 split halves-and-halves the price. Raw data shows a fake -75% bar;
    split-adjusted data must show a smooth series.
    """
    n = 20
    idx = pd.date_range(start=pd.Timestamp("2026-08-01", tz="UTC"), periods=n, freq="1D")
    close = [400.0] * 10 + [100.0] * 10  # split at index 10
    df = pd.DataFrame(
        {
            "open": close, "high": [c * 1.01 for c in close],
            "low": [c * 0.99 for c in close], "close": close,
            "volume": [1000.0] * n,
        },
        index=idx,
    )
    store.upsert_bars("XYZ", Timeframe.D1, df, now=FUTURE)

    split_ts = idx[10]
    store.upsert_actions(
        "XYZ",
        pd.DataFrame({"splits": [4.0], "dividends": [0.0]}, index=[split_ts]),
    )

    raw = store.load_bars("XYZ", Timeframe.D1, adjust="raw")
    adj = store.load_bars("XYZ", Timeframe.D1, adjust="split")

    assert raw["close"].pct_change().min() < -0.7      # fake crash present
    assert adj["close"].pct_change().min() > -0.01     # gone after adjustment
    # Post-split bars are the reference basis and stay untouched.
    assert adj["close"].iloc[-1] == pytest.approx(100.0)
    assert adj["close"].iloc[0] == pytest.approx(100.0)
    # Volume scales inversely so notional turnover is preserved.
    assert adj["volume"].iloc[0] == pytest.approx(4000.0)


def test_dividends_not_folded_into_split_adjusted_prices(store):
    """
    Dividends are portfolio cash flows, not price adjustments. Under
    adjust='split' the price series must be untouched by a dividend.
    """
    df = make_frame(10)
    store.upsert_bars("XYZ", Timeframe.D1, df, now=FUTURE)
    store.upsert_actions(
        "XYZ",
        pd.DataFrame({"splits": [0.0], "dividends": [5.0]}, index=[df.index[5]]),
    )

    raw = store.load_bars("XYZ", Timeframe.D1, adjust="raw")
    split_adj = store.load_bars("XYZ", Timeframe.D1, adjust="split")
    total_ret = store.load_bars("XYZ", Timeframe.D1, adjust="total_return")

    pd.testing.assert_frame_equal(raw, split_adj)
    # Total-return view does restate pre-dividend history downward.
    assert total_ret["close"].iloc[0] < raw["close"].iloc[0]


def test_dividends_between_sums_cash(store):
    df = make_frame(10)
    store.upsert_bars("XYZ", Timeframe.D1, df, now=FUTURE)
    store.upsert_actions(
        "XYZ",
        pd.DataFrame(
            {"splits": [0.0, 0.0], "dividends": [1.5, 2.0]},
            index=[df.index[2], df.index[7]],
        ),
    )

    total = store.dividends_between("XYZ", df.index[0], df.index[-1])
    assert total == pytest.approx(3.5)
    partial = store.dividends_between("XYZ", df.index[0], df.index[4])
    assert partial == pytest.approx(1.5)


def test_same_action_from_two_timeframes_is_stored_once(store):
    """
    Regression: the daily feed timestamps a dividend at midnight ET, the hourly
    feed at the 09:30 ET open. Stored raw, both land as separate rows and
    `dividends_between` credits the payment twice.
    """
    day = pd.Timestamp("2026-08-10 04:00", tz="UTC")    # from the 1d fetch
    intraday = pd.Timestamp("2026-08-10 13:30", tz="UTC")  # from the 1h fetch

    store.upsert_actions(
        "AAPL", pd.DataFrame({"splits": [0.0], "dividends": [0.27]}, index=[day])
    )
    store.upsert_actions(
        "AAPL", pd.DataFrame({"splits": [0.0], "dividends": [0.27]}, index=[intraday])
    )

    actions = store.load_actions("AAPL")
    assert len(actions) == 1

    total = store.dividends_between(
        "AAPL",
        pd.Timestamp("2026-08-01", tz="UTC"),
        pd.Timestamp("2026-08-31", tz="UTC"),
    )
    assert total == pytest.approx(0.27)


def test_zero_actions_are_not_stored(store):
    """yfinance emits 0.0 rows for non-events; they must not pollute the table."""
    idx = pd.date_range(start=pd.Timestamp("2026-08-01", tz="UTC"), periods=5, freq="1D")
    written = store.upsert_actions(
        "XYZ", pd.DataFrame({"splits": [0.0] * 5, "dividends": [0.0] * 5}, index=idx)
    )
    assert written == 0
    assert store.load_actions("XYZ").empty


# ─── Audit trail ─────────────────────────────────────────────────────────────

def test_ingest_log_records_refusal(store):
    from nemi.data.validation import Severity, ValidationReport

    report = ValidationReport("AAPL", Timeframe.D1, rows_in=0, rows_out=0)
    report.add("EMPTY", Severity.FATAL, "provider returned no rows")
    store.record_ingest(report, 0, False, "fatal data error: EMPTY")

    row = store.last_ingest("AAPL", Timeframe.D1)
    assert row is not None
    assert row["tradeable"] == 0
    assert row["ok"] == 0
    assert "EMPTY" in row["reason"]


def test_stats_counts_across_timeframes(store):
    store.upsert_bars("AAPL", Timeframe.D1, make_frame(10), now=FUTURE)
    store.upsert_bars("MSFT", Timeframe.D1, make_frame(10), now=FUTURE)
    store.upsert_bars("AAPL", Timeframe.H1, make_frame(5, freq="1h"), now=FUTURE)

    stats = store.stats()
    assert stats["total_bars"] == 25
    assert stats["by_timeframe"]["1d"]["symbols"] == 2
    assert stats["by_timeframe"]["1h"]["bars"] == 5
