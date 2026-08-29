"""
Scanner tests.

Two properties matter most:

  * an empty result is a NORMAL outcome, not a failure — there is no fallback
    path and none may be added (brief §20);
  * the scanner must reproduce, bar for bar, what a full-history computation
    would have produced at that moment (§45). If it does not, the backtester is
    measuring a different system than the one that would trade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nemi.config import Settings, Timeframe
from nemi.data.store import BarStore
from nemi.engine.regime import classify
from nemi.engine.scanner import (
    DEFAULT_WEIGHTS,
    ScanConfig,
    band_for,
    composite_score,
    scan,
    scan_symbol,
)
from nemi.engine.setups import SetupConfig, detect_all
from nemi.engine.technical import IndicatorConfig, compute_features

SYMBOLS = ("AAA", "BBB", "CCC")


def synthetic(n: int = 1400, seed: int = 4) -> pd.DataFrame:
    """Random walk with regime shifts, so both trends and ranges occur."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2019-01-01", periods=n, freq="1D", tz="UTC")
    drift = np.concatenate([
        np.full(n // 3, 0.0012), np.full(n // 3, -0.0002),
        np.full(n - 2 * (n // 3), 0.0008),
    ])
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.013, n) + drift))
    spread = np.abs(rng.normal(0.007, 0.002, n)) * close
    return pd.DataFrame(
        {
            "open": close, "high": close + spread, "low": close - spread,
            "close": close, "volume": rng.lognormal(13, 0.4, n),
        },
        index=idx,
    )


@pytest.fixture
def store(tmp_path):
    s = BarStore(tmp_path / "scan.db")
    future = pd.Timestamp("2030-01-01", tz="UTC")
    for i, sym in enumerate(SYMBOLS):
        s.upsert_bars(sym, Timeframe.D1, synthetic(seed=4 + i), now=future)
    return s


@pytest.fixture
def settings(tmp_path):
    return Settings(universe=SYMBOLS, db_path=tmp_path / "scan.db")


# ─── Scoring ─────────────────────────────────────────────────────────────────

def test_composite_is_weighted_average():
    sig = pd.DataFrame({
        f"score_{k}": [100.0] for k in DEFAULT_WEIGHTS
    })
    assert composite_score(sig, DEFAULT_WEIGHTS).iloc[0] == pytest.approx(100.0)

    sig2 = pd.DataFrame({f"score_{k}": [50.0] for k in DEFAULT_WEIGHTS})
    assert composite_score(sig2, DEFAULT_WEIGHTS).iloc[0] == pytest.approx(50.0)


def test_composite_is_nan_if_any_component_missing():
    """
    A partial score that still looks like a number is exactly the confident-
    but-baseless reading this system exists to avoid.
    """
    sig = pd.DataFrame({f"score_{k}": [80.0] for k in DEFAULT_WEIGHTS})
    sig["score_volume"] = np.nan
    assert pd.isna(composite_score(sig, DEFAULT_WEIGHTS).iloc[0])


@pytest.mark.parametrize("score,expected", [
    (99.0, "EXCEPTIONAL"), (90.0, "HIGH_CONVICTION"), (80.0, "CANDIDATE"),
    (70.0, "WEAK"), (55.0, "WATCH"), (10.0, "NO_TRADE"),
])
def test_band_boundaries(score, expected):
    assert band_for(score) == expected


# ─── NO TRADE is normal ──────────────────────────────────────────────────────

def test_empty_scan_is_a_valid_outcome(store, settings):
    """An impossible threshold must yield nothing — never a fallback pick."""
    candidates, report = scan(
        store, settings, ScanConfig(min_score=101.0),
        as_of=pd.Timestamp("2022-01-01", tz="UTC"),
    )
    assert candidates.empty
    assert report.candidates == 0
    assert report.scanned == len(SYMBOLS)


def test_scan_reports_why_symbols_dropped(store, settings):
    """Every exclusion must be explainable after the fact (brief §45)."""
    _, report = scan(
        store, settings, ScanConfig(),
        as_of=pd.Timestamp("2019-03-01", tz="UTC"),   # inside warmup
    )
    assert len(report.insufficient_data) == len(SYMBOLS)
    assert "scanned" in report.summary()


def test_unknown_symbol_is_reported_not_raised(store, settings):
    candidates, report = scan(
        store, settings, ScanConfig(), symbols=("NOPE",),
        as_of=pd.Timestamp("2022-01-01", tz="UTC"),
    )
    assert candidates.empty
    assert "NOPE" in report.insufficient_data


# ─── Reproducibility and causality ───────────────────────────────────────────

def test_scanner_reproduces_full_history_computation(store, settings):
    """
    The scanner's score for a bar must equal what a full-history computation
    produces for that same bar. A mismatch means the backtester and the live
    scanner are measuring different systems.

    This is not automatic: EMAs use adjust=False and are seeded at the first
    loaded bar, so a short lookback leaves residual seed influence that can move
    an indicator across a threshold.
    """
    sym = SYMBOLS[0]
    bars = store.load_bars(sym, Timeframe.D1, adjust="split")
    f = compute_features(bars, Timeframe.D1, IndicatorConfig())
    r = classify(f)
    reference = detect_all(f, r, sym, SetupConfig())
    reference = reference.assign(score=composite_score(reference, DEFAULT_WEIGHTS))
    reference = reference[reference["score"].notna()]
    if reference.empty:
        pytest.skip("no signals in synthetic sample")

    checked = 0
    for _, row in reference.tail(5).iterrows():
        bar_ts = pd.Timestamp(row["ts"])
        as_of = bar_ts + pd.Timedelta(seconds=Timeframe.D1.seconds)
        found, _ = scan_symbol(
            store, sym, ScanConfig(min_score=0.0), settings.data_quality, as_of=as_of
        )
        assert not found.empty, f"scanner missed a known signal at {bar_ts}"
        match = found[pd.to_datetime(found["ts"]) == bar_ts]
        assert not match.empty
        assert float(match.iloc[0]["score"]) == pytest.approx(
            float(row["score"]), abs=1e-6
        )
        checked += 1
    assert checked > 0


def test_signal_invisible_at_its_own_bar_open(store, settings):
    """
    A bar opening at T is knowable at T + interval. Seeing it at T would be
    look-ahead, and would make every backtest result meaningless.
    """
    sym = SYMBOLS[0]
    bars = store.load_bars(sym, Timeframe.D1, adjust="split")
    f = compute_features(bars, Timeframe.D1, IndicatorConfig())
    r = classify(f)
    reference = detect_all(f, r, sym, SetupConfig())
    if reference.empty:
        pytest.skip("no signals")

    bar_ts = pd.Timestamp(reference.iloc[-1]["ts"])
    found, _ = scan_symbol(
        store, sym, ScanConfig(min_score=0.0), settings.data_quality, as_of=bar_ts
    )
    if not found.empty:
        assert (pd.to_datetime(found["ts"]) < bar_ts).all()


def test_candidates_are_ranked_best_first(store, settings):
    candidates, _ = scan(
        store, settings, ScanConfig(min_score=0.0),
        as_of=pd.Timestamp("2030-01-01", tz="UTC"), history=True,
    )
    if len(candidates) < 2:
        pytest.skip("too few candidates to check ordering")
    scores = candidates["score"].astype(float)
    assert scores.is_monotonic_decreasing


def test_min_score_filters(store, settings):
    high, _ = scan(
        store, settings, ScanConfig(min_score=70.0),
        as_of=pd.Timestamp("2030-01-01", tz="UTC"), history=True,
    )
    if high.empty:
        pytest.skip("no high-scoring candidates")
    assert (high["score"].astype(float) >= 70.0).all()
