"""
Setup library tests.

The symmetry test is the regression that matters. An earlier range-reversion
implementation keyed on "close within 0.5 ATR of the last confirmed swing",
which in an up-drifting market fires almost continuously on the short side — it
produced 4,649 shorts against 866 longs on real data and was fading breakouts
rather than fading range edges.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nemi.config import Timeframe
from nemi.engine.regime import classify
from nemi.engine.setups import SetupConfig, detect_all, range_reversion
from nemi.engine.technical import IndicatorConfig, compute_features

CFG = IndicatorConfig()
SC = SetupConfig()


def frame_from_close(close: np.ndarray, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(close)
    idx = pd.date_range("2020-01-01", periods=n, freq="1D", tz="UTC")
    spread = np.abs(rng.normal(0.006, 0.002, n)) * close
    return pd.DataFrame(
        {
            "open": close, "high": close + spread, "low": close - spread,
            "close": close, "volume": rng.lognormal(13, 0.35, n),
        },
        index=idx,
    )


def prepare(df: pd.DataFrame):
    f = compute_features(df, Timeframe.D1, CFG)
    return f, classify(f)


def random_walk(n: int = 900, seed: int = 5, drift: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(drift, 0.012, n)))


# ─── Causality ───────────────────────────────────────────────────────────────

def test_setups_have_no_lookahead():
    """Truncating the input must not change any earlier detection."""
    df = frame_from_close(random_walk(900))
    cut = 700

    f_full, r_full = prepare(df)
    full = detect_all(f_full, r_full, "TEST", SC)

    f_cut, r_cut = prepare(df.iloc[:cut])
    truncated = detect_all(f_cut, r_cut, "TEST", SC)

    cutoff = df.index[cut - 1]
    full_before = full[full["ts"] <= cutoff].reset_index(drop=True)
    trunc_before = truncated[truncated["ts"] <= cutoff].reset_index(drop=True)

    assert len(full_before) == len(trunc_before)
    if not full_before.empty:
        pd.testing.assert_series_equal(
            full_before["entry"].astype(float),
            trunc_before["entry"].astype(float),
            check_names=False,
        )
        assert list(full_before["setup"]) == list(trunc_before["setup"])


# ─── The short-bias regression ───────────────────────────────────────────────

def test_range_reversion_is_direction_symmetric():
    """
    On a symmetric oscillation, long and short reversion must fire comparably.
    Gross asymmetry means the detector is keyed on drift, not on range position.
    """
    n = 1200
    t = np.arange(n)
    close = 100 + 12 * np.sin(t / 12.0)  # symmetric, wide enough to fade
    f, r = prepare(frame_from_close(close))

    longs = range_reversion(f, r, 1, SC).sum()
    shorts = range_reversion(f, r, -1, SC).sum()

    assert longs > 0 and shorts > 0
    ratio = max(longs, shorts) / min(longs, shorts)
    assert ratio < 2.0, f"asymmetric: {longs} longs vs {shorts} shorts"


def test_range_reversion_requires_price_inside_range():
    """
    Price beyond an edge is a breakout, not a range trade — the breakout setup
    owns that case. This is the specific condition the old version lacked.
    """
    df = frame_from_close(random_walk(900, drift=0.0008))
    f, r = prepare(df)

    for direction in (1, -1):
        hits = range_reversion(f, r, direction, SC)
        if not hits.any():
            continue
        fired = f[hits]
        assert (fired["close"] > fired["swing_low"]).all()
        assert (fired["close"] < fired["swing_high"]).all()


def test_range_reversion_skips_narrow_ranges():
    """A range narrower than a few ATR has no meaningful edges to fade."""
    tight = SetupConfig(min_range_atr=50.0)  # nothing can be this wide
    df = frame_from_close(random_walk(900))
    f, r = prepare(df)
    assert not range_reversion(f, r, 1, tight).any()
    assert not range_reversion(f, r, -1, tight).any()


# ─── Signal integrity ────────────────────────────────────────────────────────

def test_stops_are_on_the_correct_side():
    df = frame_from_close(random_walk(900))
    f, r = prepare(df)
    sig = detect_all(f, r, "TEST", SC)
    if sig.empty:
        pytest.skip("no signals in this sample")

    longs = sig[sig["direction"] == 1]
    shorts = sig[sig["direction"] == -1]
    assert (longs["stop"] < longs["entry"]).all()
    assert (longs["target"] > longs["entry"]).all()
    assert (shorts["stop"] > shorts["entry"]).all()
    assert (shorts["target"] < shorts["entry"]).all()


def test_min_rr_is_enforced():
    df = frame_from_close(random_walk(900))
    f, r = prepare(df)
    strict = SetupConfig(min_rr=3.0)
    sig = detect_all(f, r, "TEST", strict)
    if not sig.empty:
        assert (sig["rr_ratio"] >= 3.0).all()


def test_scores_are_bounded_and_not_degenerate():
    """
    A component that is constant across signals ranks nothing. Both
    `regime_fit` and `structure` previously pinned at 0 and 100 respectively.
    """
    df = frame_from_close(random_walk(1500, seed=17))
    f, r = prepare(df)
    sig = detect_all(f, r, "TEST", SC)
    if len(sig) < 20:
        pytest.skip("too few signals to judge distribution")

    for col in [c for c in sig.columns if c.startswith("score_")]:
        vals = sig[col].astype(float).dropna()
        assert vals.between(0, 100).all(), f"{col} out of bounds"
        assert vals.nunique() > 1, f"{col} is constant — ranks nothing"
        assert vals.std() > 1.0, f"{col} has no spread (std={vals.std():.2f})"


def test_setups_respect_their_regime():
    df = frame_from_close(random_walk(1200, seed=23))
    f, r = prepare(df)
    sig = detect_all(f, r, "TEST", SC)
    if sig.empty:
        pytest.skip("no signals")

    reversion = sig[sig["setup"].str.startswith("range_reversion")]
    assert (reversion["regime"] == "RANGE").all()

    trend = sig[sig["setup"].str.startswith("trend_")]
    assert trend["regime"].isin(["TREND_UP", "TREND_DOWN"]).all()


def test_no_signals_during_warmup():
    """Unknown regime must never produce a trade candidate."""
    df = frame_from_close(random_walk(900))
    f, r = prepare(df)
    sig = detect_all(f, r, "TEST", SC)
    if sig.empty:
        pytest.skip("no signals")
    assert "UNCERTAIN" not in set(sig["regime"])


def test_empty_input_returns_empty_frame():
    empty = pd.DataFrame()
    out = detect_all(empty, empty, "TEST", SC)
    assert out.empty
    assert "setup" in out.columns
