"""
Risiko-Engine (§21-23).

Zwei Eigenschaften tragen alles Weitere: der Trailing-Stop darf sich nie
zurückbewegen, und er darf zum Bar i nur Bars <= i kennen. Ohne beides ist jede
Backtest-Aussage über Ausstiege wertlos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nemi.config import BALANCED, CONSERVATIVE, PortfolioConfig
from nemi.risk.sizing import (
    PositionSize,
    drawdown_multiplier_from_ladder,
    position_size,
)
from nemi.risk.stops import TrailingMode, initial_stop, trailing_stop

CFG = PortfolioConfig()


def bars(n: int = 200, seed: int = 3, drift: float = 0.0008) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.012, n)))
    spread = np.abs(rng.normal(0.006, 0.002, n)) * close
    return pd.DataFrame(
        {"open": close, "high": close + spread, "low": close - spread,
         "close": close, "volume": np.full(n, 1e6)},
        index=idx,
    )


def atr_of(df: pd.DataFrame) -> pd.Series:
    from nemi.engine.technical import atr
    return atr(df["high"], df["low"], df["close"], 14)


# ─── Initialer Stop ──────────────────────────────────────────────────────────

def test_initial_stop_is_below_entry_for_long():
    s = initial_stop(100.0, atr=2.0, swing_level=96.0, direction=1, profile=BALANCED)
    assert s < 100.0


def test_initial_stop_is_above_entry_for_short():
    s = initial_stop(100.0, atr=2.0, swing_level=104.0, direction=-1, profile=BALANCED)
    assert s > 100.0


def test_initial_stop_takes_the_wider_of_atr_and_structure():
    """Der engere der beiden Punkte läge im Rauschen — der weitere gewinnt."""
    near = initial_stop(100.0, atr=2.0, swing_level=99.5, direction=1, profile=BALANCED)
    far = initial_stop(100.0, atr=2.0, swing_level=90.0, direction=1, profile=BALANCED)
    assert far < near


def test_conservative_profile_uses_wider_stop():
    b = initial_stop(100.0, 2.0, 99.0, 1, BALANCED)
    c = initial_stop(100.0, 2.0, 99.0, 1, CONSERVATIVE)
    assert c <= b  # groesserer atr_stop_mult => weiter entfernt


# ─── Trailing-Stop ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", list(TrailingMode))
def test_trailing_never_moves_backwards_long(mode):
    df = bars()
    a = atr_of(df)
    ts = trailing_stop(df, entry_idx=50, entry=float(df["close"].iloc[50]),
                       direction=1, atr_series=a, profile=BALANCED, mode=mode)
    vals = ts.dropna()
    if len(vals) > 1:
        assert (vals.diff().dropna() >= -1e-9).all(), f"{mode} faellt zurueck"


@pytest.mark.parametrize("mode", list(TrailingMode))
def test_trailing_never_moves_backwards_short(mode):
    df = bars(drift=-0.0008)
    a = atr_of(df)
    ts = trailing_stop(df, entry_idx=50, entry=float(df["close"].iloc[50]),
                       direction=-1, atr_series=a, profile=BALANCED, mode=mode)
    vals = ts.dropna()
    if len(vals) > 1:
        # Bei Short darf der Stop nur fallen.
        assert (vals.diff().dropna() <= 1e-9).all(), f"{mode} steigt wieder"


def test_trailing_has_no_lookahead():
    """
    Auf abgeschnittenen Daten neu berechnen; die Überlappung muss exakt
    übereinstimmen. Andernfalls sieht der Stop Bars, die es noch nicht gab.
    """
    df = bars(300)
    cut = 220
    entry_idx, entry = 50, float(df["close"].iloc[50])

    full = trailing_stop(df, entry_idx, entry, 1, atr_of(df), BALANCED)
    part_df = df.iloc[:cut]
    part = trailing_stop(part_df, entry_idx, entry, 1, atr_of(part_df), BALANCED)

    common = full.index.intersection(part.index)
    pd.testing.assert_series_equal(
        full.loc[common], part.loc[common], check_exact=False, rtol=1e-9
    )


def test_trailing_stays_below_the_high_water_mark():
    """
    Der Stop darf durchaus ÜBER dem aktuellen Kurs liegen — das ist genau der
    Ausstiegsfall. Was nicht sein darf: dass er über den bisherigen Höchstkurs
    steigt, denn dann wäre er nie erreichbar gewesen.
    """
    df = bars()
    ts = trailing_stop(df, 50, float(df["close"].iloc[50]), 1, atr_of(df), BALANCED)
    peak = df["close"].cummax()
    both = pd.concat([ts, peak], axis=1).dropna()
    assert (both.iloc[:, 0] <= both.iloc[:, 1] + 1e-9).all()


# ─── Positionsgröße ──────────────────────────────────────────────────────────

def test_risk_matches_budget():
    p = position_size(1000.0, entry=100.0, stop=95.0, profile=BALANCED,
                      portfolio_cfg=CFG)
    if p.rejected_reason is None:
        assert p.risk_eur == pytest.approx(1000.0 * BALANCED.risk_per_trade, rel=0.15)


def test_tighter_stop_gives_larger_position():
    """
    Abstände so gewählt, dass beide das Kostengate passieren — ein sehr enger
    Stop riskiert absolut so wenig, dass die Fixkosten ihn zu Recht kippen,
    was `test_tight_stop_rejected_on_cost_share` separat prüft.
    """
    tight = position_size(10_000.0, 100.0, 95.0, BALANCED, CFG)
    wide = position_size(10_000.0, 100.0, 85.0, BALANCED, CFG)
    assert tight.rejected_reason is None and wide.rejected_reason is None
    assert tight.shares > wide.shares


def test_tight_stop_rejected_on_cost_share():
    """
    Ein sehr enger Stop deckelt die Position und damit den riskierten Betrag.
    Fixkosten werden dadurch zum dominanten Anteil — der Trade lohnt nicht.
    """
    p = position_size(10_000.0, 100.0, 99.0, BALANCED, CFG)
    assert p.shares == 0
    assert p.cost_to_risk_ratio > CFG.max_cost_to_risk_ratio


def test_max_position_pct_caps_notional():
    p = position_size(10_000.0, 100.0, 99.9, BALANCED, CFG)
    assert p.notional_eur <= 10_000.0 * BALANCED.max_position_pct + 1e-6


def test_uneconomic_trade_is_rejected():
    """
    Kosten, die einen zu großen Teil des Risikos auffressen, machen den Trade
    sinnlos — er muss abgelehnt werden, nicht verkleinert durchgewinkt.
    """
    p = position_size(200.0, entry=100.0, stop=99.5, profile=BALANCED,
                      portfolio_cfg=PortfolioConfig(commission_flat_eur=2.0))
    assert p.rejected_reason is not None
    assert p.shares == 0


def test_zero_multiplier_blocks_the_trade():
    p = position_size(1000.0, 100.0, 95.0, BALANCED, CFG, drawdown_multiplier=0.0)
    assert p.shares == 0


def test_whole_shares_reject_instead_of_rounding_up():
    cfg = PortfolioConfig(fractional_shares=False)
    p = position_size(300.0, entry=900.0, stop=880.0, profile=BALANCED,
                      portfolio_cfg=cfg)
    assert p.shares == 0 and p.rejected_reason is not None


def test_short_side_is_mirrored():
    long_p = position_size(10_000.0, 100.0, 95.0, BALANCED, CFG)
    short_p = position_size(10_000.0, 100.0, 105.0, BALANCED, CFG)
    assert long_p.shares == pytest.approx(short_p.shares, rel=1e-6)


def test_result_is_a_position_size():
    assert isinstance(position_size(1000.0, 100.0, 95.0, BALANCED, CFG), PositionSize)


# ─── Drawdown-Leiter ─────────────────────────────────────────────────────────

def test_ladder_is_full_size_when_flat():
    assert drawdown_multiplier_from_ladder(0.0, BALANCED) == pytest.approx(1.0)


def test_ladder_halts_at_critical_drawdown():
    worst = BALANCED.drawdown_ladder[0][0]
    assert drawdown_multiplier_from_ladder(worst + 0.05, BALANCED) == 0.0


def test_ladder_is_monotonic():
    """Mehr Drawdown darf nie mehr Risiko erlauben."""
    prev = 1.1
    for dd in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
        m = drawdown_multiplier_from_ladder(dd, BALANCED)
        assert m <= prev + 1e-9
        prev = m


def test_conservative_halts_earlier_than_aggressive():
    from nemi.config import AGGRESSIVE
    dd = 0.16
    assert (drawdown_multiplier_from_ladder(dd, CONSERVATIVE)
            <= drawdown_multiplier_from_ladder(dd, AGGRESSIVE))
