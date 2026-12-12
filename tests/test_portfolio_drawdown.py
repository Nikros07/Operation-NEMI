"""
Portfolio-Drawdown (§24).

Zwei Eigenschaften tragen alles Weitere: die Equity-Kurve aus einem
Trade-Journal muss dieselbe Formel wie der Monte-Carlo-Simulator ergeben, und
der Drawdown des letzten Punkts darf nie über dem Drawdown der gesamten Kurve
liegen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nemi.backtest.montecarlo import simulate_equity
from nemi.config import BALANCED, PortfolioConfig
from nemi.portfolio.drawdown import (
    current_drawdown,
    equity_curve_from_trades,
    max_drawdown_realized,
)
from nemi.risk.sizing import drawdown_multiplier_from_ladder

CFG = PortfolioConfig()


def journal(r_multiples: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"r_multiple": r_multiples})


# ─── Equity-Kurve ────────────────────────────────────────────────────────────

def test_equity_curve_starts_at_starting_capital():
    eq = equity_curve_from_trades(journal([1.0, -1.0]), 1000.0, BALANCED.risk_per_trade)
    assert eq.iloc[0] == pytest.approx(1000.0)


def test_equity_curve_matches_montecarlo_formula():
    """Realisierter und simulierter Pfad muessen fuer dieselbe R-Folge identisch sein."""
    rs = [1.5, -1.0, 2.0, -1.0, 0.5, -1.0]
    eq = equity_curve_from_trades(journal(rs), CFG.starting_capital_eur, BALANCED.risk_per_trade)

    sim = simulate_equity(
        np.array(rs), starting_capital=CFG.starting_capital_eur,
        risk_per_trade=BALANCED.risk_per_trade,
    )[0]

    np.testing.assert_allclose(eq.to_numpy(), sim, rtol=1e-12)


def test_equity_curve_ignores_unusable_rows():
    eq = equity_curve_from_trades(
        journal([1.0, float("nan"), None, -0.5]), 1000.0, 0.01
    )
    assert len(eq) == 3  # start + 2 verwertbare Trades


def test_equity_curve_empty_journal_is_a_single_point():
    eq = equity_curve_from_trades(journal([]), 1000.0, 0.01)
    assert len(eq) == 1
    assert eq.iloc[0] == pytest.approx(1000.0)


def test_equity_curve_clips_ruinous_r_at_zero():
    """Ein R schlimmer als -1/risk_per_trade darf das Kapital nicht negativ machen."""
    eq = equity_curve_from_trades(journal([-1000.0]), 1000.0, 0.5)
    assert eq.iloc[-1] == pytest.approx(0.0)


def test_equity_curve_rejects_missing_column():
    with pytest.raises(ValueError):
        equity_curve_from_trades(pd.DataFrame({"pnl": [1.0]}), 1000.0, 0.01)


def test_equity_curve_rejects_non_positive_capital():
    with pytest.raises(ValueError):
        equity_curve_from_trades(journal([1.0]), 0.0, 0.01)


def test_equity_curve_rejects_out_of_range_risk():
    with pytest.raises(ValueError):
        equity_curve_from_trades(journal([1.0]), 1000.0, 1.5)


# ─── Drawdown ────────────────────────────────────────────────────────────────

def test_current_drawdown_is_zero_on_new_high():
    eq = equity_curve_from_trades(journal([1.0, 1.0, 1.0]), 1000.0, 0.01)
    assert current_drawdown(eq) == pytest.approx(0.0)


def test_current_drawdown_after_losses():
    eq = equity_curve_from_trades(journal([1.0, -1.0, -1.0]), 1000.0, 0.10)
    dd = current_drawdown(eq)
    assert dd > 0.0
    # Hoch war 1000 * 1.10, aktuell 1000 * 1.10 * 0.90 * 0.90.
    peak = 1000.0 * 1.10
    last = peak * 0.90 * 0.90
    assert dd == pytest.approx(1.0 - last / peak)


def test_current_drawdown_recovers_after_new_high():
    eq = equity_curve_from_trades(journal([-1.0, -1.0, 5.0, 5.0]), 1000.0, 0.05)
    assert current_drawdown(eq) == pytest.approx(0.0)


def test_current_drawdown_empty_curve_is_zero():
    assert current_drawdown(pd.Series([], dtype=float)) == 0.0


def test_max_drawdown_realized_is_never_smaller_than_current():
    eq = equity_curve_from_trades(
        journal([2.0, -1.0, -1.0, -1.0, 3.0, 3.0]), 1000.0, 0.02
    )
    assert max_drawdown_realized(eq) >= current_drawdown(eq)


def test_max_drawdown_realized_sees_a_dip_that_fully_recovered():
    """current_drawdown waere hier 0 — max_drawdown_realized muss den Einbruch trotzdem zeigen."""
    eq = equity_curve_from_trades(journal([-1.0, -1.0, -1.0, 5.0, 5.0]), 1000.0, 0.05)
    assert current_drawdown(eq) == pytest.approx(0.0)
    assert max_drawdown_realized(eq) > 0.0


# ─── Zusammenspiel mit der Risiko-Engine ────────────────────────────────────

def test_feeds_directly_into_drawdown_ladder():
    """
    Der zentrale Zweck dieses Moduls: current_drawdown() ist ohne Umrechnung
    als drawdown_multiplier_from_ladder()-Eingabe verwendbar.
    """
    eq = equity_curve_from_trades(
        journal([-1.0] * 20), CFG.starting_capital_eur, BALANCED.risk_per_trade
    )
    dd = current_drawdown(eq)
    multiplier = drawdown_multiplier_from_ladder(dd, BALANCED)
    assert 0.0 <= multiplier <= 1.0
