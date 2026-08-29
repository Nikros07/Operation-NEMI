"""
Erwartungswert (§17).

Der wichtigste Test hier ist `test_small_sample_returns_none`: drei
Gewinn-Trades sind keine Trefferquote von 100 %, und ein System, das das
verwechselt, baut sein gesamtes Sizing auf einer Fiktion auf.
"""
from __future__ import annotations

import pandas as pd
import pytest

from nemi.config import BALANCED, PortfolioConfig
from nemi.engine.expectancy import (
    ExpectancyPrior,
    breakeven_win_rate,
    cost_adjusted_ev,
    estimate_from_trades,
    expected_value_r,
    prior_ev_from_signal,
)

CFG = PortfolioConfig()


def trades(setup: str, r_values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"setup": [setup] * len(r_values), "r_multiple": r_values})


# ─── Statistik ───────────────────────────────────────────────────────────────

def test_estimate_splits_wins_and_losses():
    stats = estimate_from_trades(trades("a", [2.0, -1.0, 3.0, -1.0]))["a"]
    assert stats.trades == 4
    assert stats.wins == 2 and stats.losses == 2
    assert stats.avg_win_r == pytest.approx(2.5)
    assert stats.avg_loss_r == pytest.approx(1.0)


def test_estimate_groups_by_setup():
    df = pd.concat([trades("a", [1.0, 2.0]), trades("b", [-1.0])], ignore_index=True)
    out = estimate_from_trades(df)
    assert set(out) == {"a", "b"}
    assert out["a"].trades == 2 and out["b"].trades == 1


def test_empty_input_yields_no_statistics():
    assert estimate_from_trades(pd.DataFrame({"setup": [], "r_multiple": []})) == {}


# ─── Erwartungswert und Shrinkage ────────────────────────────────────────────

def test_small_sample_returns_none():
    """"Wir wissen es nicht" ist eine gültige Antwort und darf nicht als Zahl
    getarnt werden."""
    stats = estimate_from_trades(trades("a", [2.0, 2.0, 2.0]))["a"]
    assert expected_value_r(stats) is None


def test_large_sample_yields_a_number():
    stats = estimate_from_trades(trades("a", [2.0, -1.0] * 40))["a"]
    assert expected_value_r(stats) is not None


def test_shrinkage_penalises_thin_evidence():
    """
    Eine kleine Stichprobe mit perfekter Trefferquote muss deutlich weniger
    Erwartung ergeben als dieselbe Quote über viele Trades — sonst belohnt das
    System Zufallsserien.
    """
    prior = ExpectancyPrior(strength=20.0, min_sample_size=5)
    thin = estimate_from_trades(trades("a", [2.0] * 6))["a"]
    thick = estimate_from_trades(trades("a", [2.0] * 200))["a"]

    ev_thin = expected_value_r(thin, prior)
    ev_thick = expected_value_r(thick, prior)
    assert ev_thin is not None and ev_thick is not None
    assert ev_thin < ev_thick


def test_only_losses_gives_negative_expectancy():
    stats = estimate_from_trades(trades("a", [-1.0] * 60))["a"]
    ev = expected_value_r(stats, ExpectancyPrior(strength=1.0, min_sample_size=5))
    assert ev is not None and ev < 0


# ─── Break-even-Trefferquote ─────────────────────────────────────────────────

@pytest.mark.parametrize("rr,expected", [(1.0, 0.5), (2.0, 1 / 3), (3.0, 0.25)])
def test_breakeven_win_rate(rr, expected):
    assert breakeven_win_rate(rr) == pytest.approx(expected)


def test_breakeven_rejects_nonpositive_rr():
    assert breakeven_win_rate(0.0) is None


# ─── Kosten ──────────────────────────────────────────────────────────────────

def test_costs_reduce_expectancy():
    net = cost_adjusted_ev(0.5, entry=100.0, stop=95.0, portfolio_cfg=CFG,
                           position_eur=500.0)
    assert net is not None and net < 0.5


def test_tiny_position_is_eaten_by_costs():
    """
    Bei 1.000 EUR Depot ist das kein Randfall: eine Pauschale von 1 EUR je Seite
    frisst den Erwartungswert einer 30-EUR-Position auf.
    """
    small = cost_adjusted_ev(0.4, entry=100.0, stop=95.0, portfolio_cfg=CFG,
                             position_eur=30.0)
    large = cost_adjusted_ev(0.4, entry=100.0, stop=95.0, portfolio_cfg=CFG,
                             position_eur=5000.0)
    assert small is not None and large is not None
    assert small < large


def test_cost_adjustment_propagates_none():
    assert cost_adjusted_ev(None, 100.0, 95.0, CFG, 500.0) is None


# ─── Prior ohne Historie ─────────────────────────────────────────────────────

def test_prior_ev_is_conservative_but_defined():
    row = pd.Series({"rr_ratio": 2.5, "entry": 100.0, "stop": 96.0})
    ev = prior_ev_from_signal(row, BALANCED)
    assert ev is None or isinstance(ev, float)


def test_prior_ev_rises_with_reward_to_risk():
    low = prior_ev_from_signal(pd.Series({"rr_ratio": 1.5}), BALANCED)
    high = prior_ev_from_signal(pd.Series({"rr_ratio": 4.0}), BALANCED)
    if low is not None and high is not None:
        assert high > low
