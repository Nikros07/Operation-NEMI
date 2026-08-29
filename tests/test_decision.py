"""
Entscheidungs-Engine (§16, §18, §19, §20).

Diese Datei prüft vor allem eine Eigenschaft: dass NO TRADE das normale
Ergebnis ist und keine Schleife, kein Default und kein Bypass daraus doch noch
einen Trade macht (docs/AUDIT.md §2.1). Die Tests, die dafür geradestehen,
sind `test_batch_of_bad_candidates_yields_no_tradeable`,
`test_batch_without_expected_values_trades_nothing` und
`test_second_check_ignores_the_composite_score`.
"""
from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from nemi.config import AGGRESSIVE, BALANCED, CONSERVATIVE
from nemi.engine import decision as decision_module
from nemi.engine.decision import (
    INDEPENDENT_INPUTS,
    Decision,
    Layer,
    LayerResult,
    _raw,
    decide_batch,
    evaluate,
    explain,
    independent_validation,
    tradeable,
)
from nemi.engine.scanner import band_for


def row(**overrides) -> pd.Series:
    """
    Ein sauberes Signal, wie `detect_all` es liefert: Entry 100, Stop 96,
    Target 110 — Risiko 4, Chance 10, also R:R 2.5 und eine Stopweite von
    2 ATR. Alle Zahlen sind untereinander konsistent, damit ein Test genau
    eine Sache kaputtmachen kann.
    """
    base = {
        "symbol": "AAPL",
        "ts": pd.Timestamp("2024-03-14"),
        "setup": "trend_pullback_long",
        "direction": 1,
        "entry": 100.0,
        "stop": 96.0,
        "target": 110.0,
        "rr_ratio": 2.5,
        "atr": 2.0,
        "regime": "TREND_UP",
        "vol_regime": "NORMAL_VOLATILITY",
        "score": 90.0,
    }
    base.update(overrides)
    base.setdefault("band", band_for(float(base["score"])))
    if "score" in overrides and "band" not in overrides:
        base["band"] = band_for(float(base["score"]))
    return pd.Series(base)


def short_row(**overrides) -> pd.Series:
    """Spiegelbild des Long-Signals: Entry 100, Stop 104, Target 90."""
    base = {
        "setup": "range_reversion_short",
        "direction": -1,
        "entry": 100.0,
        "stop": 104.0,
        "target": 90.0,
        "rr_ratio": 2.5,
    }
    base.update(overrides)
    return row(**base)


# ─── Der bestandene Normalfall ───────────────────────────────────────────────

def test_clean_candidate_is_tradeable():
    d = evaluate(row(), BALANCED, ev_estimate=0.5, regime_multiplier=1.0)
    assert d.verdict == "TRADE"
    assert d.is_tradeable
    assert d.rejected_at is None
    assert d.expected_value_r == pytest.approx(0.5)


def test_all_layers_are_present_on_success():
    d = evaluate(row(), BALANCED, ev_estimate=0.5)
    assert [r.layer for r in d.layers] == list(Layer)


def test_layers_appear_in_evaluation_order():
    """Die Reihenfolge ist Teil der Aussage: billige Prüfungen zuerst."""
    d = evaluate(row(), BALANCED, ev_estimate=0.5)
    order = list(Layer)
    seen = [order.index(r.layer) for r in d.layers]
    assert seen == sorted(seen)


def test_confidence_stays_inside_the_unit_interval():
    d = evaluate(row(), BALANCED, ev_estimate=5.0, regime_multiplier=1.0)
    assert 0.0 <= d.confidence <= 1.0


def test_decision_cannot_be_rewritten_after_the_fact():
    """
    Ein NO_TRADE muss ein NO_TRADE bleiben. Apex konnte ein Ergebnis nach der
    Prüfung noch überschreiben — genau das verhindert das Einfrieren.
    """
    d = evaluate(row(score=10.0), BALANCED, ev_estimate=0.5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.verdict = "TRADE"  # type: ignore[misc]


# ─── Schicht 1: Marktzugang und Struktur ─────────────────────────────────────

def test_missing_field_is_rejected_at_eligibility():
    broken = row().drop(labels=["entry"])
    d = evaluate(broken, BALANCED, ev_estimate=0.5)
    assert d.rejected_at is Layer.MARKET_ELIGIBILITY
    assert not d.is_tradeable


def test_stop_on_the_wrong_side_is_rejected_at_eligibility():
    d = evaluate(row(stop=104.0), BALANCED, ev_estimate=0.5)
    assert d.rejected_at is Layer.MARKET_ELIGIBILITY


def test_zero_risk_is_rejected_at_eligibility():
    """Entry gleich Stop: R ist undefiniert, und alles danach teilt durch R."""
    d = evaluate(row(stop=100.0), BALANCED, ev_estimate=0.5)
    assert d.rejected_at is Layer.MARKET_ELIGIBILITY


def test_data_quality_flag_blocks_the_symbol():
    d = evaluate(row(tradeable=False), BALANCED, ev_estimate=0.5)
    assert d.rejected_at is Layer.MARKET_ELIGIBILITY


# ─── Schicht 2: technisches Signal ───────────────────────────────────────────

def test_score_below_profile_minimum_is_rejected_at_technical_layer():
    d = evaluate(row(score=40.0), BALANCED, ev_estimate=0.5)
    assert d.rejected_at is Layer.TECHNICAL_SIGNAL
    assert d.verdict == "NO_TRADE"
    assert not d.is_tradeable


def test_missing_score_is_not_treated_as_zero_but_as_missing():
    d = evaluate(row(score=float("nan")), BALANCED, ev_estimate=0.5)
    assert d.rejected_at is Layer.TECHNICAL_SIGNAL
    assert d.score is None


def test_rr_below_profile_minimum_is_rejected():
    """Score hoch, Geometrie schlecht: das R:R hat ein eigenes Veto."""
    d = evaluate(
        row(target=104.8, rr_ratio=1.2), BALANCED, ev_estimate=0.5
    )
    assert d.rejected_at is Layer.TECHNICAL_SIGNAL
    assert d.layers[-1].detail["failed"] == "rr_ratio"


def test_rejection_stops_the_chain_and_keeps_what_was_checked():
    d = evaluate(row(score=40.0), BALANCED, ev_estimate=0.5)
    checked = [r.layer for r in d.layers]
    assert checked == [Layer.MARKET_ELIGIBILITY, Layer.TECHNICAL_SIGNAL]
    assert d.layer_result(Layer.MARKET_ELIGIBILITY).passed
    assert d.layer_result(Layer.EXPECTED_VALUE) is None


# ─── Schicht 4: Regime ───────────────────────────────────────────────────────

def test_regime_multiplier_zero_blocks():
    d = evaluate(row(), BALANCED, ev_estimate=0.5, regime_multiplier=0.0)
    assert d.rejected_at is Layer.REGIME
    assert not d.is_tradeable


def test_uncertain_regime_blocks_despite_optimistic_multiplier():
    """Das Label aus den Daten schlägt den Multiplikator des Aufrufers."""
    d = evaluate(
        row(regime="UNCERTAIN"), BALANCED, ev_estimate=0.5, regime_multiplier=1.0
    )
    assert d.rejected_at is Layer.REGIME


# ─── Schicht 5: Erwartungswert ───────────────────────────────────────────────

def test_missing_expected_value_is_no_trade():
    d = evaluate(row(), BALANCED, ev_estimate=None)
    assert d.verdict == "NO_TRADE"
    assert d.rejected_at is Layer.EXPECTED_VALUE


def test_missing_expected_value_does_not_become_a_default():
    d = evaluate(row(), BALANCED, ev_estimate=None)
    assert d.expected_value_r is None
    assert d.layer_result(Layer.EXPECTED_VALUE).detail["expected_value_r"] is None


def test_negative_expected_value_beats_a_near_perfect_score():
    d = evaluate(row(score=99.0), BALANCED, ev_estimate=-0.5)
    assert d.verdict == "NO_TRADE"
    assert d.rejected_at is Layer.EXPECTED_VALUE
    assert d.expected_value_r == pytest.approx(-0.5)


def test_expected_value_below_profile_threshold_is_rejected():
    d = evaluate(row(), BALANCED, ev_estimate=0.10)
    assert d.rejected_at is Layer.EXPECTED_VALUE


# ─── Schicht 6: Portfoliorisiko ──────────────────────────────────────────────

def test_portfolio_check_can_veto():
    d = evaluate(
        row(), BALANCED, ev_estimate=0.5,
        portfolio_check=lambda _: (False, "Korrelationslimit erreicht"),
    )
    assert d.rejected_at is Layer.PORTFOLIO_RISK
    assert "Korrelation" in d.layers[-1].reason


def test_failing_portfolio_check_is_a_rejection_not_a_pass():
    """Eine geworfene Exception darf nie als bestanden durchgehen."""
    def blow_up(_):
        raise RuntimeError("Depotstand nicht lesbar")

    d = evaluate(row(), BALANCED, ev_estimate=0.5, portfolio_check=blow_up)
    assert d.rejected_at is Layer.PORTFOLIO_RISK
    assert not d.is_tradeable


def test_unchecked_layer_lowers_confidence():
    checked = evaluate(
        row(), BALANCED, ev_estimate=0.5, portfolio_check=lambda _: True
    )
    unchecked = evaluate(row(), BALANCED, ev_estimate=0.5)
    assert checked.verdict == unchecked.verdict == "TRADE"
    assert checked.confidence > unchecked.confidence


# ─── Schicht 7: unabhängige Zweitprüfung (§19) ───────────────────────────────

def test_second_check_ignores_the_composite_score():
    """
    Der Kern von §19. Dieselben Rohdaten, völlig verschiedene Scores — die
    Zweitprüfung muss buchstäblich dasselbe Ergebnis liefern, sonst prüft sie
    den Score noch einmal statt den Trade.
    """
    honest = row(score=90.0)
    inflated = row(score=99.9, band="EXCEPTIONAL")
    inflated["score_momentum"] = 100.0
    inflated["score_structure"] = 100.0

    primary_a = evaluate(honest, BALANCED, ev_estimate=0.5)
    primary_b = evaluate(inflated, BALANCED, ev_estimate=0.5)
    assert primary_a.score != primary_b.score

    assert independent_validation(honest, primary_a) == independent_validation(
        inflated, primary_b
    )


def test_second_check_may_not_read_the_score_at_all():
    """Die Grenze ist ausführbar, nicht bloß dokumentiert."""
    assert not any(name.startswith("score") for name in INDEPENDENT_INPUTS)
    assert "band" not in INDEPENDENT_INPUTS
    with pytest.raises(ValueError):
        _raw(row(), "score")


def test_second_check_vetoes_an_inconsistent_reward_to_risk():
    """Gemeldetes R:R gegen nachgerechnete Geometrie — hier lügt die Zeile."""
    d = evaluate(row(rr_ratio=5.0), BALANCED, ev_estimate=0.5)
    assert d.verdict == "NO_TRADE"
    assert d.rejected_at is Layer.FINAL
    assert "R:R" in d.layers[-1].reason


def test_second_check_vetoes_a_setup_direction_mismatch():
    mislabelled = row(
        setup="trend_pullback_long", direction=-1,
        entry=100.0, stop=104.0, target=90.0, rr_ratio=2.5,
    )
    d = evaluate(mislabelled, BALANCED, ev_estimate=0.5)
    assert d.rejected_at is Layer.FINAL


def test_second_check_vetoes_an_implausibly_tight_stop():
    d = evaluate(row(atr=40.0), BALANCED, ev_estimate=0.5)
    assert d.rejected_at is Layer.FINAL
    assert d.layers[-1].detail["stop_atr"] == pytest.approx(0.1)


def test_second_check_vetoes_a_decision_about_another_symbol():
    signal = row()
    wrong = Decision(
        verdict="TRADE", symbol="MSFT", setup="trend_pullback_long", direction=1,
        score=90.0, band="HIGH_CONVICTION", expected_value_r=0.5, layers=[],
        rejected_at=None, reasoning="", confidence=0.0,
    )
    result = independent_validation(signal, wrong)
    assert isinstance(result, LayerResult) and not result.passed


def test_soft_concerns_lower_confidence_without_blocking():
    """
    Ein Gegentrend-Trade ist erlaubt (Range-Reversion lebt davon), aber er ist
    weniger überzeugend — und das steht in der Konfidenz, nicht in einem
    stillen Durchgang.
    """
    aligned = evaluate(row(), BALANCED, ev_estimate=0.5, regime_multiplier=1.0)
    counter = evaluate(short_row(), BALANCED, ev_estimate=0.5, regime_multiplier=1.0)
    assert aligned.verdict == counter.verdict == "TRADE"
    assert counter.confidence < aligned.confidence
    assert counter.layer_result(Layer.FINAL).detail["concerns"]


# ─── Profile statt hartcodierter Schwellen ───────────────────────────────────

def test_conservative_rejects_what_aggressive_accepts():
    candidate = row(score=80.0)
    strict = evaluate(candidate, CONSERVATIVE, ev_estimate=0.5)
    loose = evaluate(candidate, AGGRESSIVE, ev_estimate=0.5)
    assert not strict.is_tradeable
    assert strict.rejected_at is Layer.TECHNICAL_SIGNAL
    assert loose.is_tradeable


def test_watch_is_a_rejection_and_never_becomes_a_trade():
    d = evaluate(row(score=80.0), CONSERVATIVE, ev_estimate=0.5)
    assert d.verdict == "WATCH"
    assert not d.is_tradeable
    assert d.confidence == 0.0
    assert tradeable([d]) == []


# ─── Begründungen ────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "candidate,ev,multiplier",
    [
        (row(score=40.0), 0.5, 1.0),
        (row(stop=104.0), 0.5, 1.0),
        (row(), None, 1.0),
        (row(), -1.0, 1.0),
        (row(), 0.5, 0.0),
        (row(rr_ratio=5.0), 0.5, 1.0),
        (row(target=104.8, rr_ratio=1.2), 0.5, 1.0),
    ],
)
def test_every_rejection_carries_a_reason(candidate, ev, multiplier):
    d = evaluate(candidate, BALANCED, ev_estimate=ev, regime_multiplier=multiplier)
    assert not d.is_tradeable
    assert d.rejected_at is not None
    assert d.layers[-1].reason.strip()
    assert d.reasoning.strip()


def test_explain_lists_every_checked_layer():
    text = explain(evaluate(row(), BALANCED, ev_estimate=0.5))
    for layer in Layer:
        assert layer.value in text


def test_explain_names_the_rejecting_layer_and_what_was_skipped():
    d = evaluate(row(score=40.0), BALANCED, ev_estimate=0.5)
    text = explain(d)
    assert "Abbruch in Schicht TECHNICAL_SIGNAL" in text
    assert "EXPECTED_VALUE" in text  # als "nicht mehr geprüft" ausgewiesen


# ─── Stapelverarbeitung ──────────────────────────────────────────────────────

def frame(rows: list[pd.Series]) -> pd.DataFrame:
    return pd.DataFrame([r.to_dict() for r in rows])


def test_batch_of_bad_candidates_yields_no_tradeable():
    """
    Der Test, um den es in diesem Modul geht: nur schlechte Kandidaten ergeben
    null Trades. Kein Ausweichen auf den besten Verfügbaren, keine Exception.
    """
    candidates = frame([
        row(symbol="AAPL", score=30.0),
        row(symbol="MSFT", score=45.0),
        row(symbol="NVDA", score=20.0),
    ])
    decisions = decide_batch(candidates, BALANCED, ev_estimates={"trend_pullback_long": 0.5})
    assert tradeable(decisions) == []
    assert all(d.rejected_at is not None for d in decisions)


def test_batch_returns_the_full_audit_trail_not_just_the_winners():
    candidates = frame([row(symbol="AAPL"), row(symbol="MSFT", score=30.0)])
    decisions = decide_batch(
        candidates, BALANCED, ev_estimates={"trend_pullback_long": 0.5}
    )
    assert len(decisions) == 2
    assert len(tradeable(decisions)) == 1


def test_batch_without_expected_values_trades_nothing():
    """
    Ohne Trade-Historie gibt es keinen belegten Erwartungswert — und damit
    keinen Trade. Der Zustand eines frisch gestarteten Systems ist Stillstand,
    nicht ein geschätzter Erwartungswert.
    """
    candidates = frame([row(symbol="AAPL"), row(symbol="MSFT")])
    decisions = decide_batch(candidates, BALANCED, ev_estimates=None)
    assert tradeable(decisions) == []
    assert all(d.rejected_at is Layer.EXPECTED_VALUE for d in decisions)


def test_batch_takes_expected_values_per_setup():
    candidates = frame([row(symbol="AAPL"), row(symbol="MSFT")])
    decisions = decide_batch(
        candidates, BALANCED, ev_estimates={"trend_pullback_long": 0.6}
    )
    assert len(tradeable(decisions)) == 2


def test_batch_derives_the_regime_multiplier_from_the_row():
    candidates = frame([row(symbol="AAPL", regime="UNCERTAIN")])
    decisions = decide_batch(
        candidates, BALANCED, ev_estimates={"trend_pullback_long": 0.6}
    )
    assert decisions[0].rejected_at is Layer.REGIME


def test_batch_on_an_empty_frame_returns_an_empty_list():
    assert decide_batch(pd.DataFrame(), BALANCED) == []


def test_module_exposes_no_forced_trade_machinery():
    """
    Regressionsschutz gegen AUDIT §2.1: kein `run_forced_trade`, kein
    "bester Verfügbarer", keine Mindestanzahl.
    """
    forbidden = ("force", "fallback", "best_available", "guarantee", "min_trades")
    names = [n for n in dir(decision_module) if not n.startswith("__")]
    offenders = [n for n in names if any(f in n.lower() for f in forbidden)]
    assert offenders == []
