"""
Fetch-Fenster-Planung.

Hier wird kein Netz angefasst — getestet wird die Arithmetik, die entscheidet,
welche Spanne angefordert wird. Fehler darin sind besonders tückisch: sie
werfen nichts, sie führen nur dazu, dass Daten fehlen, und das fällt erst
Monate später im Backtest auf.
"""
from __future__ import annotations

import pandas as pd
import pytest

from nemi.config import Timeframe
from nemi.data.yahoo import plan_window

NOW = pd.Timestamp("2026-08-29 12:00", tz="UTC")


def test_cold_start_uses_backfill():
    start, end = plan_window(None, Timeframe.D1, NOW, backfill_days=1000)
    assert start == NOW - pd.Timedelta(days=1000)
    assert end > NOW


def test_cold_start_respects_provider_limit():
    """5m gibt es nur 60 Tage zurück — mehr anzufordern liefert leere Frames."""
    start, _ = plan_window(None, Timeframe.M5, NOW, backfill_days=3000)
    assert start >= NOW - pd.Timedelta(days=60)


def test_incremental_overlaps_last_bar():
    """
    Zwei Intervalle Überlappung: der zuletzt gespeicherte Bar war womöglich
    noch nicht geschlossen und wird dadurch korrigiert.
    """
    last = NOW - pd.Timedelta(days=3)
    start, _ = plan_window(last, Timeframe.D1, NOW)
    assert start == last - pd.Timedelta(seconds=2 * Timeframe.D1.seconds)


def test_backfill_extends_backwards_over_existing_archive():
    """
    Regression: Ein Archiv, das mit kurzem Backfill angelegt wurde, blieb für
    immer kurz — inkrementelle Läufe verschieben nur die Vorderkante. Im
    Universum standen dadurch 550 Bars neben 2.066 Bars, was jeden Backtest
    darüber still verzerrt.
    """
    first = NOW - pd.Timedelta(days=800)
    last = NOW - pd.Timedelta(days=1)

    start, _ = plan_window(
        last, Timeframe.D1, NOW, backfill_days=3000, coverage_first_ts=first
    )
    assert start <= NOW - pd.Timedelta(days=3000)


def test_backfill_does_not_refetch_when_archive_reaches_further_back():
    """Deckt das Archiv die Spanne schon ab, bleibt es beim schmalen Fenster."""
    first = NOW - pd.Timedelta(days=3000)
    last = NOW - pd.Timedelta(days=1)

    start, _ = plan_window(
        last, Timeframe.D1, NOW, backfill_days=800, coverage_first_ts=first
    )
    assert start > NOW - pd.Timedelta(days=10)


def test_no_backfill_keeps_incremental_window():
    first = NOW - pd.Timedelta(days=800)
    last = NOW - pd.Timedelta(days=1)
    start, _ = plan_window(last, Timeframe.D1, NOW, coverage_first_ts=first)
    assert start > NOW - pd.Timedelta(days=10)


def test_end_includes_forming_bar():
    """
    Das Ende reicht ein Intervall in die Zukunft, damit der aktuell laufende
    Bar mitkommt. Er wird als provisorisch gespeichert und ist für
    Entscheidungen unsichtbar, bis er schließt.
    """
    _, end = plan_window(None, Timeframe.H1, NOW, backfill_days=10)
    assert end > NOW


@pytest.mark.parametrize("tf", list(Timeframe))
def test_window_is_always_ordered(tf):
    window = plan_window(None, tf, NOW, backfill_days=5000)
    assert window is not None
    start, end = window
    assert start < end
