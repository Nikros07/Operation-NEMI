"""
Job-Konfiguration.

Der Job selbst wird nicht end-to-end getestet — er ruft Yahoo auf, und ein Test
der vom Netz abhaengt waere unzuverlaessig. Getestet wird die Konfiguration
drumherum, weil ein stiller Fehlgriff dort dazu fuehrt, dass in Produktion
monatelang der falsche Timeframe gesammelt wird.
"""
from __future__ import annotations

import importlib

import pytest

from nemi.config import Timeframe
from nemi.jobs import _timeframes_from_env


def test_default_timeframes(monkeypatch):
    monkeypatch.delenv("NEMI_TIMEFRAMES", raising=False)
    assert _timeframes_from_env() == [
        Timeframe.D1, Timeframe.H1, Timeframe.M15, Timeframe.M5
    ]


def test_timeframes_from_env(monkeypatch):
    monkeypatch.setenv("NEMI_TIMEFRAMES", "1d,1h")
    assert _timeframes_from_env() == [Timeframe.D1, Timeframe.H1]


def test_unknown_timeframe_is_skipped_not_fatal(monkeypatch):
    """
    Ein Tippfehler in einer Environment-Variable darf den Job nicht killen —
    sonst sammelt NEMI gar nichts, statt das zu sammeln, was gueltig war.
    """
    monkeypatch.setenv("NEMI_TIMEFRAMES", "1d,bogus,1h")
    assert _timeframes_from_env() == [Timeframe.D1, Timeframe.H1]


def test_empty_env_falls_back_to_daily(monkeypatch):
    """Leere Konfiguration darf nie 'sammle nichts' bedeuten."""
    monkeypatch.setenv("NEMI_TIMEFRAMES", "")
    assert _timeframes_from_env() == [Timeframe.D1]


def test_db_path_is_env_configurable(monkeypatch, tmp_path):
    """
    Auf Railway liegt die Datenbank auf einem gemounteten Volume, nicht im
    Repo. Ist der Pfad nicht ueberschreibbar, ist das Archiv nach jedem
    Redeploy leer.
    """
    import nemi.config as config

    target = tmp_path / "custom.db"
    monkeypatch.setenv("NEMI_DB_PATH", str(target))
    reloaded = importlib.reload(config)
    try:
        assert reloaded.DB_PATH == target
    finally:
        monkeypatch.delenv("NEMI_DB_PATH", raising=False)
        importlib.reload(config)


def test_universe_has_no_duplicates():
    """
    Ein doppeltes Symbol waere doppelte Arbeit pro Lauf und wuerde im
    Portfolio-Layer als zwei unabhaengige Positionen zaehlen.
    """
    from nemi.config import CRYPTO_UNIVERSE, DEFAULT_UNIVERSE

    assert len(DEFAULT_UNIVERSE) == len(set(DEFAULT_UNIVERSE))
    assert not set(DEFAULT_UNIVERSE) & set(CRYPTO_UNIVERSE)


def test_benchmark_is_in_universe():
    """Der Benchmark muss mitgesammelt werden, sonst fehlt jedem Backtest
    die Vergleichsbasis (§5)."""
    from nemi.config import SETTINGS

    assert SETTINGS.benchmark in SETTINGS.universe
