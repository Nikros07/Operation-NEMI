"""
Ingest-Job des Dauerbetriebs (nemi/service/scheduler.py).

Kein Netzzugriff im Test: `ingest_universe` wird ersetzt, geprüft wird nur,
wie `run_ingest` es aufruft.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

import nemi.data.yahoo as yahoo_mod
import nemi.service.scheduler as scheduler_mod
from nemi.config import SETTINGS, Timeframe


def _patch_settings(monkeypatch, tmp_path, db_name: str) -> None:
    monkeypatch.setattr(
        scheduler_mod, "SETTINGS",
        replace(SETTINGS, db_path=tmp_path / db_name, universe=("AAA",), benchmark="AAA"),
    )


def test_run_ingest_forwards_backfill_days_from_env(monkeypatch, tmp_path):
    """
    Regression: `NEMI_BACKFILL_DAYS` wird bei der Erstbefüllung gelesen und
    geloggt (service/app.py: `_bootstrap_archive`), aber `run_ingest` reichte
    es nie an `ingest_universe` durch — anders als der CLI-Pfad in jobs.py,
    der dieselbe Variable korrekt weitergibt. Das Ergebnis: der Operator
    setzt die Variable, aber der automatische Erstlauf ignoriert sie und
    lädt stattdessen `plan_window`s festes 10-Jahres-Fenster.
    """
    captured: dict = {}

    async def fake_ingest_universe(store, symbols, timeframes, quality,
                                    concurrency=4, backfill_days=None, **kw):
        captured["backfill_days"] = backfill_days
        return []

    monkeypatch.setattr(yahoo_mod, "ingest_universe", fake_ingest_universe)
    _patch_settings(monkeypatch, tmp_path, "sched1.db")
    monkeypatch.setenv("NEMI_BACKFILL_DAYS", "90")

    asyncio.run(scheduler_mod.run_ingest([Timeframe.D1], "test"))

    assert captured["backfill_days"] == 90


def test_run_ingest_leaves_backfill_days_unset_without_env(monkeypatch, tmp_path):
    """Ohne die Variable muss weiterhin das Standardfenster gelten (None)."""
    captured: dict = {}

    async def fake_ingest_universe(store, symbols, timeframes, quality,
                                    concurrency=4, backfill_days=None, **kw):
        captured["backfill_days"] = backfill_days
        return []

    monkeypatch.setattr(yahoo_mod, "ingest_universe", fake_ingest_universe)
    _patch_settings(monkeypatch, tmp_path, "sched2.db")
    monkeypatch.delenv("NEMI_BACKFILL_DAYS", raising=False)

    asyncio.run(scheduler_mod.run_ingest([Timeframe.D1], "test"))

    assert captured["backfill_days"] is None
