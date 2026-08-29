"""
Geplante Jobs für den Produktivbetrieb.

Läuft als Railway-Cron-Service: Prozess startet, arbeitet einen Zyklus ab,
beendet sich. Kein Dauerbetrieb, weil dafür aktuell kein Grund besteht —

  * gehandelt wird noch nicht (kein validierter Backtest),
  * und ohne 1m-Daten ist nichts zeitkritisch: Yahoo liefert 5m/15m jeweils
    60 Tage und 1h sogar 730 Tage rückwirkend, es geht also nichts verloren,
    solange der Job gelegentlich läuft.

Nur 1m hätte ein 30-Tage-Fenster und würde echten Dauerbetrieb erzwingen.

Exit-Code ist bewusst aussagekräftig: 0 wenn alles geholt wurde, 1 wenn
mindestens ein Symbol fehlschlug. Railway zeigt fehlgeschlagene Cron-Läufe an,
und ein stiller Teilausfall wäre genau die Art von Fehler, die §47 verhindern
soll.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time

import pandas as pd

from nemi.config import SETTINGS, Timeframe
from nemi.data.store import BarStore
from nemi.data.yahoo import ingest_universe

log = logging.getLogger("nemi.jobs")


def _setup_logging() -> None:
    logging.basicConfig(
        level=os.getenv("NEMI_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        stream=sys.stdout,
    )


def _timeframes_from_env() -> list[Timeframe]:
    raw = os.getenv("NEMI_TIMEFRAMES", "1d,1h,15m,5m")
    out = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            try:
                out.append(Timeframe(part))
            except ValueError:
                log.warning("unbekannter Timeframe %r wird übersprungen", part)
    return out or [Timeframe.D1]


async def run_ingest_cycle() -> int:
    """
    Einen vollständigen Ingest-Zyklus ausführen. Gibt die Anzahl der
    fehlgeschlagenen (Symbol, Timeframe)-Paare zurück.
    """
    store = BarStore(SETTINGS.db_path)
    timeframes = _timeframes_from_env()
    symbols = tuple(dict.fromkeys(SETTINGS.universe + (SETTINGS.benchmark,)))

    # Bewusst niedrig: auf dem Railway-Starter ist Speicher die knappe Ressource,
    # und jeder parallele Request hält einen eigenen DataFrame im RAM.
    concurrency = int(os.getenv("NEMI_CONCURRENCY", "4"))
    backfill = os.getenv("NEMI_BACKFILL_DAYS")

    log.info(
        "Ingest startet: %d Symbole x %d Timeframes (%s), concurrency=%d, db=%s",
        len(symbols), len(timeframes),
        ",".join(t.value for t in timeframes), concurrency, SETTINGS.db_path,
    )

    started = time.monotonic()
    results = await ingest_universe(
        store, symbols, timeframes, SETTINGS.data_quality,
        concurrency=concurrency,
        backfill_days=int(backfill) if backfill else None,
    )
    elapsed = time.monotonic() - started

    failed = [r for r in results if not r.ok]
    not_tradeable = [r for r in results if r.ok and not r.tradeable]
    written = sum(r.rows_written for r in results)

    for r in failed:
        log.error("FEHLER %s/%s: %s", r.symbol, r.timeframe.value, r.reason)
    for r in not_tradeable:
        # Kein Fehler: die Daten kamen an, taugen aber nicht für Entscheidungen.
        log.info("nicht handelbar %s/%s: %s", r.symbol, r.timeframe.value, r.reason)

    stats = store.stats()
    log.info(
        "Ingest fertig in %.1fs: %d/%d ok, %d Bars geschrieben, "
        "Archiv %d Bars / %d Corporate Actions",
        elapsed, len(results) - len(failed), len(results), written,
        stats["total_bars"], stats["corporate_actions"],
    )
    for tf, d in sorted(stats["by_timeframe"].items()):
        log.info("  %-4s %8d Bars / %d Symbole", tf, d["bars"], d["symbols"])

    return len(failed)


def run_scan_preview() -> None:
    """
    Nach dem Ingest protokollieren, was der Scanner gerade sehen würde.

    Rein informativ. Es wird nichts ausgeführt und nichts gespeichert — die
    Setups sind unvalidiert, und diese Zeilen sind Beobachtung, kein Signal.
    """
    from nemi.engine.scanner import ScanConfig, scan

    store = BarStore(SETTINGS.db_path)
    try:
        candidates, report = scan(store, SETTINGS, ScanConfig())
    except Exception as exc:  # noqa: BLE001 — Vorschau darf den Job nie kippen
        log.warning("Scan-Vorschau fehlgeschlagen: %s", exc)
        return

    log.info("Scan-Vorschau: %s", report.summary())
    if candidates.empty:
        log.info("  NO TRADE — kein Kandidat erfüllt die Kriterien.")
        return

    for _, row in candidates.head(10).iterrows():
        side = "LONG " if row["direction"] > 0 else "SHORT"
        log.info(
            "  %-6s %s %-22s entry=%.2f stop=%.2f target=%.2f R:R=%.2f score=%.1f %s",
            row["symbol"], side, row["setup"], row["entry"], row["stop"],
            row["target"], row["rr_ratio"], row["score"], row["band"],
        )


def main() -> int:
    _setup_logging()
    log.info("NEMI Cron-Job gestartet (UTC %s)", pd.Timestamp.now(tz="UTC"))

    try:
        failures = asyncio.run(run_ingest_cycle())
    except Exception as exc:  # noqa: BLE001
        log.exception("Ingest-Zyklus abgebrochen: %s", exc)
        return 1

    if os.getenv("NEMI_SCAN_PREVIEW", "1") == "1":
        run_scan_preview()

    if failures:
        log.error("%d Fetch-Fehler — Exit-Code 1", failures)
        return 1

    log.info("Zyklus sauber abgeschlossen.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
