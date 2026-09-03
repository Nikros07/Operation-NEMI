"""
Geplante Jobs für den Dauerbetrieb (Briefing §10).

Aufbau übernommen von Apex Capital: APScheduler im selben Prozess wie die
FastAPI-App, Zeitzone explizit gesetzt, `misfire_grace_time` gegen verpasste
Läufe nach einem Redeploy. Das Muster läuft auf Railway nachweislich stabil.

Was NICHT übernommen wurde, ist der Inhalt der Jobs. Apex hatte vier Pfade, die
am Ende jedes Scans einen Trade erzwangen (`run_forced_trade`), inklusive eines
Bypasses, der das LLM übersprang und ein `fake_result` mit `verdict: INVEST`
direkt an `execute_buy` gab. Hier führt kein Job irgendetwas aus: es wird
geholt, bewertet und protokolliert. Mehr gibt es nicht, solange kein Backtest
positive Erwartung belegt.
"""
from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from nemi.config import SETTINGS, Timeframe

log = logging.getLogger("nemi.scheduler")

# Zeitzone bewusst explizit: Container laufen UTC, und ein Cron-Ausdruck ohne
# gesetzte Zeitzone bedeutet auf dem Laptop etwas anderes als in Produktion.
SCHEDULER_TZ = "UTC"

_scheduler: Optional[AsyncIOScheduler] = None
_broadcast: Optional[Callable[[dict], Awaitable[None]]] = None

# Letzter Zustand, damit Dashboard und /api/status etwas zu zeigen haben,
# ohne bei jedem Aufruf neu zu rechnen.
STATE: dict[str, Any] = {
    "last_ingest": None,
    "last_ingest_ok": None,
    "last_ingest_written": 0,
    "last_ingest_seconds": None,
    "last_scan": None,
    "candidates": [],
    "scan_summary": None,
    "errors": [],
    "running": None,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


async def _emit(event: str, payload: dict) -> None:
    if _broadcast is None:
        return
    try:
        await _broadcast({"type": event, "ts": _now(), **payload})
    except Exception:  # noqa: BLE001 — ein toter Socket darf keinen Job kippen
        pass


def _timeframes(var: str, default: str) -> list[Timeframe]:
    out = []
    for part in os.getenv(var, default).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(Timeframe(part))
        except ValueError:
            log.warning("unbekannter Timeframe %r in %s ignoriert", part, var)
    return out


async def run_ingest(timeframes: list[Timeframe], label: str) -> int:
    """Einen Ingest-Durchlauf ausführen. Gibt die Zahl der Fehler zurück."""
    from nemi.data.store import BarStore
    from nemi.data.yahoo import ingest_universe

    if not timeframes:
        return 0

    STATE["running"] = f"ingest:{label}"
    await _emit("job_start", {"job": "ingest", "label": label})

    store = BarStore(SETTINGS.db_path)
    symbols = tuple(dict.fromkeys(SETTINGS.universe + (SETTINGS.benchmark,)))
    concurrency = int(os.getenv("NEMI_CONCURRENCY", "4"))
    backfill = os.getenv("NEMI_BACKFILL_DAYS")
    backfill_days = int(backfill) if backfill else None

    started = asyncio.get_running_loop().time()
    results = await ingest_universe(
        store, symbols, timeframes, SETTINGS.data_quality, concurrency=concurrency,
        backfill_days=backfill_days,
    )
    elapsed = asyncio.get_running_loop().time() - started

    failed = [r for r in results if not r.ok]
    written = sum(r.rows_written for r in results)

    STATE.update({
        "last_ingest": _now(),
        "last_ingest_ok": len(results) - len(failed),
        "last_ingest_total": len(results),
        "last_ingest_written": written,
        "last_ingest_seconds": round(elapsed, 1),
        "running": None,
    })
    if failed:
        STATE["errors"] = [
            f"{r.symbol}/{r.timeframe.value}: {r.reason}" for r in failed[:20]
        ]
    else:
        STATE["errors"] = []

    log.info(
        "[%s] Ingest fertig in %.1fs: %d/%d ok, %d Bars",
        label, elapsed, len(results) - len(failed), len(results), written,
    )
    await _emit("job_done", {
        "job": "ingest", "label": label,
        "ok": len(results) - len(failed), "total": len(results),
        "written": written, "seconds": round(elapsed, 1),
    })
    return len(failed)


async def run_scan() -> None:
    """
    Kandidaten bestimmen und protokollieren.

    Es wird nichts ausgeführt. Die Setups sind unvalidiert — das hier ist
    Beobachtung, kein Signal.
    """
    from nemi.data.store import BarStore
    from nemi.engine.scanner import ScanConfig, scan

    STATE["running"] = "scan"
    await _emit("job_start", {"job": "scan"})

    store = BarStore(SETTINGS.db_path)
    loop = asyncio.get_running_loop()

    def _work():
        return scan(store, SETTINGS, ScanConfig())

    try:
        # Der Scan ist CPU-gebunden und synchron; im Executor blockiert er den
        # Event-Loop nicht, sodass Dashboard und Healthcheck erreichbar bleiben.
        candidates, report = await loop.run_in_executor(None, _work)
    except Exception as exc:  # noqa: BLE001
        log.exception("Scan fehlgeschlagen: %s", exc)
        STATE.update({"running": None, "scan_summary": f"Fehler: {exc}"})
        await _emit("job_error", {"job": "scan", "error": str(exc)})
        return

    rows = []
    if not candidates.empty:
        for _, r in candidates.head(25).iterrows():
            rows.append({
                "symbol": r["symbol"],
                "ts": str(r["ts"])[:10],
                "setup": r["setup"],
                "direction": "LONG" if r["direction"] > 0 else "SHORT",
                "entry": round(float(r["entry"]), 2),
                "stop": round(float(r["stop"]), 2),
                "target": round(float(r["target"]), 2),
                "rr_ratio": round(float(r["rr_ratio"]), 2),
                "score": round(float(r["score"]), 1),
                "band": r["band"],
                "regime": r["regime"],
            })

    STATE.update({
        "last_scan": _now(),
        "candidates": rows,
        "scan_summary": report.summary(),
        "running": None,
    })

    log.info("Scan: %s", report.summary())
    if not rows:
        log.info("  NO TRADE — kein Kandidat erfüllt die Kriterien.")

    await _emit("scan_done", {
        "summary": report.summary(),
        "candidates": rows,
        "count": len(rows),
    })


# ─── Jobs ────────────────────────────────────────────────────────────────────

async def _job_intraday() -> None:
    """Intraday-Timeframes während der US-Session nachziehen."""
    await run_ingest(_timeframes("NEMI_INTRADAY_TIMEFRAMES", "1h,15m,5m"), "intraday")
    await run_scan()


async def _job_daily() -> None:
    """
    Nach US-Schluss: Tagesbar holen und vollständig neu bewerten.

    22:30 UTC liegt sicher nach dem Close — 20:00 UTC in der Sommerzeit,
    21:00 UTC im Winter.
    """
    await run_ingest(_timeframes("NEMI_TIMEFRAMES", "1d,1h,15m,5m"), "daily")
    await run_scan()


def setup_scheduler(broadcast: Callable[[dict], Awaitable[None]]) -> AsyncIOScheduler:
    global _scheduler, _broadcast
    _broadcast = broadcast

    _scheduler = AsyncIOScheduler(timezone=SCHEDULER_TZ)

    intraday_minutes = os.getenv("NEMI_INTRADAY_CRON", "*/30")

    # Während der US-Session (13:30-21:00 UTC) laufend nachziehen.
    _scheduler.add_job(
        _job_intraday,
        CronTrigger(minute=intraday_minutes, hour="13-21", day_of_week="mon-fri",
                    timezone=SCHEDULER_TZ),
        id="intraday", replace_existing=True, misfire_grace_time=300,
        max_instances=1, coalesce=True,
    )

    # Tagesabschluss.
    _scheduler.add_job(
        _job_daily,
        CronTrigger(hour=22, minute=30, day_of_week="mon-fri", timezone=SCHEDULER_TZ),
        id="daily", replace_existing=True, misfire_grace_time=1800,
        max_instances=1, coalesce=True,
    )

    _scheduler.start()
    log.info(
        "Scheduler gestartet (%s): intraday '%s' 13-21h Mo-Fr, daily 22:30",
        SCHEDULER_TZ, intraday_minutes,
    )
    return _scheduler


def get_scheduler() -> Optional[AsyncIOScheduler]:
    return _scheduler


def next_runs() -> list[dict]:
    if _scheduler is None:
        return []
    return [
        {
            "id": job.id,
            "next": job.next_run_time.isoformat(timespec="seconds")
            if job.next_run_time else None,
        }
        for job in _scheduler.get_jobs()
    ]
