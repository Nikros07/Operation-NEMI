"""
NEMI Web-Service.

Struktur bewusst nah an Apex Capital, weil dieses Muster auf Railway
nachweislich läuft: FastAPI mit `lifespan`, `/health` für den Railway-Health-
check, WebSocket mit Heartbeat und Aufräumen toter Sockets, APScheduler im
selben Prozess, und träge Importe damit der Start schnell und der Speicher
klein bleibt.

Der letzte Punkt ist auf dem 5-€-Plan kein Detail: pandas und yfinance beim
Import zu ziehen kostet dreistellige Megabyte, und Railway rechnet Speicher
dauerhaft ab. Deshalb landen die schweren Importe in den Funktionen, nicht im
Modulkopf.

Was dieser Dienst NICHT tut: handeln. Kein Endpunkt eröffnet, schließt oder
verwaltet eine Position, und der Scheduler ruft nichts dergleichen auf. Apex
hatte an dieser Stelle `execute_buy` samt vier Pfaden, die einen Trade
erzwangen. Solange kein Backtest positive Erwartung belegt, zeigt NEMI nur an,
was es sähe.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from nemi import __version__
from nemi.config import SETTINGS

logging.basicConfig(
    level=os.getenv("NEMI_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("nemi.web")

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Railway setzt RAILWAY_GIT_COMMIT_SHA beim Deploy. Die angezeigte Version
# identifiziert damit eindeutig den laufenden Commit — nützlich, wenn man wissen
# muss, ob ein Fix wirklich draußen ist.
_SHA = os.getenv("RAILWAY_GIT_COMMIT_SHA", "")[:7]
APP_VERSION = f"{__version__}+{_SHA}" if _SHA else f"{__version__}-dev"


class ConnectionManager:
    def __init__(self) -> None:
        self._connections: List[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self._connections:
            self._connections.remove(ws)

    async def broadcast(self, message: dict) -> None:
        if not self._connections:
            return
        text = json.dumps(message, default=str)
        dead = []
        for ws in self._connections:
            try:
                await ws.send_text(text)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


ws_manager = ConnectionManager()


async def broadcast(msg: dict) -> None:
    await ws_manager.broadcast(msg)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from nemi.data.store import BarStore
    from nemi.service.scheduler import setup_scheduler

    # Legt Schema und Verzeichnis an, falls das Volume frisch gemountet ist.
    store = BarStore(SETTINGS.db_path)
    stats = store.stats()

    log.info("=" * 60)
    log.info("  NEMI %s — Datensammler und Research-Scanner", APP_VERSION)
    log.info("  Archiv: %s", SETTINGS.db_path)
    log.info("  Bars: %d | Corporate Actions: %d",
             stats["total_bars"], stats["corporate_actions"])
    log.info("  Universum: %d Symbole | Benchmark: %s",
             len(SETTINGS.universe), SETTINGS.benchmark)
    log.info("  Modus: PAPER / BEOBACHTUNG — es wird nicht gehandelt")
    log.info("=" * 60)

    try:
        setup_scheduler(broadcast)
    except Exception as exc:  # noqa: BLE001 — Dienst soll auch ohne Scheduler antworten
        log.exception("Scheduler-Start fehlgeschlagen: %s", exc)

    if stats["total_bars"] == 0:
        # Frisches Volume. Ohne Erstbefüllung stünde das Dashboard bis zum
        # ersten geplanten Lauf leer da, und das sähe nach einem Defekt aus,
        # obwohl nur noch keine Daten da sind. Deshalb wird hier einmalig
        # angestoßen — im Hintergrund, damit der Healthcheck sofort antwortet
        # und Railway den Deploy nicht als fehlgeschlagen wertet.
        log.warning(
            "Archiv leer — starte Erstbefüllung. Läuft kein Volume auf /data, "
            "ist die Datenbank nach jedem Redeploy wieder weg."
        )
        if os.getenv("NEMI_BOOTSTRAP", "1") == "1":
            asyncio.create_task(_bootstrap_archive())
    elif os.getenv("NEMI_SCAN_ON_BOOT", "1") == "1":
        asyncio.create_task(_boot_scan())

    yield

    from nemi.service.scheduler import get_scheduler
    sched = get_scheduler()
    if sched and sched.running:
        sched.shutdown(wait=False)
    log.info("NEMI beendet.")


async def _bootstrap_archive() -> None:
    """
    Erstbefüllung eines leeren Archivs.

    Läuft nur, wenn wirklich null Bars vorliegen — bei jedem weiteren Start
    übernimmt der normale inkrementelle Lauf. Die Historie wird bewusst über
    `NEMI_BACKFILL_DAYS` gesteuert und nicht fest verdrahtet: mehr Historie
    kostet Volume, und wie viel sinnvoll ist, hängt am Plan.
    """
    from nemi.config import Timeframe
    from nemi.service.scheduler import run_ingest, run_scan

    await asyncio.sleep(5)  # Healthcheck zuerst bedienen
    days = int(os.getenv("NEMI_BACKFILL_DAYS", "1500"))
    raw = os.getenv("NEMI_TIMEFRAMES", "1d,1h,15m,5m")
    timeframes = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            try:
                timeframes.append(Timeframe(part))
            except ValueError:
                log.warning("unbekannter Timeframe %r übersprungen", part)

    log.info("Erstbefüllung: %d Tage Historie, Timeframes %s",
             days, ",".join(t.value for t in timeframes))
    os.environ.setdefault("NEMI_BACKFILL_DAYS", str(days))
    try:
        await run_ingest(timeframes or [Timeframe.D1], "bootstrap")
        await run_scan()
        log.info("Erstbefüllung abgeschlossen.")
    except Exception as exc:  # noqa: BLE001
        log.exception("Erstbefüllung fehlgeschlagen: %s", exc)


async def _boot_scan() -> None:
    """
    Kurz nach dem Start einmal scannen, damit das Dashboard nicht bis zum
    ersten Cron-Lauf leer bleibt. Kein Ingest — nur bewerten, was da ist.
    """
    await asyncio.sleep(20)
    try:
        from nemi.service.scheduler import run_scan
        await run_scan()
    except Exception as exc:  # noqa: BLE001
        log.warning("Boot-Scan fehlgeschlagen: %s", exc)


app = FastAPI(title="NEMI", version=APP_VERSION, lifespan=lifespan)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ─── Health ──────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Railway-Healthcheck. Muss billig sein und darf nie blockieren."""
    from nemi.service.scheduler import STATE

    return JSONResponse({
        "status": "ok",
        "version": APP_VERSION,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "last_ingest": STATE.get("last_ingest"),
        "last_scan": STATE.get("last_scan"),
        "running": STATE.get("running"),
    })


# ─── API ─────────────────────────────────────────────────────────────────────

@app.get("/api/status")
async def api_status():
    from nemi.data.store import BarStore
    from nemi.service.scheduler import STATE, next_runs

    store = BarStore(SETTINGS.db_path)
    return {
        "version": APP_VERSION,
        "mode": "paper_observation",
        "trading_enabled": False,
        "archive": store.stats(),
        "universe": len(SETTINGS.universe),
        "benchmark": SETTINGS.benchmark,
        "db_path": str(SETTINGS.db_path),
        "state": STATE,
        "next_runs": next_runs(),
    }


@app.get("/api/candidates")
async def api_candidates():
    from nemi.service.scheduler import STATE

    return {
        "candidates": STATE.get("candidates", []),
        "summary": STATE.get("scan_summary"),
        "last_scan": STATE.get("last_scan"),
        "note": (
            "Unvalidierte Setups. Kein Backtest liegt vor — dies ist "
            "Beobachtung, kein Handelssignal."
        ),
    }


@app.get("/api/coverage")
async def api_coverage(timeframe: str = "1d"):
    from nemi.config import Timeframe
    from nemi.data.store import BarStore

    try:
        tf = Timeframe(timeframe)
    except ValueError:
        raise HTTPException(400, f"unbekannter Timeframe: {timeframe}")

    store = BarStore(SETTINGS.db_path)
    rows = []
    for sym in store.symbols(tf):
        cov = store.coverage(sym, tf)
        last = store.last_ingest(sym, tf)
        rows.append({
            "symbol": sym,
            "bars": cov.bar_count,
            "first": cov.first_ts.strftime("%Y-%m-%d") if cov.first_ts else None,
            "last": cov.last_ts.strftime("%Y-%m-%d") if cov.last_ts else None,
            "tradeable": bool(last["tradeable"]) if last is not None else None,
            "reason": last["reason"] if last is not None else None,
        })
    return {"timeframe": tf.value, "symbols": rows}


@app.post("/api/scan")
async def api_scan():
    """Scan von Hand anstoßen. Führt nichts aus, bewertet nur."""
    from nemi.service.scheduler import run_scan

    asyncio.create_task(run_scan())
    return {"status": "gestartet"}


@app.post("/api/ingest")
async def api_ingest(timeframes: str = "1d"):
    from nemi.config import Timeframe
    from nemi.service.scheduler import run_ingest

    try:
        tfs = [Timeframe(t.strip()) for t in timeframes.split(",") if t.strip()]
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    asyncio.create_task(run_ingest(tfs, "manual"))
    return {"status": "gestartet", "timeframes": [t.value for t in tfs]}


# ─── WebSocket ───────────────────────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    from nemi.service.scheduler import STATE

    await ws_manager.connect(ws)
    try:
        await ws.send_json({"type": "snapshot", "state": STATE})
        while True:
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=30.0)
                if json.loads(raw).get("type") == "ping":
                    await ws.send_json({"type": "pong"})
            except asyncio.TimeoutError:
                # Heartbeat hält Proxies davon ab, die Verbindung zu kappen.
                try:
                    await ws.send_json({"type": "heartbeat"})
                except Exception:  # noqa: BLE001
                    break
            except json.JSONDecodeError:
                continue
    except WebSocketDisconnect:
        pass
    finally:
        ws_manager.disconnect(ws)


# ─── Dashboard ───────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    index = STATIC_DIR / "index.html"
    if not index.is_file():
        return JSONResponse({"status": "ok", "version": APP_VERSION,
                             "note": "Kein Dashboard installiert"})
    return FileResponse(str(index))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "nemi.service.app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
