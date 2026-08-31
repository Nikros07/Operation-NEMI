"""
NEMI command line.

    python -m nemi.cli ingest [--symbols SPY,AAPL] [--timeframes 1d,1h] [--backfill 800]
    python -m nemi.cli status
    python -m nemi.cli bars SPY --timeframe 1d --limit 20
    python -m nemi.cli scan
    python -m nemi.cli backtest [--profiles balanced] [--start 2019-01-01]

Deliberately thin: the CLI parses arguments and prints, and holds no logic of
its own. Everything it calls is importable and testable without it.
"""
from __future__ import annotations

import argparse
import asyncio
import sys

import pandas as pd

from nemi.config import SETTINGS, Timeframe
from nemi.data.store import BarStore
from nemi.data.yahoo import ingest_universe


def _parse_timeframes(raw: str) -> list[Timeframe]:
    out = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(Timeframe(part))
        except ValueError:
            valid = ", ".join(t.value for t in Timeframe)
            raise SystemExit(f"unknown timeframe {part!r} — valid: {valid}")
    return out


def cmd_ingest(args: argparse.Namespace) -> int:
    store = BarStore(SETTINGS.db_path)
    symbols = (
        tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip())
        if args.symbols else SETTINGS.universe + (SETTINGS.benchmark,)
    )
    symbols = tuple(dict.fromkeys(symbols))  # de-dup, preserve order
    timeframes = _parse_timeframes(args.timeframes)

    print(f"Ingesting {len(symbols)} symbols x {len(timeframes)} timeframes...")
    results = asyncio.run(
        ingest_universe(
            store, symbols, timeframes, SETTINGS.data_quality,
            concurrency=args.concurrency, backfill_days=args.backfill,
        )
    )

    ok = sum(1 for r in results if r.ok)
    tradeable = sum(1 for r in results if r.tradeable)
    written = sum(r.rows_written for r in results)

    for r in results:
        if not r.ok or not r.tradeable:
            print(f"  {r}")

    print(
        f"\n{ok}/{len(results)} fetched, {tradeable}/{len(results)} tradeable, "
        f"{written:,} bars written"
    )
    print(f"Archive: {store.stats()}")
    # A failed fetch is a real condition the caller should be able to detect.
    return 0 if ok == len(results) else 1


def cmd_status(args: argparse.Namespace) -> int:
    store = BarStore(SETTINGS.db_path)
    stats = store.stats()
    print(f"Database: {SETTINGS.db_path}")
    print(f"Total bars: {stats['total_bars']:,}")
    print(f"Corporate actions: {stats['corporate_actions']:,}")
    for tf, d in sorted(stats["by_timeframe"].items()):
        print(f"  {tf:>4}: {d['bars']:>8,} bars across {d['symbols']} symbols")

    if not stats["total_bars"]:
        print("\nArchive empty — run: python -m nemi.cli ingest")
        return 0

    print("\nPer-symbol coverage (1d):")
    for sym in store.symbols(Timeframe.D1):
        cov = store.coverage(sym, Timeframe.D1)
        last = store.last_ingest(sym, Timeframe.D1)
        flag = ""
        if last is not None and last["tradeable"] == 0:
            flag = f"  [NOT TRADEABLE: {last['reason']}]"
        print(
            f"  {sym:<8} {cov.bar_count:>6} bars  "
            f"{cov.first_ts:%Y-%m-%d} -> {cov.last_ts:%Y-%m-%d}{flag}"
        )
    return 0


def cmd_bars(args: argparse.Namespace) -> int:
    store = BarStore(SETTINGS.db_path)
    tf = _parse_timeframes(args.timeframe)[0]
    as_of = pd.Timestamp(args.as_of, tz="UTC") if args.as_of else None

    df = store.load_bars(
        args.symbol.upper(), tf, limit=args.limit, as_of=as_of, adjust=args.adjust
    )
    if df.empty:
        print(f"No bars for {args.symbol.upper()}/{tf.value}")
        return 1
    print(df.round(4).to_string())
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    from nemi.backtest import engine as bt_engine
    from nemi.backtest import metrics as bt_metrics
    from nemi.config import PROFILES

    store = BarStore(SETTINGS.db_path)
    tf = _parse_timeframes(args.timeframe)[0]
    symbols = (
        tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip())
        if args.symbols else SETTINGS.universe
    )
    start = pd.Timestamp(args.start, tz="UTC") if args.start else None
    end = pd.Timestamp(args.end, tz="UTC") if args.end else None

    names = (
        [p.strip() for p in args.profiles.split(",") if p.strip()]
        if args.profiles else list(PROFILES.keys())
    )
    unknown = [n for n in names if n not in PROFILES]
    if unknown:
        raise SystemExit(
            f"unknown profile(s) {', '.join(unknown)} — valid: {', '.join(PROFILES)}"
        )

    reports = {}
    for name in names:
        cfg = bt_engine.BacktestConfig(
            profile=PROFILES[name], timeframe=tf, symbols=symbols,
            start=start, end=end, benchmark_symbol=SETTINGS.benchmark,
        )
        result = bt_engine.run(store, cfg)
        print(f"\n=== {name} ===")
        print(result.summary())
        reports[name] = bt_metrics.compute(
            result.trades, result.equity, result.benchmark_equity, tf
        )

    if len(reports) > 1:
        print()
        print(bt_metrics.scorecard(reports))
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    from nemi.engine.scanner import ScanConfig, scan

    store = BarStore(SETTINGS.db_path)
    tf = _parse_timeframes(args.timeframe)[0]
    cfg = ScanConfig(timeframe=tf, min_score=args.min_score)
    as_of = pd.Timestamp(args.as_of, tz="UTC") if args.as_of else None

    candidates, report = scan(store, SETTINGS, cfg, as_of=as_of, history=args.history)
    print(report.summary())

    if candidates.empty:
        # The expected outcome most of the time, and not a failure.
        print("\nNO TRADE — no candidate met the criteria.")
        return 0

    cols = ["symbol", "ts", "setup", "direction", "entry", "stop", "target",
            "rr_ratio", "score", "band", "regime"]
    view = candidates[cols].head(args.limit).copy()
    view["ts"] = pd.to_datetime(view["ts"]).dt.strftime("%Y-%m-%d")
    view["direction"] = view["direction"].map({1: "LONG", -1: "SHORT"})
    for c in ("entry", "stop", "target", "rr_ratio", "score"):
        view[c] = view[c].astype(float).round(2)

    print(f"\nTop {len(view)} of {len(candidates)} candidates:")
    print(view.to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nemi", description="NEMI research system")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="fetch and archive market data")
    p_ing.add_argument("--symbols", help="comma-separated; default is the configured universe")
    p_ing.add_argument("--timeframes", default="1d,1h")
    p_ing.add_argument("--backfill", type=int, default=None,
                       help="days of history on a cold start; default is provider maximum")
    p_ing.add_argument("--concurrency", type=int, default=4)
    p_ing.set_defaults(func=cmd_ingest)

    p_st = sub.add_parser("status", help="show archive coverage")
    p_st.set_defaults(func=cmd_status)

    p_bar = sub.add_parser("bars", help="print stored bars")
    p_bar.add_argument("symbol")
    p_bar.add_argument("--timeframe", default="1d")
    p_bar.add_argument("--limit", type=int, default=20)
    p_bar.add_argument("--as-of", dest="as_of", default=None,
                       help="no-look-ahead cutoff, e.g. 2026-06-01")
    p_bar.add_argument("--adjust", default="split",
                       choices=("raw", "split", "total_return"))
    p_bar.set_defaults(func=cmd_bars)

    p_scan = sub.add_parser("scan", help="rank current trade candidates")
    p_scan.add_argument("--timeframe", default="1d")
    p_scan.add_argument("--min-score", dest="min_score", type=float, default=50.0)
    p_scan.add_argument("--limit", type=int, default=20)
    p_scan.add_argument("--as-of", dest="as_of", default=None,
                        help="no-look-ahead cutoff, e.g. 2026-06-01")
    p_scan.add_argument("--history", action="store_true",
                        help="every historical occurrence, not just the latest bar")
    p_scan.set_defaults(func=cmd_scan)

    p_bt = sub.add_parser("backtest", help="run the event-driven backtester over the archive")
    p_bt.add_argument("--symbols", help="comma-separated; default is the configured universe")
    p_bt.add_argument("--timeframe", default="1d")
    p_bt.add_argument("--profiles", default=None,
                      help="comma-separated (conservative,balanced,aggressive); default all")
    p_bt.add_argument("--start", default=None, help="e.g. 2019-01-01")
    p_bt.add_argument("--end", default=None, help="e.g. 2026-08-27")
    p_bt.set_defaults(func=cmd_backtest)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
