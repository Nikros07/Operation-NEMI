"""
Smoke test for `python -m nemi.cli backtest`.

The CLI is deliberately thin (see module docstring) and the backtest engine,
metrics and profile plumbing it wires together are each tested exhaustively
elsewhere. What is not covered anywhere else is the wiring itself: that the
subcommand parses its arguments, resolves the configured universe, drives
`backtest.engine.run` for each requested profile and prints a scorecard
without blowing up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nemi import cli
from nemi.config import Settings, Timeframe
from nemi.data.store import BarStore

FUTURE = pd.Timestamp("2032-01-01", tz="UTC")


def trending_series(n: int = 900, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    drift = np.concatenate([
        np.full(n // 3, 0.0020), np.full(n // 3, -0.0010),
        np.full(n - 2 * (n // 3), 0.0016),
    ])
    closes = 50 * np.exp(np.cumsum(rng.normal(0, 0.010, n) + drift))
    idx = pd.date_range("2019-01-01", periods=n, freq="1D", tz="UTC")
    band = closes * 0.004
    return pd.DataFrame(
        {"open": closes, "high": closes + band, "low": closes - band,
         "close": closes, "volume": np.full(n, 1e6)},
        index=idx,
    )


@pytest.fixture
def wired_settings(tmp_path, monkeypatch):
    store = BarStore(tmp_path / "cli_bt.db")
    for i, sym in enumerate(("AAA", "BBB")):
        store.upsert_bars(sym, Timeframe.D1, trending_series(seed=3 + i), now=FUTURE)
    store.upsert_bars("BENCH", Timeframe.D1, trending_series(seed=99), now=FUTURE)

    settings = Settings(universe=("AAA", "BBB"), benchmark="BENCH",
                        db_path=tmp_path / "cli_bt.db")
    monkeypatch.setattr(cli, "SETTINGS", settings)
    return settings


def test_backtest_runs_single_profile(wired_settings, capsys):
    rc = cli.main(["backtest", "--profiles", "balanced"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "=== balanced ===" in out


def test_backtest_default_profiles_print_scorecard(wired_settings, capsys):
    rc = cli.main(["backtest"])
    assert rc == 0
    out = capsys.readouterr().out
    for name in ("conservative", "balanced", "aggressive"):
        assert f"=== {name} ===" in out
    assert "Scorecard" in out


def test_backtest_rejects_unknown_profile(wired_settings):
    with pytest.raises(SystemExit):
        cli.main(["backtest", "--profiles", "not-a-profile"])
