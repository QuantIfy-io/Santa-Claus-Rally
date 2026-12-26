"""Public index closes for the Santa Claus Rally study.

Yahoo Finance daily closes. The S&P 500 series is the cash price index, the
same object the Stock Trader's Almanac uses for the seven-session window.
A bundled parquet is the fallback when a live pull fails.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
PANEL_PATH = DATA_DIR / "closes.parquet"
METADATA_PATH = DATA_DIR / "warehouse_metadata.json"

HISTORY_START = "1950-01-01"

# Cash indexes first. ETFs start later and are there for a tradable check.
YAHOO_SYMBOLS: dict[str, str] = {
    "spx": "^GSPC",
    "dji": "^DJI",
    "comp": "^IXIC",
    "rut": "^RUT",
    "spy": "SPY",
    "qqq": "QQQ",
    "iwm": "IWM",
}

INDEX_LABELS: dict[str, str] = {
    "spx": "S&P 500",
    "dji": "Dow Jones Industrial Average",
    "comp": "Nasdaq Composite",
    "rut": "Russell 2000",
    "spy": "SPY",
    "qqq": "QQQ",
    "iwm": "IWM",
}

PRIMARY = "spx"


def _normalize_index(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(None)
    return pd.DatetimeIndex(idx).normalize()


def fetch_closes(
    symbols: dict[str, str] | None = None,
    *,
    start: str = HISTORY_START,
    end: str | None = None,
) -> pd.DataFrame:
    """Daily adjusted closes, columns keyed by the short names in YAHOO_SYMBOLS."""
    import yfinance as yf

    symbols = symbols or YAHOO_SYMBOLS
    end = end or (date.today() + timedelta(days=1)).isoformat()
    tickers = list(symbols.values())
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise RuntimeError("yfinance returned no index closes.")

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        if "Close" in level0:
            close = raw["Close"].copy()
        elif "Adj Close" in level0:
            close = raw["Adj Close"].copy()
        else:
            close = raw.xs("Close", axis=1, level=-1).copy()
    else:
        close = raw[["Close"]].copy()
        close.columns = tickers[:1]

    close.index = _normalize_index(pd.DatetimeIndex(close.index))
    rename = {ticker: name for name, ticker in symbols.items()}
    close = close.rename(columns=rename)
    keep = [name for name in symbols if name in close.columns]
    out = close[keep].apply(pd.to_numeric, errors="coerce").sort_index()
    out = out.dropna(how="all")
    if PRIMARY not in out.columns or out[PRIMARY].dropna().empty:
        raise RuntimeError("S&P 500 closes are missing from the Yahoo pull.")
    return out


def write_warehouse(panel: pd.DataFrame, *, source: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PANEL_PATH)
    meta = {
        "source": source,
        "rows": int(len(panel)),
        "start": panel.index.min().strftime("%Y-%m-%d"),
        "end": panel.index.max().strftime("%Y-%m-%d"),
        "columns": list(panel.columns),
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2) + "\n")


def read_warehouse() -> tuple[pd.DataFrame, dict]:
    if not PANEL_PATH.exists():
        raise FileNotFoundError(f"No bundled closes at {PANEL_PATH}")
    panel = pd.read_parquet(PANEL_PATH)
    panel.index = _normalize_index(pd.DatetimeIndex(panel.index))
    meta = {}
    if METADATA_PATH.exists():
        meta = json.loads(METADATA_PATH.read_text())
    return panel.sort_index(), meta


def load_bundle(*, refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    """Bundled parquet by default. Live Yahoo overwrites when refresh is on."""
    cached = None
    cached_meta: dict = {}
    if PANEL_PATH.exists():
        cached, cached_meta = read_warehouse()

    if not refresh and cached is not None:
        cached_meta = {**cached_meta, "live": False}
        return cached, cached_meta

    try:
        live = fetch_closes()
        write_warehouse(live, source="yahoo")
        meta = json.loads(METADATA_PATH.read_text())
        meta["live"] = True
        return live, meta
    except Exception as exc:  # noqa: BLE001 — app should still open on the file
        if cached is None:
            raise
        cached_meta = {**cached_meta, "live": False, "live_error": str(exc)}
        return cached, cached_meta
