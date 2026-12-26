"""Santa Claus Rally windows, paths, and the year that follows a miss.

Yale Hirsch defined the window in 1972: the last five trading days of December
plus the first two trading days of January. The return runs from the close of
the session before that window to the close of the second January session.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

WINDOW_LEN = 7
DEC_SESSIONS = 5
JAN_SESSIONS = 2


def _as_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, pd.Timestamp):
        return value
    return pd.Timestamp(value).date()


def observed_fixed_holiday(year: int, month: int, day: int) -> date:
    """NYSE observation: Saturday moves to Friday, Sunday to Monday."""
    raw = date(year, month, day)
    if raw.weekday() == 5:
        return raw - timedelta(days=1)
    if raw.weekday() == 6:
        return raw + timedelta(days=1)
    return raw


def christmas_closed(year: int) -> date:
    return observed_fixed_holiday(year, 12, 25)


def new_year_closed(year: int) -> date:
    return observed_fixed_holiday(year, 1, 1)


def is_nyse_weekday_session(d: date) -> bool:
    """Weekday session, excluding the two holidays that bound this window."""
    if d.weekday() >= 5:
        return False
    if d == christmas_closed(d.year):
        return False
    if d.month == 12 and d == new_year_closed(d.year + 1):
        return False
    if d == new_year_closed(d.year):
        return False
    # New Year observed on 31 Dec of the prior year (Sunday 1 Jan).
    if d.month == 12 and d.day == 31 and new_year_closed(d.year + 1) == d:
        return False
    return True


def projected_sessions(start: date, end: date) -> list[date]:
    out = []
    d = start
    while d <= end:
        if is_nyse_weekday_session(d):
            out.append(d)
        d += timedelta(days=1)
    return out


def trading_index(series: pd.Series) -> pd.DatetimeIndex:
    s = series.dropna().sort_index()
    idx = pd.DatetimeIndex(s.index).normalize()
    return idx


def last_december_sessions(idx: pd.DatetimeIndex, year: int, *, asof: date | None = None) -> pd.DatetimeIndex | None:
    """Last five December sessions. Projects remaining days while December is open."""
    asof = asof or date.today()
    observed = idx[(idx.year == year) & (idx.month == 12)]
    december_done = asof > date(year, 12, 31) or (len(observed) and observed.max().date() >= date(year, 12, 31))
    if december_done or (len(observed) and asof > observed.max().date() and asof.month != 12):
        if len(observed) < DEC_SESSIONS:
            return None
        return observed[-DEC_SESSIONS:]

    if asof.year != year or asof.month != 12:
        if len(observed) < DEC_SESSIONS:
            return None
        return observed[-DEC_SESSIONS:]

    last_obs = observed.max().date() if len(observed) else date(year, 12, 1) - timedelta(days=1)
    remaining = projected_sessions(last_obs + timedelta(days=1), date(year, 12, 31))
    known = [d.date() for d in observed]
    all_dec = known + remaining
    if len(all_dec) < DEC_SESSIONS:
        return None
    last5 = all_dec[-DEC_SESSIONS:]
    # Only lock the window once every remaining December session is still ahead
    # or already printed — i.e. the last five names are known.
    return pd.DatetimeIndex(pd.to_datetime(last5))


def first_january_sessions(idx: pd.DatetimeIndex, year: int) -> pd.DatetimeIndex:
    jan = idx[(idx.year == year) & (idx.month == 1)]
    return jan[:JAN_SESSIONS]


def window_for_year(
    series: pd.Series,
    year: int,
    *,
    asof: date | None = None,
) -> dict | None:
    """One Santa Claus window keyed by the December year.

    status is 'complete', 'in_progress', or missing when the window cannot
    be identified yet.
    """
    asof = asof or date.today()
    s = series.dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index).normalize()
    idx = s.index

    last5 = last_december_sessions(idx, year, asof=asof)
    if last5 is None or len(last5) < DEC_SESSIONS:
        return None

    start_candidates = idx[idx < last5[0]]
    if len(start_candidates) == 0:
        return None
    start_dt = start_candidates[-1]
    start_px = float(s.loc[start_dt])

    jan_printed = first_january_sessions(idx, year + 1)
    if len(jan_printed) >= JAN_SESSIONS:
        jan = jan_printed
    else:
        projected_jan = projected_sessions(date(year + 1, 1, 1), date(year + 1, 1, 10))
        filled = [pd.Timestamp(d) for d in jan_printed]
        for d in projected_jan:
            stamp = pd.Timestamp(d)
            if stamp not in filled:
                filled.append(stamp)
            if len(filled) >= JAN_SESSIONS:
                break
        jan = pd.DatetimeIndex(filled[:JAN_SESSIONS])
    printed = [d for d in list(last5) + list(jan) if d in s.index]
    complete = (
        len(jan) >= JAN_SESSIONS
        and last5[-1] in s.index
        and pd.Timestamp(jan[JAN_SESSIONS - 1]) in s.index
        and len(printed) >= WINDOW_LEN
    )

    if complete:
        end_dt = jan[JAN_SESSIONS - 1]
        end_px = float(s.loc[end_dt])
        status = "complete"
        sessions_done = WINDOW_LEN
    else:
        if not printed:
            return {
                "year": year,
                "status": "pending",
                "start": start_dt,
                "start_px": start_px,
                "end": pd.NaT,
                "end_px": np.nan,
                "ret": np.nan,
                "up": False,
                "sessions_done": 0,
                "days": list(last5),
                "printed": [],
            }
        end_dt = printed[-1]
        end_px = float(s.loc[end_dt])
        status = "in_progress"
        sessions_done = len(printed)

    ret = end_px / start_px - 1.0
    days = list(last5) + list(jan)
    return {
        "year": year,
        "status": status,
        "start": start_dt,
        "start_px": start_px,
        "end": end_dt,
        "end_px": end_px,
        "ret": ret,
        "up": bool(ret > 0) if status == "complete" else bool(ret > 0),
        "sessions_done": sessions_done,
        "days": days,
        "printed": printed,
        "last5": list(last5),
        "jan2": list(jan),
    }


def completed_windows(series: pd.Series, *, start_year: int | None = None) -> pd.DataFrame:
    s = series.dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index).normalize()
    first = int(s.index.min().year)
    last = int(s.index.max().year)
    rows = []
    for year in range(first, last + 1):
        rec = window_for_year(s, year, asof=date(year + 1, 1, 15))
        if rec is None or rec["status"] != "complete":
            continue
        if start_year is not None and year < start_year:
            continue
        rows.append(
            {
                "year": rec["year"],
                "start": rec["start"],
                "end": rec["end"],
                "start_px": rec["start_px"],
                "end_px": rec["end_px"],
                "ret": rec["ret"],
                "up": rec["up"],
            }
        )
    return pd.DataFrame(rows)


def window_path(series: pd.Series, rec: dict) -> pd.DataFrame:
    """Cumulative return from the pre-window close, one row per printed session."""
    s = series.dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index).normalize()
    start_px = rec["start_px"]
    rows = [
        {
            "session": 0,
            "date": rec["start"],
            "close": start_px,
            "cum_ret": 0.0,
            "label": "Close before window",
        }
    ]
    printed = rec.get("printed") or [d for d in rec["days"] if d in s.index]
    for i, day in enumerate(printed, start=1):
        px = float(s.loc[day])
        rows.append(
            {
                "session": i,
                "date": day,
                "close": px,
                "cum_ret": px / start_px - 1.0,
                "label": pd.Timestamp(day).strftime("%d %b"),
            }
        )
    return pd.DataFrame(rows)


def average_path(series: pd.Series, windows: pd.DataFrame) -> pd.DataFrame:
    s = series.dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index).normalize()
    paths = []
    for _, row in windows.iterrows():
        rec = window_for_year(s, int(row["year"]), asof=pd.Timestamp(row["end"]).date())
        if rec is None or rec["status"] != "complete":
            continue
        path = window_path(s, rec)
        if len(path) != WINDOW_LEN + 1:
            continue
        paths.append(path["cum_ret"].to_numpy())
    if not paths:
        return pd.DataFrame(columns=["session", "mean", "median", "p25", "p75"])
    arr = np.vstack(paths)
    return pd.DataFrame(
        {
            "session": np.arange(WINDOW_LEN + 1),
            "mean": arr.mean(axis=0),
            "median": np.median(arr, axis=0),
            "p25": np.quantile(arr, 0.25, axis=0),
            "p75": np.quantile(arr, 0.75, axis=0),
        }
    )


def ordinary_seven_day(series: pd.Series, *, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> pd.Series:
    s = series.dropna().sort_index()
    rets = s.pct_change(WINDOW_LEN).dropna()
    if start is not None:
        rets = rets[rets.index >= start]
    if end is not None:
        rets = rets[rets.index <= end]
    return rets


def summarize(windows: pd.DataFrame) -> dict:
    if windows.empty:
        return {
            "n": 0,
            "hits": 0,
            "hit_rate": np.nan,
            "mean": np.nan,
            "median": np.nan,
            "best_year": None,
            "best_ret": np.nan,
            "worst_year": None,
            "worst_ret": np.nan,
        }
    best = windows.loc[windows["ret"].idxmax()]
    worst = windows.loc[windows["ret"].idxmin()]
    return {
        "n": int(len(windows)),
        "hits": int(windows["up"].sum()),
        "hit_rate": float(windows["up"].mean()),
        "mean": float(windows["ret"].mean()),
        "median": float(windows["ret"].median()),
        "best_year": int(best["year"]),
        "best_ret": float(best["ret"]),
        "worst_year": int(worst["year"]),
        "worst_ret": float(worst["ret"]),
        "share_gt_1pct": float((windows["ret"] > 0.01).mean()),
        "n_gt_1pct": int((windows["ret"] > 0.01).sum()),
        "n_lt_minus_2pct": int((windows["ret"] < -0.02).sum()),
    }


def period_table(windows: pd.DataFrame, series: pd.Series) -> pd.DataFrame:
    cuts = [
        ("Full sample", None, None),
        ("1950-1971", 1950, 1971),
        ("1972-1999", 1972, 1999),
        ("2000-2025", 2000, 2025),
        ("Last 10", None, None),
        ("Last 20", None, None),
    ]
    rows = []
    seven = ordinary_seven_day(series)
    for label, a, b in cuts:
        if label == "Last 10":
            sub = windows.tail(10)
        elif label == "Last 20":
            sub = windows.tail(20)
        elif a is None:
            sub = windows
        else:
            sub = windows[(windows["year"] >= a) & (windows["year"] <= b)]
        if sub.empty:
            continue
        y0 = int(sub["year"].min())
        y1 = int(sub["year"].max())
        seven_sub = seven[(seven.index.year >= y0) & (seven.index.year <= y1 + 1)]
        # Keep the comparison inside the December years of the subsample,
        # plus the January finish of the last window.
        stats = summarize(sub)
        rows.append(
            {
                "period": label,
                "windows": stats["n"],
                "hit_rate": stats["hit_rate"],
                "mean": stats["mean"],
                "median": stats["median"],
                "any_7d_mean": float(seven_sub.mean()) if len(seven_sub) else np.nan,
                "any_7d_hit": float((seven_sub > 0).mean()) if len(seven_sub) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def follow_through(series: pd.Series, windows: pd.DataFrame) -> pd.DataFrame:
    """Return from the window-end close to the last close of that January's year.

    The January year has to be finished, so the latest incomplete year is dropped.
    """
    s = series.dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index).normalize()
    last_dt = s.index.max()
    last_complete_year = int(last_dt.year)
    dec = s[(s.index.year == last_complete_year) & (s.index.month == 12)]
    if dec.empty:
        last_complete_year -= 1
    else:
        leftover = projected_sessions(dec.index.max().date() + timedelta(days=1), date(last_complete_year, 12, 31))
        if leftover:
            last_complete_year -= 1

    rows = []
    for _, row in windows.iterrows():
        jan_year = int(row["year"]) + 1
        if jan_year > last_complete_year:
            continue
        year_slice = s[s.index.year == jan_year]
        if year_slice.empty:
            continue
        end_px = float(row["end_px"])
        year_end_px = float(year_slice.iloc[-1])
        prev_year = s[s.index.year == jan_year - 1]
        cal = np.nan
        if not prev_year.empty:
            cal = float(year_slice.iloc[-1] / prev_year.iloc[-1] - 1.0)
        rows.append(
            {
                "year": int(row["year"]),
                "jan_year": jan_year,
                "rally": bool(row["up"]),
                "scr": float(row["ret"]),
                "next": year_end_px / end_px - 1.0,
                "calendar": cal,
                "next_up": year_end_px > end_px,
            }
        )
    return pd.DataFrame(rows)


def follow_summary(follow: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for flag, label in [(True, "After a rally"), (False, "After a miss")]:
        sub = follow[follow["rally"] == flag]
        if sub.empty:
            continue
        rows.append(
            {
                "bucket": label,
                "n": int(len(sub)),
                "next_mean": float(sub["next"].mean()),
                "next_median": float(sub["next"].median()),
                "next_hit": float(sub["next_up"].mean()),
                "next_hits": int(sub["next_up"].sum()),
                "calendar_mean": float(sub["calendar"].mean()),
            }
        )
    return pd.DataFrame(rows)


def miss_streaks(windows: pd.DataFrame) -> list[int]:
    runs = []
    cur = 0
    for up in windows["up"].tolist():
        if not up:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return runs


def longest_hit_streak(windows: pd.DataFrame) -> int:
    best = cur = 0
    for up in windows["up"].tolist():
        cur = cur + 1 if up else 0
        best = max(best, cur)
    return best


def current_cycle_year(asof: date | None = None) -> int:
    """December year of the window that is live or just finished."""
    asof = asof or date.today()
    if asof.month == 1:
        return asof.year - 1
    return asof.year


def live_window(series: pd.Series, *, asof: date | None = None) -> dict | None:
    asof = asof or date.today()
    year = current_cycle_year(asof)
    rec = window_for_year(series, year, asof=asof)
    if rec is not None:
        return rec
    # Early December: last five sessions are not locked yet.
    return window_for_year(series, year - 1, asof=asof)


def cross_section(panel: pd.DataFrame, *, start_year: int | None = None) -> pd.DataFrame:
    rows = []
    for col in panel.columns:
        series = panel[col].dropna()
        if series.empty:
            continue
        windows = completed_windows(series, start_year=start_year)
        if windows.empty:
            continue
        stats = summarize(windows)
        last = windows.iloc[-1]
        live = live_window(series)
        rows.append(
            {
                "series": col,
                "first_year": int(windows["year"].min()),
                "last_year": int(windows["year"].max()),
                "n": stats["n"],
                "hit_rate": stats["hit_rate"],
                "mean": stats["mean"],
                "median": stats["median"],
                "last_ret": float(last["ret"]),
                "live_ret": None if live is None else live.get("ret"),
                "live_status": None if live is None else live.get("status"),
            }
        )
    return pd.DataFrame(rows)
