"""Seed the bundled closes and print the Santa Claus Rally briefing."""
from __future__ import annotations

import pandas as pd

from market_data import INDEX_LABELS, PRIMARY, fetch_closes, write_warehouse
from rally_engine import (
    average_path,
    completed_windows,
    follow_summary,
    follow_through,
    live_window,
    longest_hit_streak,
    miss_streaks,
    ordinary_seven_day,
    period_table,
    summarize,
    window_path,
)


def _pct(x: float) -> str:
    if pd.isna(x):
        return "n/a"
    return f"{100 * x:+.2f}%"


def main() -> None:
    panel = fetch_closes()
    write_warehouse(panel, source="yahoo")
    spx = panel[PRIMARY].dropna()
    windows = completed_windows(spx)
    stats = summarize(windows)
    seven = ordinary_seven_day(spx)
    live = live_window(spx)
    follow = follow_through(spx, windows)
    after = follow_summary(follow)

    print(f"Closes through {spx.index.max().date()}  rows={len(panel)}")
    print(
        f"S&P 500 windows {int(windows.year.min())}–{int(windows.year.max())}: "
        f"{stats['hits']} of {stats['n']} higher, mean {_pct(stats['mean'])}, "
        f"median {_pct(stats['median'])}"
    )
    print(f"Any 7 sessions: mean {_pct(float(seven.mean()))}, hit {100 * float((seven > 0).mean()):.1f}%")
    print(f"Best {stats['best_year']} {_pct(stats['best_ret'])}  worst {stats['worst_year']} {_pct(stats['worst_ret'])}")
    print(f"Longest rally streak {longest_hit_streak(windows)}  miss streaks {miss_streaks(windows)}")
    print("Last five windows:")
    print(windows.tail(5).to_string(index=False))
    if live:
        print(
            f"Live {live['year']} status={live['status']} sessions={live['sessions_done']} "
            f"from {pd.Timestamp(live['start']).date()} {_pct(live['ret'])} "
            f"start_px={live['start_px']:.2f} last_px={live['end_px']:.2f}"
        )
        path = window_path(spx, live)
        print(path.to_string(index=False))
    print("Average path:")
    print(average_path(spx, windows).to_string(index=False))
    print("Periods:")
    print(period_table(windows, spx).to_string(index=False))
    print("After the window:")
    print(after.to_string(index=False))
    print("Misses:")
    print(windows.loc[~windows["up"], ["year", "start", "end", "ret"]].to_string(index=False))
    print("Series:", ", ".join(f"{k}={INDEX_LABELS[k]}" for k in panel.columns))


if __name__ == "__main__":
    main()
