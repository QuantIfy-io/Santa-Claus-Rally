"""Streamlit: the Santa Claus Rally as a seven-session window."""
from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from market_data import INDEX_LABELS, PRIMARY, load_bundle
from rally_engine import (
    WINDOW_LEN,
    average_path,
    completed_windows,
    cross_section,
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

st.set_page_config(
    page_title="Santa Claus Rally",
    page_icon=":material/calendar_month:",
    layout="wide",
)

AMBER = "#e07a3d"
BLUE = "#4c8bf5"
TEAL = "#38a8a4"
RED = "#d45d79"
GOLD = "#c9a227"
GREEN = "#3dbe8c"
MUTED = "#8a93a3"

PLOTLY_LEGEND = dict(
    orientation="h",
    yanchor="top",
    y=-0.22,
    xanchor="center",
    x=0.5,
    bgcolor="rgba(0,0,0,0)",
)


def _style(
    fig: go.Figure,
    *,
    title: str,
    height: int,
    ytitle: str,
    xtitle: str = "",
    showlegend: bool = True,
    hovermode: str = "x unified",
) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=15)),
        showlegend=showlegend,
        legend=PLOTLY_LEGEND if showlegend else dict(),
        margin=dict(l=64, r=16, t=52, b=120 if showlegend else 48),
        height=height,
        hovermode=hovermode,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
        yaxis_title=ytitle,
        xaxis_title=xtitle,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(128,128,128,0.15)",
        zeroline=True,
        zerolinecolor="rgba(128,128,128,0.45)",
    )
    return fig


def _pct(value: float, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{100 * value:+.{digits}f}%"


def _plain_pct(value: float, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{100 * value:.{digits}f}%"


def _day(value) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return pd.Timestamp(value).strftime("%d %b %Y")


@st.cache_data(ttl=6 * 3600, show_spinner="Loading index closes…")
def _bundle(refresh: bool):
    return load_bundle(refresh=refresh)


with st.sidebar:
    st.header("Settings")
    refresh = st.toggle(
        "Fetch live closes",
        value=False,
        help="Off uses the bundled file. On pulls Yahoo Finance now, and falls back to the file if the pull fails.",
    )
    series_key = st.selectbox(
        "Index",
        options=list(INDEX_LABELS),
        format_func=lambda key: INDEX_LABELS[key],
        index=0,
    )
    start_year = st.slider("First December in the sample", 1950, 2015, 1950, 1)

panel, meta = _bundle(refresh)
if series_key not in panel.columns or panel[series_key].dropna().empty:
    st.error(f"{INDEX_LABELS[series_key]} is missing from the close file.")
    st.stop()

series = panel[series_key].dropna()
series.index = pd.DatetimeIndex(series.index).normalize()
asof = series.index.max().date()
windows = completed_windows(series, start_year=start_year)
# A later start year can empty a short ETF history.
if windows.empty:
    windows = completed_windows(series)
    start_year = int(windows["year"].min()) if not windows.empty else start_year

stats = summarize(windows)
seven = ordinary_seven_day(series)
live = live_window(series, asof=asof)
label = INDEX_LABELS[series_key]

st.title("Santa Claus Rally")
st.markdown(
    "Yale Hirsch named a seven-session window in 1972: the last five trading days of December "
    "and the first two of January. The return runs from the close before that window to the close "
    f"of the second January session. This page uses public daily closes. Latest print: **{_day(asof)}**."
)
if meta.get("live_error"):
    st.warning(f"Live refresh failed, showing the bundled file. {meta['live_error'][:200]}")

tab_window, tab_hist, tab_miss, tab_cross, tab_method = st.tabs(
    ["This window", "History", "After a miss", "Across indexes", "Method"]
)

with tab_window:
    if live is None:
        st.info("The last five December sessions are not locked yet. Come back after more of December has printed.")
    else:
        status = live["status"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("December year", str(live["year"]))
        c2.metric("Sessions printed", f"{live['sessions_done']} of {WINDOW_LEN}")
        c3.metric("Window so far", _pct(live["ret"]))
        c4.metric("Status", "Complete" if status == "complete" else "In progress")

        st.markdown(
            f"Measured from the **{_day(live['start'])}** close of **{live['start_px']:,.2f}**. "
            f"Latest close in the window: **{_day(live['end'])}** at **{live['end_px']:,.2f}**."
        )

        session_rows = []
        last5 = live.get("last5") or []
        jan2 = live.get("jan2") or []
        printed = set(pd.Timestamp(d) for d in (live.get("printed") or []))
        for i, day in enumerate(list(last5) + list(jan2), start=1):
            stamp = pd.Timestamp(day)
            session_rows.append(
                {
                    "Session": i,
                    "Date": stamp.strftime("%-d %b %Y"),
                    "Leg": "December" if i <= 5 else "January",
                    "Printed": "Yes" if stamp in printed or stamp in series.index else "Scheduled",
                    "Close": f"{float(series.loc[stamp]):,.2f}" if stamp in series.index else "—",
                }
            )
        st.dataframe(pd.DataFrame(session_rows), hide_index=True, width="stretch")

        left, right = st.columns(2)
        with left:
            path = window_path(series, live)
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=path["session"],
                    y=100 * path["cum_ret"],
                    name=f"{live['year']} window",
                    mode="lines+markers",
                    line=dict(color=AMBER, width=2.4),
                    marker=dict(size=8),
                )
            )
            hist = completed_windows(series, start_year=start_year)
            avg = average_path(series, hist)
            if not avg.empty:
                fig.add_trace(
                    go.Scatter(
                        x=avg["session"],
                        y=100 * avg["mean"],
                        name="Average completed window",
                        mode="lines",
                        line=dict(color=BLUE, width=2),
                    )
                )
            fig = _style(
                fig,
                title="Cumulative return from the pre-window close",
                height=440,
                ytitle="Percent",
                xtitle="Session",
            )
            fig.update_xaxes(dtick=1)
            st.plotly_chart(fig, width="stretch")
        with right:
            if not avg.empty:
                band = go.Figure()
                band.add_trace(
                    go.Scatter(
                        x=list(avg["session"]) + list(avg["session"][::-1]),
                        y=list(100 * avg["p75"]) + list(100 * avg["p25"][::-1]),
                        fill="toself",
                        fillcolor="rgba(76,139,245,0.18)",
                        line=dict(color="rgba(0,0,0,0)"),
                        name="Middle half of completed windows",
                        hoverinfo="skip",
                    )
                )
                band.add_trace(
                    go.Scatter(
                        x=avg["session"],
                        y=100 * avg["median"],
                        name="Median completed window",
                        mode="lines",
                        line=dict(color=TEAL, width=2),
                    )
                )
                band.add_trace(
                    go.Scatter(
                        x=path["session"],
                        y=100 * path["cum_ret"],
                        name=f"{live['year']} so far",
                        mode="lines+markers",
                        line=dict(color=AMBER, width=2.4),
                    )
                )
                band = _style(
                    band,
                    title="This window against the historical range",
                    height=440,
                    ytitle="Percent",
                    xtitle="Session",
                )
                band.update_xaxes(dtick=1)
                st.plotly_chart(band, width="stretch")

        if status == "in_progress":
            st.caption(
                "The window stays open until the second January session prints. "
                "Christmas and New Year follow the NYSE observed calendar, so a Friday holiday drops out of the seven sessions."
            )
        else:
            st.caption("This window is complete. The History tab keeps every finished December year.")

with tab_hist:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Windows finished higher", f"{stats['hits']} of {stats['n']}")
    m2.metric("Hit rate", _plain_pct(stats["hit_rate"]))
    m3.metric("Average window", _pct(stats["mean"]))
    m4.metric("Median window", _pct(stats["median"]))

    streaks = miss_streaks(windows)
    longest_miss = max(streaks) if streaks else 0
    st.markdown(
        f"Any seven sessions on this series averaged **{_pct(float(seven.mean()))}** "
        f"and finished higher **{_plain_pct(float((seven > 0).mean()))}** of the time. "
        f"The longest run of higher windows lasted **{longest_hit_streak(windows)}** years. "
        f"The longest miss streak lasted **{longest_miss}** years."
    )

    colors = [GREEN if up else RED for up in windows["up"]]
    bars = go.Figure()
    bars.add_trace(
        go.Bar(
            x=windows["year"],
            y=100 * windows["ret"],
            name="Santa Claus window",
            marker_color=colors,
            hovertemplate="%{x}: %{y:.2f}%<extra></extra>",
        )
    )
    bars.add_hline(y=100 * stats["mean"], line_dash="dot", line_color=GOLD, annotation_text="Sample average")
    bars = _style(
        bars,
        title=f"{label} Santa Claus window by December year",
        height=460,
        ytitle="Percent",
        xtitle="December year",
        showlegend=False,
        hovermode="closest",
    )
    st.plotly_chart(bars, width="stretch")
    st.caption("Green finished higher. Red finished lower. The year is the December that opens the window.")

    periods = period_table(windows, series)
    left, right = st.columns(2)
    with left:
        pfig = go.Figure()
        pfig.add_trace(
            go.Bar(
                x=periods["period"],
                y=100 * periods["mean"],
                name="Santa Claus window",
                marker_color=AMBER,
            )
        )
        pfig.add_trace(
            go.Bar(
                x=periods["period"],
                y=100 * periods["any_7d_mean"],
                name="Any seven sessions",
                marker_color=BLUE,
            )
        )
        pfig = _style(
            pfig,
            title="Average return by sample",
            height=460,
            ytitle="Percent",
            hovermode="x unified",
        )
        pfig.update_layout(barmode="group", margin=dict(l=64, r=16, t=52, b=130))
        st.plotly_chart(pfig, width="stretch")
    with right:
        hfig = go.Figure()
        hfig.add_trace(
            go.Bar(
                x=periods["period"],
                y=100 * periods["hit_rate"],
                name="Santa Claus window",
                marker_color=TEAL,
            )
        )
        hfig.add_trace(
            go.Bar(
                x=periods["period"],
                y=100 * periods["any_7d_hit"],
                name="Any seven sessions",
                marker_color=MUTED,
            )
        )
        hfig = _style(
            hfig,
            title="Share of windows that finished higher",
            height=460,
            ytitle="Percent",
            hovermode="x unified",
        )
        hfig.update_layout(barmode="group", margin=dict(l=64, r=16, t=52, b=130))
        st.plotly_chart(hfig, width="stretch")

    show = windows.copy()
    show["start"] = pd.to_datetime(show["start"]).dt.strftime("%-d %b %Y")
    show["end"] = pd.to_datetime(show["end"]).dt.strftime("%-d %b %Y")
    show["ret"] = show["ret"].map(lambda x: _pct(x))
    show["start_px"] = show["start_px"].map(lambda x: f"{x:,.2f}")
    show["end_px"] = show["end_px"].map(lambda x: f"{x:,.2f}")
    show["up"] = show["up"].map(lambda x: "Yes" if x else "No")
    show = show.rename(
        columns={
            "year": "December year",
            "start": "Close before window",
            "end": "Second January close",
            "start_px": "Start",
            "end_px": "End",
            "ret": "Return",
            "up": "Higher",
        }
    )
    st.dataframe(show, hide_index=True, width="stretch", height=360)

with tab_miss:
    follow = follow_through(series, windows)
    summary = follow_summary(follow)
    st.markdown(
        "The Almanac line is that a missing Santa can precede a weaker tape. "
        "The test here is the return from the window-end close to the last close of that same calendar year."
    )
    if summary.empty:
        st.info("Not enough finished years after the window to score the follow-through.")
    else:
        cols = st.columns(len(summary))
        for col, (_, row) in zip(cols, summary.iterrows()):
            col.metric(
                row["bucket"],
                _pct(row["next_mean"]),
                f"{int(row['next_hits'])} of {int(row['n'])} years higher",
            )

        left, right = st.columns(2)
        with left:
            fbar = go.Figure()
            rally = follow[follow["rally"]]
            miss = follow[~follow["rally"]]
            fbar.add_trace(
                go.Bar(
                    x=rally["jan_year"],
                    y=100 * rally["next"],
                    name="Year after a rally",
                    marker_color=GREEN,
                )
            )
            fbar.add_trace(
                go.Bar(
                    x=miss["jan_year"],
                    y=100 * miss["next"],
                    name="Year after a miss",
                    marker_color=RED,
                )
            )
            fbar = _style(
                fbar,
                title="Window end to that year's last close",
                height=460,
                ytitle="Percent",
                xtitle="Calendar year",
            )
            st.plotly_chart(fbar, width="stretch")
        with right:
            box = go.Figure()
            box.add_trace(
                go.Box(
                    y=100 * follow.loc[follow["rally"], "next"],
                    name="After a rally",
                    marker_color=GREEN,
                    boxmean=True,
                )
            )
            box.add_trace(
                go.Box(
                    y=100 * follow.loc[~follow["rally"], "next"],
                    name="After a miss",
                    marker_color=RED,
                    boxmean=True,
                )
            )
            box = _style(
                box,
                title="Follow-through distribution",
                height=460,
                ytitle="Percent",
                hovermode="closest",
            )
            st.plotly_chart(box, width="stretch")

        misses = follow.loc[~follow["rally"], ["year", "jan_year", "scr", "next", "calendar"]].copy()
        misses["scr"] = misses["scr"].map(_pct)
        misses["next"] = misses["next"].map(_pct)
        misses["calendar"] = misses["calendar"].map(_pct)
        misses = misses.rename(
            columns={
                "year": "December year",
                "jan_year": "Year that followed",
                "scr": "Window return",
                "next": "Window end to year end",
                "calendar": "Calendar-year return",
            }
        )
        st.dataframe(misses, hide_index=True, width="stretch")
        st.caption(
            "A miss is a window that finished lower. The table lists every miss in the selected sample, "
            "with the return from the window-end close to that year's last close."
        )

with tab_cross:
    st.markdown(
        "Each series keeps its own start date. The S&P 500 cash index is the Almanac series. "
        "The Dow, the Nasdaq Composite, and the Russell 2000 show whether the same seven sessions showed up outside that index."
    )
    cross = cross_section(panel, start_year=None)
    if cross.empty:
        st.info("No completed windows on the loaded series.")
    else:
        left, right = st.columns(2)
        labels = [INDEX_LABELS.get(k, k) for k in cross["series"]]
        with left:
            cfig = go.Figure()
            cfig.add_trace(
                go.Bar(
                    x=labels,
                    y=100 * cross["mean"],
                    name="Average window",
                    marker_color=AMBER,
                )
            )
            cfig = _style(
                cfig,
                title="Average Santa Claus window by series",
                height=440,
                ytitle="Percent",
                showlegend=False,
                hovermode="closest",
            )
            st.plotly_chart(cfig, width="stretch")
        with right:
            hfig = go.Figure()
            hfig.add_trace(
                go.Bar(
                    x=labels,
                    y=100 * cross["hit_rate"],
                    name="Hit rate",
                    marker_color=TEAL,
                )
            )
            hfig = _style(
                hfig,
                title="Share of windows that finished higher",
                height=440,
                ytitle="Percent",
                showlegend=False,
                hovermode="closest",
            )
            st.plotly_chart(hfig, width="stretch")

        table = cross.copy()
        table["series"] = table["series"].map(lambda k: INDEX_LABELS.get(k, k))
        table["hit_rate"] = table["hit_rate"].map(_plain_pct)
        table["mean"] = table["mean"].map(_pct)
        table["median"] = table["median"].map(_pct)
        table["last_ret"] = table["last_ret"].map(_pct)
        table["live_ret"] = table["live_ret"].map(_pct)
        table = table.rename(
            columns={
                "series": "Series",
                "first_year": "First December",
                "last_year": "Last completed December",
                "n": "Windows",
                "hit_rate": "Hit rate",
                "mean": "Average",
                "median": "Median",
                "last_ret": "Last completed window",
                "live_ret": "Live window",
                "live_status": "Live status",
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")

        overlay = go.Figure()
        palette = {
            "spx": AMBER,
            "dji": BLUE,
            "comp": TEAL,
            "rut": GOLD,
            "spy": MUTED,
            "qqq": RED,
            "iwm": GREEN,
        }
        for key in ("spx", "dji", "comp", "rut"):
            if key not in panel.columns:
                continue
            w = completed_windows(panel[key].dropna())
            if w.empty:
                continue
            overlay.add_trace(
                go.Scatter(
                    x=w["year"],
                    y=100 * w["ret"],
                    name=INDEX_LABELS[key],
                    mode="lines+markers",
                    line=dict(color=palette[key], width=1.8),
                    marker=dict(size=6),
                )
            )
        overlay = _style(
            overlay,
            title="Completed windows, cash indexes",
            height=460,
            ytitle="Percent",
            xtitle="December year",
        )
        st.plotly_chart(overlay, width="stretch")

with tab_method:
    st.markdown("**The window return**")
    st.markdown(
        r"Let $P_{y,0}$ be the close of the session before the last five December sessions of year $y$. "
        r"Let $P_{y,7}$ be the close of the second January session of year $y+1$."
    )
    st.latex(r"R_y = \frac{P_{y,7}}{P_{y,0}} - 1")
    st.markdown("The hit rate is the share of completed windows with a positive return.")
    st.latex(r"h = \frac{1}{N}\sum_{y=1}^{N} \mathbf{1}\{R_y > 0\}")
    st.markdown(
        r"Session $k$ on the path chart is the cumulative return from $P_{y,0}$ to the close of session $k$."
    )
    st.latex(r"r_{y,k} = \frac{P_{y,k}}{P_{y,0}} - 1")

    st.markdown("**What the sample uses**")
    st.markdown(
        """
- Daily closes from Yahoo Finance. The S&P 500 series is the cash price index, `^GSPC`.
- Trading days come from the printed closes, so a holiday that closed the cash market is already absent.
- While December is still open, the last five December sessions are filled in from the NYSE weekday calendar, with Christmas and New Year on the observed date.
- Follow-through drops the latest calendar year until that year has a late-December close.
- Price returns only. Dividends are outside the window return, matching the usual Almanac quote.
        """
    )
    st.markdown("**Sources**")
    st.markdown(
        "Yale Hirsch, *Stock Trader's Almanac*, 1973 edition, for the definition. "
        "Yahoo Finance for the closes. Educational illustration of a calendar window."
    )
    if meta:
        st.caption(
            f"File: {meta.get('start', '?')} to {meta.get('end', '?')}, "
            f"{meta.get('rows', '?')} rows, source {meta.get('source', 'bundled')}."
        )
