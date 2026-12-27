"""Metric cards as HTML. Everything that comes from data is escaped."""

from __future__ import annotations

from html import escape

import streamlit as st

from myrun import fmt
from myrun.metric import Metric
from myrun.ui import theme

_W, _H, _PAD = 100.0, 28.0, 2.0


def sparkline_svg(series) -> str:
    """An inline trend line; '' for fewer than two points."""
    values = [float(v) for v in series]
    if len(values) < 2:
        return ""
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    step = (_W - 2 * _PAD) / (len(values) - 1)
    points = " ".join(
        f"{_PAD + i * step:.1f},{_H - _PAD - (v - low) / span * (_H - 2 * _PAD):.1f}"
        for i, v in enumerate(values))
    return (f'<svg class="mr-spark" viewBox="0 0 {_W:.0f} {_H:.0f}" preserveAspectRatio="none" '
            f'aria-hidden="true"><polyline points="{points}"/></svg>')


def card_html(metric: Metric) -> str:
    tone = theme.TONE_CLASS.get(metric.tone, theme.TONE_CLASS["neutral"])
    value = escape(fmt.metric_value(metric.value, metric.unit))
    detail = (f'<span class="mr-detail {tone}">{escape(metric.detail)}</span>'
              if metric.detail else "")
    change = fmt.metric_delta(metric.delta, metric.unit) if metric.value is not None else ""
    change_html = f'<div class="mr-change {tone}">{escape(change)}</div>' if change else ""
    note = f'<div class="mr-note">{escape(metric.note)}</div>' if metric.note else ""
    spark = sparkline_svg(metric.series) if metric.value is not None else ""
    alert = f" mr-card-{metric.tone}" if metric.tone in ("warn", "bad") else ""
    return (f'<div class="mr-card{alert}"><div class="mr-label">{escape(metric.label)}</div>'
            f'<div class="mr-value">{value}{detail}</div>{change_html}{note}{spark}</div>')


def row_html(metrics: list[Metric]) -> str:
    cls = "mr-row mr-row-2" if len(metrics) == 2 else "mr-row"
    return f'<div class="{cls}">' + "".join(card_html(m) for m in metrics) + "</div>"


def card_row(metrics: list[Metric]) -> None:
    if metrics:
        st.markdown(row_html(metrics), unsafe_allow_html=True)


def strip_html(items: list[tuple[str, str]]) -> str:
    """A one-line header strip of 'label: value' pairs."""
    parts = "".join(f'<span><span class="mr-label">{escape(label)}</span> '
                    f'<strong>{escape(value)}</strong></span>' for label, value in items)
    return f'<div class="mr-strip">{parts}</div>'


def summary_html(items: list[tuple]) -> str:
    """A row of small cards holding a label and a ready-made value, nothing else.

    The row wraps instead of cutting text off, so a value is always shown in full. An item may
    add a line under its value and the colour band (1-4) to tint it with: (label, value,
    under, band)."""
    parts = "".join(f'<div class="mr-card mr-compact"><div class="mr-label">{escape(label)}</div>'
                    f'<div class="mr-value">{escape(value)}</div>{_under_html(*more)}</div>'
                    for label, value, *more in items)
    return f'<div class="mr-row mr-row-compact">{parts}</div>' if parts else ""


def _under_html(text: str = "", band: int | None = None) -> str:
    if not text:
        return ""
    return f'<span class="mr-band mr-band-{int(band or 4)}">{escape(text)}</span>'


def legend_html(keys: list[tuple[str, str]], text: str = "") -> str:
    """One line explaining colours: (label, colour name in theme.COLOURS) swatches, then text."""
    parts = "".join(f'<span class="mr-key" style="background: var(--mr-{name})">{escape(label)}</span>'
                    for label, name in keys)
    return f'<div class="mr-legend">{parts}<span>{escape(text)}</span></div>'


def links_html(items: list[tuple[str, str | None]]) -> str:
    """Outgoing links as one row of evenly spaced buttons; entries without a URL are left out."""
    parts = "".join(f'<a class="mr-link" href="{escape(url)}" target="_blank" rel="noopener">'
                    f'{escape(label)}</a>' for label, url in items if url)
    return f'<div class="mr-links">{parts}</div>' if parts else ""


def page_link_html(label: str, page: str, params: dict[str, str],
                   outgoing: list[tuple[str, str | None]] = ()) -> str:
    """A link to another page of this app, opened in the same tab (st.page_link only knows
    pages registered with the router, which a page run on its own does not have), followed
    on the same row by outgoing links as in links_html."""
    from urllib.parse import urlencode
    href = f"./{page}" + (f"?{urlencode(params)}" if params else "")
    parts = f'<a class="mr-link" href="{escape(href)}" target="_self">{escape(label)}</a>'
    parts += "".join(f'<a class="mr-link" href="{escape(url)}" target="_blank" rel="noopener">'
                     f'{escape(text)}</a>' for text, url in outgoing if url)
    return f'<div class="mr-links">{parts}</div>'


_MARKDOWN = str.maketrans({c: f"&#{ord(c)};" for c in "*_`[]~$"})


def note_html(text: str) -> str:
    """A small grey line of plain text: neither markup nor Markdown in it is interpreted."""
    return f'<div class="mr-note">{escape(text).translate(_MARKDOWN)}</div>'


_DAY_LEVELS = (30, 60)       # minutes: under 30 is light, under 60 medium, the rest full


def _month_labels(days) -> list[str]:
    """One entry per week column: the month's short name for the first column and for each
    week holding the first day of a month, else ''."""
    labels, previous = [], None
    dates = list(days["date"])
    for start in range(0, len(dates), 7):
        week = dates[start:start + 7]
        first_of_month = next((d for d in week if d.day == 1), None)
        if first_of_month is not None:
            labels.append(f"{first_of_month:%b}")
        elif previous is None:
            labels.append(f"{week[0]:%b}")
        else:
            labels.append("")
        previous = labels[-1]
    return labels


def calendar_html(days) -> str:
    """Training days as a grid, one column per week (Monday on top), under a row of month
    names; '' without days.

    `days` has `date` and `minutes`; NaN minutes mark days that have not happened yet.
    The last day that is not NaN is today and is outlined."""
    if len(days) == 0:
        return ""
    played = days["minutes"].notna()
    today = days["date"][played].max() if played.any() else None
    squares = []
    for row in days.itertuples(index=False):
        if row.minutes != row.minutes:                       # NaN: a future day
            squares.append('<span class="mr-day mr-day-future"></span>')
            continue
        marker = " mr-day-today" if row.date == today else ""
        unknown = row.minutes <= 0 and getattr(row, "activities", 0) > 0
        level = 1 if unknown else 0 if row.minutes <= 0 else 1 + sum(
            row.minutes >= edge for edge in _DAY_LEVELS)
        text = ("activity, length unknown" if unknown else "rest" if level == 0
                else f"{row.minutes:.0f} min")
        squares.append(f'<span class="mr-day mr-day-{level}{marker}" '
                       f'title="{escape(f"{row.date:%a %d %b}: {text}")}"></span>')
    names = _month_labels(days)
    labels = "".join(f"<span>{escape(name)}</span>" for name in names)
    past = days[played]
    trained = int((past["minutes"] > 0).sum() + ((past["minutes"] <= 0)
                  & (past.get("activities", 0) > 0)).sum()) if len(past) else 0
    summary = escape(f"{trained} training days out of {len(past)}, "
                     f"{past['date'].min():%d %b} to {past['date'].max():%d %b}") if len(past) else ""
    return (f'<div class="mr-cal-wrap" role="img" aria-label="{summary}">'
            f'<div class="mr-cal-labels" aria-hidden="true" '
            f'style="grid-template-columns: repeat({len(names)}, 14px)">'
            f'{labels}</div><div class="mr-cal" aria-hidden="true">{"".join(squares)}</div></div>')


def build_up_items(ready: dict | None) -> list[tuple[str, str]]:
    """The race build-up as header-strip items: the last weeks, and the same point before
    the last similar race when there is one. The race itself is named by the strip's
    "Next race" item, so it is not repeated here. [] when there is no race ahead."""
    if not ready:
        return []
    weeks = ready["weeks"]
    items = [(f"Last {weeks} weeks", f"{ready['km']:.0f} km, longest {ready['longest_km']:.0f} km")]
    previous = ready.get("previous")
    if previous:
        items.append((f"Same point before {fmt.race_name(previous['name'])} ({previous['date']:%b %Y})",
                      f"{previous['km']:.0f} km, longest {previous['longest_km']:.0f} km"))
    return items
