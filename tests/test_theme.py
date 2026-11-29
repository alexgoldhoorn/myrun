import pandas as pd
import plotly.graph_objects as go

from myrun.ui import charts, theme


def test_style_sets_margins_and_optional_height():
    fig = theme.style(go.Figure(), height=300)
    assert fig.layout.height == 300
    assert fig.layout.margin.to_plotly_json() == theme.MARGIN
    assert theme.style(go.Figure()).layout.height is None


def test_css_has_a_class_per_tone_in_light_and_dark():
    for css_class in theme.TONE_CLASS.values():
        assert f".{css_class}" in theme.CSS
    assert "prefers-color-scheme: dark" in theme.CSS


def _colours(trace) -> set:
    data = trace.to_plotly_json()
    return {c for c in ((data.get("marker") or {}).get("color"), (data.get("line") or {}).get("color"))
            if c is not None}


def _has_own_colour(fig) -> bool:
    """True when a trace has a colour that is not one of Streamlit's theme placeholders."""
    return any(not c <= set(theme.PALETTE) for c in map(_colours, fig.data))


def test_builders_use_the_theme_and_set_no_colours():
    weekly = pd.DataFrame({"week_start": pd.to_datetime(["2026-09-28", "2026-10-05"]),
                           "effort": [135.0, 0.0]})
    zones = pd.DataFrame({"zone": [1, 2], "seconds": [600, 300], "pct": [66.0, 34.0]})
    trend = pd.DataFrame({"month": pd.to_datetime(["2026-09-01"]), "value": [250.0]})
    points = pd.DataFrame({"temp_c": [10.0, 20.0, 15.0], "pace_min_km": [5.5, 6.0, 5.8]})
    figures = [charts.load_bars(weekly), charts.zone_bar(zones),
               charts.trend_line(trend, "month", "value", "Ground contact"),
               charts.explore_figure(points, "temp_c", "pace_min_km"),
               charts.weekly_km_bars(pd.DataFrame({"week_start": weekly["week_start"],
                                                   "run_km": [17.2, 0.0],
                                                   "planned_km": [20.0, 25.0]})),
               charts.stream_figure(pd.DataFrame({
                   "time_s": [0, 60], "distance_m": [0.0, 200.0], "hr": [140, 150],
                   "speed_ms": [3.0, 3.0], "pace_min_km": [5.5, 5.4], "altitude_m": [50.0, 51.0],
                   "cadence_spm": [170, 172], "grade_pct": [0.0, 0.5], "moving": [True, True]}))]
    for fig in figures:
        assert fig.layout.margin.to_plotly_json() == theme.MARGIN
        assert not _has_own_colour(fig)


def test_the_cards_follow_the_theme_streamlit_is_showing():
    """Streamlit marks its theme with color-scheme on .stApp; light-dark() follows it."""
    for name, (light, dark) in theme.COLOURS.items():
        assert f"--mr-{name}: light-dark({light}, {dark});" in theme.CSS
    assert ".stApp { --mr-surface: light-dark(" in theme.CSS
    assert "prefers-color-scheme: dark" in theme.CSS       # for a browser without light-dark()
    assert ".mr-card" in theme.CSS


def test_the_menu_that_switches_light_and_dark_is_shown():
    import tomllib
    from pathlib import Path
    config = tomllib.loads((Path(__file__).parents[1] / ".streamlit/config.toml").read_text())
    assert config["client"]["toolbarMode"] == "viewer"


def test_phone_rules_and_calendar_styles_exist():
    from myrun.ui import theme
    assert "@media (max-width: 480px)" in theme.CSS and ".mr-day-today" in theme.CSS
    assert ".mr-cal-labels" in theme.CSS and "minmax(130px, 1fr)" in theme.CSS


def test_style_gives_each_series_a_theme_colour_shared_by_its_legend_group():
    # Streamlit's frontend swaps its placeholder colours (#000001, ...) for the theme's
    # palette, in light and dark, but only when a trace carries one; a go.Figure trace
    # without a colour fell back to Plotly's own blue and orange.
    fig = go.Figure([go.Scatter(x=[1], y=[1], name="a", legendgroup="a"),
                     go.Scatter(x=[1], y=[2], legendgroup="a", showlegend=False),
                     go.Bar(x=[1], y=[3], name="b")])
    theme.style(fig)
    a, a_trend, b = (_colours(t) for t in fig.data)
    assert a == a_trend == {theme.PALETTE[0]} and b == {theme.PALETTE[1]}


def test_style_keeps_one_colour_for_a_series_split_over_subplots():
    streams = pd.DataFrame({"time_s": [0, 60], "distance_m": [0.0, 200.0], "hr": [140, 150],
                            "pace_min_km": [5.5, 5.4], "altitude_m": [50.0, 51.0],
                            "cadence_spm": [170, 172]})
    fig = charts.stream_figure(streams, overlay=streams)
    by_name = {}
    for trace in fig.data:
        by_name.setdefault(trace.name, set()).update(_colours(trace))
    assert by_name == {"this activity": {theme.PALETTE[0]}, "compared": {theme.PALETTE[1]}}


def test_card_colours_match_the_streamlit_theme_config():
    """The cards repeat four of the theme's colours; keep them in step with config.toml."""
    import tomllib
    from pathlib import Path
    config = tomllib.loads((Path(__file__).resolve().parents[1] / ".streamlit/config.toml").read_text())
    for name, key in (("surface", "secondaryBackgroundColor"), ("border", "borderColor"),
                      ("text", "textColor"), ("line", "primaryColor")):
        light, dark = theme.COLOURS[name]
        assert (light, dark) == (config["theme"]["light"][key], config["theme"]["dark"][key]), name


def test_the_fallback_palette_is_streamlits():
    assert theme.FALLBACK_PALETTE == theme.PALETTE


def test_style_leaves_traces_without_a_single_colour_alone():
    fig = theme.style(go.Figure([go.Pie(values=[1, 2]), go.Bar(x=[1], y=[1])]))
    assert fig.data[1].marker.color == theme.PALETTE[0]          # the pie takes no slot
