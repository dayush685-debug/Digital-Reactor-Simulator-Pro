"""Visualization layer: Matplotlib static figures and Plotly interactive charts.

Every function in this module is a pure factory: given simulation data (and
optionally a :class:`~constants.GraphTheme`), it returns a figure object and
performs no I/O and no Streamlit calls. This keeps the plotting logic
testable (a test can assert on figure/axes properties) and reusable from a
future CLI or notebook front end.

Two figure "families" are provided:

* Matplotlib figures (:func:`create_concentration_figure`,
  :func:`create_temperature_figure`, :func:`create_combined_figure`), meant
  for static export to PNG/PDF via :func:`matplotlib_figure_to_bytes`.
* Plotly figures (:func:`create_interactive_dashboard_figure`,
  :func:`create_overlay_comparison_figure`,
  :func:`create_sensitivity_figure`, :func:`create_animated_figure`), meant
  for interactive display inside Streamlit.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.figure
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from constants import CONCENTRATION_UNITS, GraphTheme, TEMPERATURE_UNITS, TIME_UNITS
from models import ComparisonSet, SensitivityRun, SimulationResult

_CONCENTRATION_COLOR_DARK = "#5DD3C4"
_CONCENTRATION_COLOR_LIGHT = "#0E7C6B"
_TEMPERATURE_COLOR_DARK = "#F2A65A"
_TEMPERATURE_COLOR_LIGHT = "#C4571F"
_OVERLAY_PALETTE = (
    "#5DD3C4",
    "#F2A65A",
    "#8C7CF0",
    "#F06C6C",
    "#4FA6F2",
    "#E0C93F",
)


@dataclass(frozen=True, slots=True)
class _ThemeStyle:
    """Resolved color values for a single :class:`~constants.GraphTheme`.

    Attributes:
        figure_background: Background color for the figure/canvas.
        axes_background: Background color for the plot area.
        text_color: Color used for titles, labels, and ticks.
        grid_color: Color used for gridlines.
        concentration_color: Line color for the concentration series.
        temperature_color: Line color for the temperature series.
        template: Plotly built-in template name matching this theme.
    """

    figure_background: str
    axes_background: str
    text_color: str
    grid_color: str
    concentration_color: str
    temperature_color: str
    template: str


def _resolve_theme(theme: GraphTheme) -> _ThemeStyle:
    """Map a :class:`~constants.GraphTheme` to concrete colors.

    Args:
        theme: The requested theme.

    Returns:
        A :class:`_ThemeStyle` with concrete color values for that theme.
    """
    if theme is GraphTheme.DARK:
        return _ThemeStyle(
            figure_background="#0E1117",
            axes_background="#161B22",
            text_color="#E6E6E6",
            grid_color="#30363D",
            concentration_color=_CONCENTRATION_COLOR_DARK,
            temperature_color=_TEMPERATURE_COLOR_DARK,
            template="plotly_dark",
        )
    return _ThemeStyle(
        figure_background="#FFFFFF",
        axes_background="#F7F7F9",
        text_color="#1A1A1A",
        grid_color="#D8D8DE",
        concentration_color=_CONCENTRATION_COLOR_LIGHT,
        temperature_color=_TEMPERATURE_COLOR_LIGHT,
        template="plotly_white",
    )


def _style_matplotlib_axes(
    axes: matplotlib.axes.Axes, style: _ThemeStyle, title: str, y_label: str
) -> None:
    """Apply consistent theming to a Matplotlib axes object in place.

    Args:
        axes: The axes to style.
        style: Resolved theme colors.
        title: Plot title.
        y_label: Y-axis label.
    """
    axes.set_facecolor(style.axes_background)
    axes.set_title(title, color=style.text_color, fontsize=13, fontweight="bold")
    axes.set_xlabel(f"Time ({TIME_UNITS})", color=style.text_color)
    axes.set_ylabel(y_label, color=style.text_color)
    axes.tick_params(colors=style.text_color)
    axes.grid(True, color=style.grid_color, linewidth=0.6, alpha=0.7)
    for spine in axes.spines.values():
        spine.set_color(style.grid_color)


def create_concentration_figure(
    result: SimulationResult, theme: GraphTheme = GraphTheme.DARK
) -> matplotlib.figure.Figure:
    """Build a static Matplotlib figure of concentration versus time.

    Args:
        result: The simulation result to plot.
        theme: Color theme to apply.

    Returns:
        A Matplotlib :class:`~matplotlib.figure.Figure` with a single axes.
    """
    style = _resolve_theme(theme)
    figure, axes = plt.subplots(figsize=(8, 4.5), facecolor=style.figure_background)
    axes.plot(
        result.time,
        result.concentration,
        color=style.concentration_color,
        linewidth=2.2,
        label="Concentration",
    )
    _style_matplotlib_axes(
        axes, style, "Reactant Concentration vs. Time", f"Concentration ({CONCENTRATION_UNITS})"
    )
    figure.tight_layout()
    return figure


def create_temperature_figure(
    result: SimulationResult, theme: GraphTheme = GraphTheme.DARK
) -> matplotlib.figure.Figure:
    """Build a static Matplotlib figure of temperature versus time.

    Args:
        result: The simulation result to plot.
        theme: Color theme to apply.

    Returns:
        A Matplotlib :class:`~matplotlib.figure.Figure` with a single axes.
    """
    style = _resolve_theme(theme)
    figure, axes = plt.subplots(figsize=(8, 4.5), facecolor=style.figure_background)
    axes.plot(
        result.time,
        result.temperature,
        color=style.temperature_color,
        linewidth=2.2,
        label="Temperature",
    )
    axes.axhline(
        result.config.room_temperature,
        color=style.grid_color,
        linestyle="--",
        linewidth=1.2,
        label="Room temperature",
    )
    _style_matplotlib_axes(
        axes, style, "Reactor Temperature vs. Time", f"Temperature ({TEMPERATURE_UNITS})"
    )
    axes.legend(facecolor=style.axes_background, labelcolor=style.text_color, framealpha=0.6)
    figure.tight_layout()
    return figure


def create_combined_figure(
    result: SimulationResult, theme: GraphTheme = GraphTheme.DARK
) -> matplotlib.figure.Figure:
    """Build a dual-axis Matplotlib figure overlaying concentration and temperature.

    Args:
        result: The simulation result to plot.
        theme: Color theme to apply.

    Returns:
        A Matplotlib :class:`~matplotlib.figure.Figure` with two y-axes
        sharing a common time axis.
    """
    style = _resolve_theme(theme)
    figure, concentration_axes = plt.subplots(
        figsize=(9, 5), facecolor=style.figure_background
    )
    temperature_axes = concentration_axes.twinx()

    concentration_axes.plot(
        result.time,
        result.concentration,
        color=style.concentration_color,
        linewidth=2.2,
        label="Concentration",
    )
    temperature_axes.plot(
        result.time,
        result.temperature,
        color=style.temperature_color,
        linewidth=2.2,
        label="Temperature",
    )

    _style_matplotlib_axes(
        concentration_axes,
        style,
        "Combined Reactor Response",
        f"Concentration ({CONCENTRATION_UNITS})",
    )
    temperature_axes.set_ylabel(f"Temperature ({TEMPERATURE_UNITS})", color=style.text_color)
    temperature_axes.tick_params(colors=style.text_color)
    temperature_axes.spines["right"].set_color(style.grid_color)

    lines = concentration_axes.get_lines() + temperature_axes.get_lines()
    labels = [line.get_label() for line in lines]
    concentration_axes.legend(
        lines, labels, facecolor=style.axes_background, labelcolor=style.text_color, framealpha=0.6
    )

    figure.tight_layout()
    return figure


def matplotlib_figure_to_bytes(
    figure: matplotlib.figure.Figure, file_format: Literal["png", "pdf"]
) -> bytes:
    """Render a Matplotlib figure to an in-memory image buffer.

    Args:
        figure: The figure to export.
        file_format: Either ``"png"`` or ``"pdf"``.

    Returns:
        The rendered image content as raw bytes.

    Raises:
        ValueError: If ``file_format`` is not one of the supported values.
    """
    if file_format not in ("png", "pdf"):
        raise ValueError(f"Unsupported file_format {file_format!r}; expected 'png' or 'pdf'.")

    buffer = io.BytesIO()
    figure.savefig(
        buffer,
        format=file_format,
        facecolor=figure.get_facecolor(),
        bbox_inches="tight",
        dpi=200,
    )
    return buffer.getvalue()


def create_interactive_dashboard_figure(
    result: SimulationResult, theme: GraphTheme = GraphTheme.DARK
) -> go.Figure:
    """Build an interactive Plotly figure with dual y-axes.

    Combines concentration and temperature traces on a shared time axis
    with independent y-scales, giving users pan/zoom/hover exploration of
    the reactor trajectory.

    Args:
        result: The simulation result to plot.
        theme: Color theme to apply.

    Returns:
        A Plotly :class:`~plotly.graph_objects.Figure` ready for
        ``st.plotly_chart``.
    """
    style = _resolve_theme(theme)
    figure = make_subplots(specs=[[{"secondary_y": True}]])

    figure.add_trace(
        go.Scatter(
            x=result.time,
            y=result.concentration,
            name="Concentration",
            mode="lines",
            line={"color": style.concentration_color, "width": 3},
            hovertemplate="t=%{x:.2f}s<br>C=%{y:.4f} mol/L<extra></extra>",
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Scatter(
            x=result.time,
            y=result.temperature,
            name="Temperature",
            mode="lines",
            line={"color": style.temperature_color, "width": 3},
            hovertemplate="t=%{x:.2f}s<br>T=%{y:.4f} K<extra></extra>",
        ),
        secondary_y=True,
    )

    figure.update_layout(
        template=style.template,
        title="Interactive Reactor Response",
        xaxis_title=f"Time ({TIME_UNITS})",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        hovermode="x unified",
        margin={"l": 60, "r": 60, "t": 60, "b": 50},
    )
    figure.update_yaxes(
        title_text=f"Concentration ({CONCENTRATION_UNITS})", secondary_y=False
    )
    figure.update_yaxes(title_text=f"Temperature ({TEMPERATURE_UNITS})", secondary_y=True)
    return figure


def create_overlay_comparison_figure(
    comparison_set: ComparisonSet,
    metric: Literal["concentration", "temperature"],
    theme: GraphTheme = GraphTheme.DARK,
) -> go.Figure:
    """Build an overlay Plotly figure comparing one metric across simulations.

    Args:
        comparison_set: The named collection of simulation results to
            overlay.
        metric: Which series to overlay -- ``"concentration"`` or
            ``"temperature"``.
        theme: Color theme to apply.

    Returns:
        A Plotly figure with one trace per entry in ``comparison_set``.

    Raises:
        ValueError: If ``metric`` is not a supported value.
    """
    if metric not in ("concentration", "temperature"):
        raise ValueError(
            f"Unsupported metric {metric!r}; expected 'concentration' or 'temperature'."
        )

    style = _resolve_theme(theme)
    y_label, units = (
        (f"Concentration ({CONCENTRATION_UNITS})", CONCENTRATION_UNITS)
        if metric == "concentration"
        else (f"Temperature ({TEMPERATURE_UNITS})", TEMPERATURE_UNITS)
    )

    figure = go.Figure()
    for index, (label, result) in enumerate(comparison_set):
        series = result.concentration if metric == "concentration" else result.temperature
        color = _OVERLAY_PALETTE[index % len(_OVERLAY_PALETTE)]
        figure.add_trace(
            go.Scatter(
                x=result.time,
                y=series,
                name=label,
                mode="lines",
                line={"color": color, "width": 2.5},
                hovertemplate=f"t=%{{x:.2f}}s<br>{label}: %{{y:.4f}} {units}<extra></extra>",
            )
        )

    figure.update_layout(
        template=style.template,
        title=f"Overlay Comparison -- {y_label}",
        xaxis_title=f"Time ({TIME_UNITS})",
        yaxis_title=y_label,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
        hovermode="x unified",
        margin={"l": 60, "r": 60, "t": 60, "b": 50},
    )
    return figure


def create_sensitivity_figure(
    sensitivity_runs: list[SensitivityRun],
    metric: Literal[
        "final_concentration",
        "maximum_temperature",
        "reaction_completion_percent",
        "temperature_rise",
    ] = "maximum_temperature",
    theme: GraphTheme = GraphTheme.DARK,
) -> go.Figure:
    """Build a Plotly figure showing how an output metric responds to a swept parameter.

    Args:
        sensitivity_runs: Ordered results from
            :func:`simulation.run_sensitivity_analysis`.
        metric: Which :class:`~models.SimulationResult` property to plot on
            the y-axis.
        theme: Color theme to apply.

    Returns:
        A Plotly line-and-marker figure of ``metric`` versus the swept
        parameter value.

    Raises:
        ValueError: If ``sensitivity_runs`` is empty.
    """
    if not sensitivity_runs:
        raise ValueError("sensitivity_runs must contain at least one entry.")

    style = _resolve_theme(theme)
    parameter_name = sensitivity_runs[0].parameter_name
    parameter_values = [run.parameter_value for run in sensitivity_runs]
    metric_values = [getattr(run.result, metric) for run in sensitivity_runs]

    figure = go.Figure(
        data=go.Scatter(
            x=parameter_values,
            y=metric_values,
            mode="lines+markers",
            line={"color": style.concentration_color, "width": 2.5},
            marker={"size": 9},
        )
    )
    figure.update_layout(
        template=style.template,
        title=f"Sensitivity of {metric.replace('_', ' ').title()} to {parameter_name}",
        xaxis_title=parameter_name.replace("_", " ").title(),
        yaxis_title=metric.replace("_", " ").title(),
        margin={"l": 60, "r": 40, "t": 60, "b": 50},
    )
    return figure


def create_animated_figure(
    result: SimulationResult,
    metric: Literal["concentration", "temperature"],
    theme: GraphTheme = GraphTheme.DARK,
    number_of_frames: int = 60,
) -> go.Figure:
    """Build an animated Plotly figure that traces a curve over simulated time.

    Produces a play/pause-controlled animation revealing the concentration
    or temperature curve progressively, which is useful for presentations
    and classroom demonstrations of reactor dynamics.

    Args:
        result: The simulation result to animate.
        metric: Which series to animate -- ``"concentration"`` or
            ``"temperature"``.
        theme: Color theme to apply.
        number_of_frames: Number of animation frames to generate. Higher
            values give a smoother animation at the cost of a larger
            figure payload.

    Returns:
        A Plotly figure with an animation frame sequence and play/pause
        buttons.

    Raises:
        ValueError: If ``metric`` is unsupported or ``number_of_frames`` is
            not positive.
    """
    if metric not in ("concentration", "temperature"):
        raise ValueError(
            f"Unsupported metric {metric!r}; expected 'concentration' or 'temperature'."
        )
    if number_of_frames <= 0:
        raise ValueError(f"number_of_frames must be positive, got {number_of_frames}.")

    style = _resolve_theme(theme)
    series = result.concentration if metric == "concentration" else result.temperature
    color = style.concentration_color if metric == "concentration" else style.temperature_color
    y_label = (
        f"Concentration ({CONCENTRATION_UNITS})"
        if metric == "concentration"
        else f"Temperature ({TEMPERATURE_UNITS})"
    )

    total_points = len(result.time)
    frame_indices = sorted(
        set(
            int(round(i))
            for i in [
                (total_points - 1) * (frame / (number_of_frames - 1))
                for frame in range(number_of_frames)
            ]
        )
    )

    frames = [
        go.Frame(
            data=[
                go.Scatter(
                    x=result.time[: index + 1],
                    y=series[: index + 1],
                    mode="lines",
                    line={"color": color, "width": 3},
                )
            ],
            name=str(index),
        )
        for index in frame_indices
    ]

    figure = go.Figure(
        data=[
            go.Scatter(
                x=result.time[:1],
                y=series[:1],
                mode="lines",
                line={"color": color, "width": 3},
            )
        ],
        frames=frames,
    )
    figure.update_layout(
        template=style.template,
        title=f"Animated {metric.title()} Curve",
        xaxis={"title": f"Time ({TIME_UNITS})", "range": [result.time.min(), result.time.max()]},
        yaxis={"title": y_label, "range": [series.min() * 0.95, series.max() * 1.05]},
        margin={"l": 60, "r": 40, "t": 60, "b": 50},
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 40, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                            },
                        ],
                    },
                ],
            }
        ],
    )
    return figure
