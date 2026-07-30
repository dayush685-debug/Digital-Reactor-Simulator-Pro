"""Tests for :mod:`plots`: Matplotlib and Plotly figure factories."""

from __future__ import annotations

import matplotlib.figure
import plotly.graph_objects as go
import pytest

from config import DEFAULT_CONFIG, REACTOR_PRESETS
from constants import GraphTheme
from models import ComparisonSet, SimulationResult
from plots import (
    create_animated_figure,
    create_combined_figure,
    create_concentration_figure,
    create_interactive_dashboard_figure,
    create_overlay_comparison_figure,
    create_sensitivity_figure,
    create_temperature_figure,
    matplotlib_figure_to_bytes,
)
from simulation import run_comparison, run_sensitivity_analysis, run_simulation


@pytest.fixture(scope="module")
def sample_result() -> SimulationResult:
    return run_simulation(DEFAULT_CONFIG)


@pytest.fixture(scope="module")
def comparison_set() -> ComparisonSet:
    labeled_configs = {preset.value: cfg for preset, cfg in REACTOR_PRESETS.items()}
    return run_comparison(labeled_configs)


class TestMatplotlibFigures:
    """Static figure factories used for the download-as-image feature."""

    @pytest.mark.parametrize("theme", [GraphTheme.DARK, GraphTheme.LIGHT])
    def test_concentration_figure_is_matplotlib_figure(
        self, sample_result: SimulationResult, theme: GraphTheme
    ) -> None:
        figure = create_concentration_figure(sample_result, theme)
        assert isinstance(figure, matplotlib.figure.Figure)

    @pytest.mark.parametrize("theme", [GraphTheme.DARK, GraphTheme.LIGHT])
    def test_temperature_figure_is_matplotlib_figure(
        self, sample_result: SimulationResult, theme: GraphTheme
    ) -> None:
        figure = create_temperature_figure(sample_result, theme)
        assert isinstance(figure, matplotlib.figure.Figure)

    def test_combined_figure_has_two_axes(self, sample_result: SimulationResult) -> None:
        figure = create_combined_figure(sample_result)
        assert len(figure.axes) == 2

    def test_figure_to_png_bytes(self, sample_result: SimulationResult) -> None:
        figure = create_concentration_figure(sample_result)
        png_bytes = matplotlib_figure_to_bytes(figure, "png")
        assert png_bytes.startswith(b"\x89PNG")

    def test_figure_to_pdf_bytes(self, sample_result: SimulationResult) -> None:
        figure = create_concentration_figure(sample_result)
        pdf_bytes = matplotlib_figure_to_bytes(figure, "pdf")
        assert pdf_bytes.startswith(b"%PDF")

    def test_unsupported_format_raises_value_error(self, sample_result: SimulationResult) -> None:
        figure = create_concentration_figure(sample_result)
        with pytest.raises(ValueError, match="Unsupported file_format"):
            matplotlib_figure_to_bytes(figure, "svg")  # type: ignore[arg-type]


class TestInteractiveDashboardFigure:
    """Plotly dual-axis interactive figure."""

    def test_returns_plotly_figure(self, sample_result: SimulationResult) -> None:
        figure = create_interactive_dashboard_figure(sample_result)
        assert isinstance(figure, go.Figure)

    def test_has_two_traces(self, sample_result: SimulationResult) -> None:
        figure = create_interactive_dashboard_figure(sample_result)
        assert len(figure.data) == 2


class TestOverlayComparisonFigure:
    """Multi-run overlay figure used by the preset comparison tab."""

    def test_one_trace_per_result(self, comparison_set: ComparisonSet) -> None:
        figure = create_overlay_comparison_figure(comparison_set, "concentration")
        assert len(figure.data) == len(comparison_set)

    def test_temperature_metric_supported(self, comparison_set: ComparisonSet) -> None:
        figure = create_overlay_comparison_figure(comparison_set, "temperature")
        assert isinstance(figure, go.Figure)

    def test_invalid_metric_raises_value_error(self, comparison_set: ComparisonSet) -> None:
        with pytest.raises(ValueError, match="Unsupported metric"):
            create_overlay_comparison_figure(comparison_set, "pressure")  # type: ignore[arg-type]


class TestSensitivityFigure:
    """Sensitivity-sweep line chart."""

    def test_returns_plotly_figure(self) -> None:
        runs = run_sensitivity_analysis(DEFAULT_CONFIG, "reaction_rate", [0.02, 0.05, 0.1])
        figure = create_sensitivity_figure(runs, "maximum_temperature")
        assert isinstance(figure, go.Figure)

    def test_empty_runs_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="at least one entry"):
            create_sensitivity_figure([], "maximum_temperature")


class TestAnimatedFigure:
    """Animated Plotly figure used for classroom-style demonstrations."""

    def test_returns_plotly_figure_with_frames(self, sample_result: SimulationResult) -> None:
        figure = create_animated_figure(sample_result, "concentration", number_of_frames=10)
        assert isinstance(figure, go.Figure)
        assert len(figure.frames) > 0

    def test_invalid_metric_raises_value_error(self, sample_result: SimulationResult) -> None:
        with pytest.raises(ValueError, match="Unsupported metric"):
            create_animated_figure(sample_result, "pressure")  # type: ignore[arg-type]

    def test_non_positive_frame_count_raises_value_error(
        self, sample_result: SimulationResult
    ) -> None:
        with pytest.raises(ValueError, match="number_of_frames"):
            create_animated_figure(sample_result, "temperature", number_of_frames=0)
