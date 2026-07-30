"""Tests for :mod:`models`: SimulationResult, SensitivityRun, and ComparisonSet."""

from __future__ import annotations

import numpy as np
import pytest

from config import ReactorConfig
from models import ComparisonSet, SensitivityRun, SimulationResult


def _make_result(
    concentration: np.ndarray, temperature: np.ndarray, config: ReactorConfig
) -> SimulationResult:
    """Build a SimulationResult directly, bypassing the solver, for pure unit tests."""
    time = np.linspace(0.0, config.simulation_time, len(concentration))
    return SimulationResult(
        time=time,
        concentration=concentration,
        temperature=temperature,
        config=config,
        solver_success=True,
        solver_message="ok",
        runtime_seconds=0.01,
        number_of_function_evaluations=42,
    )


class TestSimulationResultProperties:
    """Derived-metric properties computed from raw solver arrays."""

    def test_final_concentration_is_last_value(self) -> None:
        config = ReactorConfig(initial_concentration=1.0)
        result = _make_result(
            np.array([1.0, 0.7, 0.4]), np.array([300.0, 310.0, 305.0]), config
        )
        assert result.final_concentration == pytest.approx(0.4)

    def test_maximum_temperature_is_peak_value(self) -> None:
        config = ReactorConfig(initial_concentration=1.0)
        result = _make_result(
            np.array([1.0, 0.7, 0.4]), np.array([300.0, 325.0, 305.0]), config
        )
        assert result.maximum_temperature == pytest.approx(325.0)

    def test_peak_temperature_time_matches_argmax(self) -> None:
        config = ReactorConfig(initial_concentration=1.0, simulation_time=20.0)
        result = _make_result(
            np.array([1.0, 0.7, 0.4, 0.2]),
            np.array([300.0, 325.0, 340.0, 305.0]),
            config,
        )
        expected_time = result.time[2]
        assert result.peak_temperature_time == pytest.approx(expected_time)

    def test_reaction_completion_percent_full_conversion(self) -> None:
        config = ReactorConfig(initial_concentration=1.0)
        result = _make_result(
            np.array([1.0, 0.5, 0.0]), np.array([300.0, 310.0, 300.0]), config
        )
        assert result.reaction_completion_percent == pytest.approx(100.0)

    def test_reaction_completion_percent_no_conversion(self) -> None:
        config = ReactorConfig(initial_concentration=1.0)
        result = _make_result(
            np.array([1.0, 1.0, 1.0]), np.array([300.0, 300.0, 300.0]), config
        )
        assert result.reaction_completion_percent == pytest.approx(0.0)

    def test_is_reaction_complete_true_above_threshold(self) -> None:
        config = ReactorConfig(initial_concentration=1.0)
        result = _make_result(
            np.array([1.0, 0.5, 0.001]), np.array([300.0, 310.0, 300.0]), config
        )
        assert result.is_reaction_complete is True

    def test_is_reaction_complete_false_below_threshold(self) -> None:
        config = ReactorConfig(initial_concentration=1.0)
        result = _make_result(
            np.array([1.0, 0.9, 0.8]), np.array([300.0, 305.0, 302.0]), config
        )
        assert result.is_reaction_complete is False

    def test_temperature_rise_relative_to_initial_temperature(self) -> None:
        config = ReactorConfig(initial_concentration=1.0, initial_temperature=300.0)
        result = _make_result(
            np.array([1.0, 0.5, 0.2]), np.array([300.0, 330.0, 320.0]), config
        )
        assert result.temperature_rise == pytest.approx(30.0)

    def test_to_summary_dict_contains_expected_keys(self) -> None:
        config = ReactorConfig(initial_concentration=1.0)
        result = _make_result(
            np.array([1.0, 0.5, 0.2]), np.array([300.0, 330.0, 320.0]), config
        )
        summary = result.to_summary_dict()
        expected_keys = {
            "reactor_name",
            "solver",
            "final_concentration_mol_l",
            "maximum_temperature_k",
            "peak_temperature_time_s",
            "reaction_completion_percent",
            "temperature_rise_k",
            "simulation_time_s",
            "runtime_seconds",
            "function_evaluations",
            "solver_success",
        }
        assert expected_keys.issubset(summary.keys())


class TestSensitivityRun:
    """Container correctness for a single sensitivity sweep row."""

    def test_stores_parameter_name_and_value(self) -> None:
        config = ReactorConfig(initial_concentration=1.0)
        result = _make_result(np.array([1.0, 0.5]), np.array([300.0, 305.0]), config)
        run = SensitivityRun(
            parameter_name="reaction_rate", parameter_value=0.05, result=result
        )
        assert run.parameter_name == "reaction_rate"
        assert run.parameter_value == pytest.approx(0.05)
        assert run.result is result


class TestComparisonSet:
    """Behavior of the labeled multi-result container."""

    def test_starts_empty(self) -> None:
        comparison = ComparisonSet()
        assert len(comparison) == 0

    def test_add_increases_length(self) -> None:
        config = ReactorConfig(initial_concentration=1.0)
        result = _make_result(np.array([1.0, 0.5]), np.array([300.0, 305.0]), config)
        comparison = ComparisonSet()
        comparison.add("Run A", result)
        assert len(comparison) == 1

    def test_iteration_yields_label_result_pairs(self) -> None:
        config = ReactorConfig(initial_concentration=1.0)
        result = _make_result(np.array([1.0, 0.5]), np.array([300.0, 305.0]), config)
        comparison = ComparisonSet()
        comparison.add("Run A", result)
        pairs = list(comparison)
        assert pairs == [("Run A", result)]
