"""Tests for :mod:`simulation`: the ODE right-hand side and solve_ivp wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from config import DEFAULT_CONFIG, ReactorConfig
from constants import SolverMethod
from models import SimulationResult
from simulation import (
    reactor_ode_system,
    run_comparison,
    run_sensitivity_analysis,
    run_simulation,
)


class TestReactorOdeSystem:
    """Direct checks of the governing-equation right-hand side."""

    def test_concentration_derivative_is_first_order(self) -> None:
        derivative = reactor_ode_system(0.0, [2.0, 300.0], 0.1, 5.0, 0.02, 298.15)
        assert derivative[0] == pytest.approx(-0.2)

    def test_temperature_derivative_combines_generation_and_cooling(self) -> None:
        derivative = reactor_ode_system(0.0, [1.0, 300.0], 0.1, 5.0, 0.02, 298.15)
        expected = 5.0 * 1.0 - 0.02 * (300.0 - 298.15)
        assert derivative[1] == pytest.approx(expected)

    def test_zero_concentration_gives_pure_cooling(self) -> None:
        derivative = reactor_ode_system(0.0, [0.0, 310.0], 0.1, 5.0, 0.02, 298.15)
        assert derivative[0] == pytest.approx(0.0)
        assert derivative[1] == pytest.approx(-0.02 * (310.0 - 298.15))

    def test_at_room_temperature_no_cooling_term(self) -> None:
        derivative = reactor_ode_system(0.0, [1.0, 298.15], 0.1, 5.0, 0.02, 298.15)
        assert derivative[1] == pytest.approx(5.0)


class TestRunSimulation:
    """End-to-end integration behavior via solve_ivp."""

    def test_returns_simulation_result(self, default_config: ReactorConfig) -> None:
        result = run_simulation(default_config)
        assert isinstance(result, SimulationResult)
        assert result.solver_success is True

    def test_output_arrays_have_requested_length(self, default_config: ReactorConfig) -> None:
        result = run_simulation(default_config)
        assert len(result.time) == default_config.number_of_points
        assert len(result.concentration) == default_config.number_of_points
        assert len(result.temperature) == default_config.number_of_points

    def test_concentration_starts_at_initial_value(self, default_config: ReactorConfig) -> None:
        result = run_simulation(default_config)
        assert result.concentration[0] == pytest.approx(default_config.initial_concentration)

    def test_temperature_starts_at_initial_value(self, default_config: ReactorConfig) -> None:
        result = run_simulation(default_config)
        assert result.temperature[0] == pytest.approx(default_config.initial_temperature)

    def test_concentration_is_monotonically_non_increasing(
        self, default_config: ReactorConfig
    ) -> None:
        result = run_simulation(default_config)
        assert np.all(np.diff(result.concentration) <= 1.0e-9)

    def test_concentration_never_goes_negative(self, default_config: ReactorConfig) -> None:
        result = run_simulation(default_config)
        assert np.all(result.concentration >= -1.0e-6)

    def test_invalid_config_raises_value_error(self) -> None:
        invalid_config = DEFAULT_CONFIG.with_overrides(initial_concentration=-1.0)
        with pytest.raises(ValueError):
            run_simulation(invalid_config)

    def test_time_span_matches_configured_duration(self, default_config: ReactorConfig) -> None:
        result = run_simulation(default_config)
        assert result.time[0] == pytest.approx(0.0)
        assert result.time[-1] == pytest.approx(default_config.simulation_time)

    @pytest.mark.parametrize("solver", list(SolverMethod))
    def test_every_solver_method_converges(self, solver: SolverMethod) -> None:
        config = DEFAULT_CONFIG.with_overrides(solver=solver)
        result = run_simulation(config)
        assert result.solver_success is True

    def test_solvers_agree_within_tolerance(self) -> None:
        reference = run_simulation(DEFAULT_CONFIG.with_overrides(solver=SolverMethod.RK45))
        alternative = run_simulation(DEFAULT_CONFIG.with_overrides(solver=SolverMethod.DOP853))
        assert reference.final_concentration == pytest.approx(
            alternative.final_concentration, rel=1.0e-3
        )
        assert reference.maximum_temperature == pytest.approx(
            alternative.maximum_temperature, rel=1.0e-3
        )

    def test_runtime_is_recorded_and_non_negative(self, default_config: ReactorConfig) -> None:
        result = run_simulation(default_config)
        assert result.runtime_seconds >= 0.0

    def test_function_evaluation_count_is_positive(self, default_config: ReactorConfig) -> None:
        result = run_simulation(default_config)
        assert result.number_of_function_evaluations > 0


class TestRunSensitivityAnalysis:
    """One-at-a-time parameter sweep behavior."""

    def test_returns_one_run_per_value(self, default_config: ReactorConfig) -> None:
        runs = run_sensitivity_analysis(default_config, "reaction_rate", [0.01, 0.05, 0.1])
        assert len(runs) == 3

    def test_runs_preserve_input_order(self, default_config: ReactorConfig) -> None:
        values = [0.01, 0.05, 0.1]
        runs = run_sensitivity_analysis(default_config, "reaction_rate", values)
        assert [run.parameter_value for run in runs] == values

    def test_higher_reaction_rate_increases_conversion(self, default_config: ReactorConfig) -> None:
        runs = run_sensitivity_analysis(default_config, "reaction_rate", [0.01, 0.5])
        assert runs[1].result.reaction_completion_percent > runs[0].result.reaction_completion_percent

    def test_unknown_parameter_name_raises_attribute_error(
        self, default_config: ReactorConfig
    ) -> None:
        with pytest.raises(AttributeError):
            run_sensitivity_analysis(default_config, "not_a_real_field", [1.0, 2.0])


class TestRunComparison:
    """Multi-configuration batch execution for overlay comparisons."""

    def test_returns_one_result_per_label(self, default_config: ReactorConfig) -> None:
        configs = {
            "Baseline": default_config,
            "Faster": default_config.with_overrides(reaction_rate=0.5),
        }
        comparison = run_comparison(configs)
        assert len(comparison) == 2

    def test_labels_are_preserved(self, default_config: ReactorConfig) -> None:
        configs = {"Baseline": default_config}
        comparison = run_comparison(configs)
        labels = [label for label, _ in comparison]
        assert labels == ["Baseline"]
