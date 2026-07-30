"""Tests for :mod:`config`: the ReactorConfig dataclass and reactor presets."""

from __future__ import annotations

import pytest

from config import DEFAULT_CONFIG, REACTOR_PRESETS, ReactorConfig
from constants import SolverMethod


class TestReactorConfigDefaults:
    """Tests covering the default configuration's shape and values."""

    def test_default_config_is_valid(self) -> None:
        DEFAULT_CONFIG.validate()

    def test_default_solver_is_rk45(self) -> None:
        assert DEFAULT_CONFIG.solver is SolverMethod.RK45

    def test_default_config_is_frozen(self) -> None:
        with pytest.raises(AttributeError):
            DEFAULT_CONFIG.reaction_rate = 0.5  # type: ignore[misc]


class TestWithOverrides:
    """Tests for the immutable-update helper."""

    def test_with_overrides_changes_only_targeted_field(self) -> None:
        modified = DEFAULT_CONFIG.with_overrides(initial_temperature=350.0)
        assert modified.initial_temperature == 350.0
        assert modified.reaction_rate == DEFAULT_CONFIG.reaction_rate

    def test_with_overrides_does_not_mutate_original(self) -> None:
        DEFAULT_CONFIG.with_overrides(initial_temperature=350.0)
        assert DEFAULT_CONFIG.initial_temperature == 300.0

    def test_with_overrides_can_change_solver(self) -> None:
        modified = DEFAULT_CONFIG.with_overrides(solver=SolverMethod.BDF)
        assert modified.solver is SolverMethod.BDF


class TestReactorConfigValidation:
    """Tests for the physical/numerical bounds enforced by validate()."""

    def test_negative_reaction_rate_rejected(self) -> None:
        config = DEFAULT_CONFIG.with_overrides(reaction_rate=-0.1)
        with pytest.raises(ValueError, match="reaction_rate"):
            config.validate()

    def test_negative_concentration_rejected(self) -> None:
        config = DEFAULT_CONFIG.with_overrides(initial_concentration=-1.0)
        with pytest.raises(ValueError, match="initial_concentration"):
            config.validate()

    def test_zero_concentration_rejected(self) -> None:
        config = DEFAULT_CONFIG.with_overrides(initial_concentration=0.0)
        with pytest.raises(ValueError, match="initial_concentration"):
            config.validate()

    def test_negative_simulation_time_rejected(self) -> None:
        config = DEFAULT_CONFIG.with_overrides(simulation_time=-10.0)
        with pytest.raises(ValueError, match="simulation_time"):
            config.validate()

    def test_negative_temperature_rejected(self) -> None:
        config = DEFAULT_CONFIG.with_overrides(initial_temperature=-5.0)
        with pytest.raises(ValueError, match="initial_temperature"):
            config.validate()

    def test_non_positive_heat_transfer_coefficient_rejected(self) -> None:
        config = DEFAULT_CONFIG.with_overrides(heat_transfer_coefficient=0.0)
        with pytest.raises(ValueError, match="heat_transfer_coefficient"):
            config.validate()

    def test_too_few_points_rejected(self) -> None:
        config = DEFAULT_CONFIG.with_overrides(number_of_points=1)
        with pytest.raises(ValueError, match="number_of_points"):
            config.validate()

    @pytest.mark.parametrize(
        "overrides",
        [
            {"reaction_rate": 0.01},
            {"initial_concentration": 2.5},
            {"simulation_time": 500.0},
            {"number_of_points": 1000},
        ],
    )
    def test_valid_overrides_pass_validation(self, overrides: dict[str, float]) -> None:
        config = DEFAULT_CONFIG.with_overrides(**overrides)
        config.validate()  # should not raise


class TestReactorPresets:
    """Every shipped preset must itself be a valid, simulatable configuration."""

    @pytest.mark.parametrize("preset", list(REACTOR_PRESETS))
    def test_preset_is_valid(self, preset: object) -> None:
        REACTOR_PRESETS[preset].validate()

    def test_presets_have_distinct_names(self) -> None:
        names = [cfg.name for cfg in REACTOR_PRESETS.values()]
        assert len(names) == len(set(names))

    def test_all_presets_are_reactor_config_instances(self) -> None:
        assert all(isinstance(cfg, ReactorConfig) for cfg in REACTOR_PRESETS.values())
