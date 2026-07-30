"""Tests for :mod:`utils`: timing, random generation, export, and reporting helpers."""

from __future__ import annotations

import time

import pandas as pd
import pytest

from config import DEFAULT_CONFIG
from models import SimulationResult
from utils import (
    PerformanceTimer,
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    format_duration,
    generate_engineering_report,
    generate_random_reactor_config,
    simulation_result_to_dataframe,
)


class TestPerformanceTimer:
    """Behavior of the elapsed-time context manager."""

    def test_elapsed_seconds_is_zero_before_use(self) -> None:
        timer = PerformanceTimer()
        assert timer.elapsed_seconds == 0.0

    def test_elapsed_seconds_is_positive_after_use(self) -> None:
        with PerformanceTimer() as timer:
            time.sleep(0.01)
        assert timer.elapsed_seconds > 0.0

    def test_elapsed_seconds_reflects_sleep_duration_approximately(self) -> None:
        with PerformanceTimer() as timer:
            time.sleep(0.02)
        assert timer.elapsed_seconds >= 0.02


class TestFormatDuration:
    """String formatting of durations across unit ranges."""

    def test_microsecond_range(self) -> None:
        assert "microseconds" in format_duration(0.0001)

    def test_millisecond_range(self) -> None:
        assert "ms" in format_duration(0.05)

    def test_second_range(self) -> None:
        assert format_duration(2.5).endswith("s")
        assert "ms" not in format_duration(2.5)


class TestGenerateRandomReactorConfig:
    """Random scenario generation used by the 'Random Reactor' bonus feature."""

    def test_generated_config_is_valid(self) -> None:
        config = generate_random_reactor_config(random_seed=1)
        config.validate()  # should not raise

    def test_same_seed_gives_same_config(self) -> None:
        first = generate_random_reactor_config(random_seed=7)
        second = generate_random_reactor_config(random_seed=7)
        assert first == second

    def test_different_seeds_give_different_configs(self) -> None:
        first = generate_random_reactor_config(random_seed=1)
        second = generate_random_reactor_config(random_seed=2)
        assert first != second

    def test_custom_name_is_applied(self) -> None:
        config = generate_random_reactor_config(name="Test Scenario", random_seed=3)
        assert config.name == "Test Scenario"


class TestExportHelpers:
    """Tabular export functions used by the dashboard's download buttons."""

    @pytest.fixture
    def sample_result(self) -> SimulationResult:
        from simulation import run_simulation

        return run_simulation(DEFAULT_CONFIG)

    def test_dataframe_has_expected_columns(self, sample_result: SimulationResult) -> None:
        dataframe = simulation_result_to_dataframe(sample_result)
        assert list(dataframe.columns) == [
            "time_s",
            "concentration_mol_l",
            "temperature_k",
        ]

    def test_dataframe_row_count_matches_result(self, sample_result: SimulationResult) -> None:
        dataframe = simulation_result_to_dataframe(sample_result)
        assert len(dataframe) == len(sample_result.time)

    def test_csv_bytes_round_trip(self, sample_result: SimulationResult) -> None:
        dataframe = simulation_result_to_dataframe(sample_result)
        csv_bytes = dataframe_to_csv_bytes(dataframe)
        assert isinstance(csv_bytes, bytes)
        assert csv_bytes.startswith(b"time_s")

    def test_excel_bytes_are_nonempty(self, sample_result: SimulationResult) -> None:
        dataframe = simulation_result_to_dataframe(sample_result)
        excel_bytes = dataframe_to_excel_bytes(dataframe)
        assert isinstance(excel_bytes, bytes)
        assert len(excel_bytes) > 0

    def test_excel_bytes_are_readable_back_into_dataframe(
        self, sample_result: SimulationResult, tmp_path
    ) -> None:
        dataframe = simulation_result_to_dataframe(sample_result)
        excel_bytes = dataframe_to_excel_bytes(dataframe)
        excel_path = tmp_path / "roundtrip.xlsx"
        excel_path.write_bytes(excel_bytes)
        reloaded = pd.read_excel(excel_path)
        assert len(reloaded) == len(dataframe)


class TestGenerateEngineeringReport:
    """Textual report composition."""

    @pytest.fixture
    def sample_result(self) -> SimulationResult:
        from simulation import run_simulation

        return run_simulation(DEFAULT_CONFIG)

    def test_report_contains_title(self, sample_result: SimulationResult) -> None:
        report = generate_engineering_report(sample_result)
        assert "REACTOR ENGINEERING REPORT" in report

    def test_report_contains_governing_equations(self, sample_result: SimulationResult) -> None:
        report = generate_engineering_report(sample_result)
        assert "dC/dt" in report
        assert "dT/dt" in report

    def test_report_contains_key_metrics(self, sample_result: SimulationResult) -> None:
        report = generate_engineering_report(sample_result)
        assert "Final concentration" in report
        assert "Maximum temperature" in report
        assert "Reaction completion" in report

    def test_report_contains_reactor_name(self, sample_result: SimulationResult) -> None:
        report = generate_engineering_report(sample_result)
        assert sample_result.config.name in report
