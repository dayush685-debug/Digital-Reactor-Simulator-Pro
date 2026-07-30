"""Shared pytest fixtures for the Digital-Reactor-Simulator-Pro test suite."""

from __future__ import annotations

import pytest

from config import DEFAULT_CONFIG, ReactorConfig
from models import SimulationResult
from simulation import run_simulation


@pytest.fixture
def default_config() -> ReactorConfig:
    """Return the application's default reactor configuration."""
    return DEFAULT_CONFIG


@pytest.fixture
def default_result(default_config: ReactorConfig) -> SimulationResult:
    """Return the simulation result for the default reactor configuration."""
    return run_simulation(default_config)
