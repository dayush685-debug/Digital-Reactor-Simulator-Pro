"""Reusable, framework-agnostic helper utilities.

This module intentionally has no dependency on Streamlit: everything here is
plain Python/NumPy/Pandas so it can be imported by the dashboard, the test
suite, or a future CLI/API front end without dragging in UI concerns. It
covers four responsibility areas:

* Performance timing (:class:`PerformanceTimer`).
* Random scenario generation (:func:`generate_random_reactor_config`).
* Tabular export helpers (:func:`simulation_result_to_dataframe`,
  :func:`dataframe_to_csv_bytes`, :func:`dataframe_to_excel_bytes`).
* Engineering report generation (:func:`generate_engineering_report`).
"""

from __future__ import annotations

import io
import random
import time
from types import TracebackType
from typing import Self

import pandas as pd

from config import ReactorConfig
from constants import (
    APP_NAME,
    APP_VERSION,
    CONCENTRATION_UNITS,
    MAX_REACTION_RATE,
    MIN_REACTION_RATE,
    TEMPERATURE_UNITS,
    TIME_UNITS,
)
from logger import get_logger
from models import SimulationResult

_LOGGER = get_logger(__name__)


class PerformanceTimer:
    """Context manager that measures wall-clock elapsed time.

    Wraps :func:`time.perf_counter` so callers get a high-resolution,
    monotonic timing measurement without repeating the start/stop
    bookkeeping at every call site.

    Attributes:
        elapsed_seconds: Duration of the ``with`` block, in seconds.
            ``0.0`` until the block has exited.

    Example:
        >>> with PerformanceTimer() as timer:
        ...     total = sum(range(1000))
        >>> timer.elapsed_seconds > 0
        True
    """

    def __init__(self) -> None:
        self.elapsed_seconds: float = 0.0
        self._start_time: float = 0.0

    def __enter__(self) -> Self:
        self._start_time = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.elapsed_seconds = time.perf_counter() - self._start_time


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as a human-readable string.

    Args:
        seconds: Duration to format. Must be non-negative.

    Returns:
        A string such as ``"842.3 microseconds"``, ``"12.4 ms"``, or
        ``"3.21 s"``, choosing the unit that keeps the mantissa readable.

    Example:
        >>> format_duration(0.0034)
        '3.400 ms'
    """
    if seconds < 1.0e-3:
        return f"{seconds * 1.0e6:.1f} microseconds"
    if seconds < 1.0:
        return f"{seconds * 1.0e3:.3f} ms"
    return f"{seconds:.3f} s"


def generate_random_reactor_config(
    name: str = "Randomly Generated Reactor",
    random_seed: int | None = None,
) -> ReactorConfig:
    """Create a randomized, physically valid :class:`ReactorConfig`.

    Powers the "Random Reactor Generator" bonus feature: every field is
    sampled from a range that is guaranteed to satisfy
    :meth:`ReactorConfig.validate`, so the result can be simulated
    immediately without further checks.

    Args:
        name: Display name assigned to the generated configuration.
        random_seed: Optional seed for reproducible generation. When
            ``None``, the module-level random state is used.

    Returns:
        A new, valid :class:`ReactorConfig` instance.

    Example:
        >>> config = generate_random_reactor_config(random_seed=42)
        >>> config.validate()  # does not raise
    """
    rng = random.Random(random_seed)
    room_temperature = rng.uniform(290.0, 305.0)
    config = ReactorConfig(
        reaction_rate=rng.uniform(MIN_REACTION_RATE * 100, MAX_REACTION_RATE * 0.1),
        heat_release_coefficient=rng.uniform(1.0, 30.0),
        heat_transfer_coefficient=rng.uniform(0.005, 0.10),
        initial_concentration=rng.uniform(0.2, 3.0),
        initial_temperature=room_temperature + rng.uniform(0.0, 40.0),
        room_temperature=room_temperature,
        simulation_time=rng.uniform(60.0, 900.0),
        number_of_points=rng.choice([250, 400, 500, 750, 1000]),
        name=name,
    )
    config.validate()
    _LOGGER.info("Generated random reactor configuration: %s", config)
    return config


def simulation_result_to_dataframe(result: SimulationResult) -> pd.DataFrame:
    """Convert a :class:`~models.SimulationResult` into a tidy DataFrame.

    Args:
        result: The simulation result to tabulate.

    Returns:
        A :class:`pandas.DataFrame` with columns ``time_s``,
        ``concentration_mol_l``, and ``temperature_k``, one row per
        simulated time point.

    Example:
        >>> df = simulation_result_to_dataframe(result)  # doctest: +SKIP
        >>> list(df.columns)  # doctest: +SKIP
        ['time_s', 'concentration_mol_l', 'temperature_k']
    """
    return pd.DataFrame(
        {
            "time_s": result.time,
            "concentration_mol_l": result.concentration,
            "temperature_k": result.temperature,
        }
    )


def dataframe_to_csv_bytes(dataframe: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 encoded CSV bytes.

    Args:
        dataframe: The tabular data to export.

    Returns:
        The CSV file content as raw bytes, ready to hand to a Streamlit
        ``download_button``.
    """
    return dataframe.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(dataframe: pd.DataFrame, sheet_name: str = "Simulation") -> bytes:
    """Serialize a DataFrame to an in-memory Excel (.xlsx) file.

    Args:
        dataframe: The tabular data to export.
        sheet_name: Name of the worksheet to write the data to.

    Returns:
        The XLSX file content as raw bytes, ready to hand to a Streamlit
        ``download_button``.

    Raises:
        ImportError: If no Excel engine (``openpyxl``) is installed.
    """
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        dataframe.to_excel(writer, index=False, sheet_name=sheet_name)
    return buffer.getvalue()


def generate_engineering_report(result: SimulationResult) -> str:
    """Compose a plain-text engineering report for a simulation result.

    The report summarizes the governing equations, the input parameters,
    the key computed metrics, and a short narrative interpretation, making
    it suitable for archival, export, or inclusion in an inspection binder.

    Args:
        result: The completed simulation result to report on.

    Returns:
        A formatted multi-line string containing the full report.

    Example:
        >>> report = generate_engineering_report(result)  # doctest: +SKIP
        >>> "REACTOR ENGINEERING REPORT" in report  # doctest: +SKIP
        True
    """
    config = result.config
    summary = result.to_summary_dict()

    if result.temperature_rise > 20.0:
        thermal_observation = (
            "The reactor exhibits a significant exotherm; the temperature "
            "rise exceeds 20 K above the initial condition. Cooling "
            "capacity should be reviewed if this scenario reflects actual "
            "operating conditions."
        )
    elif result.temperature_rise > 5.0:
        thermal_observation = (
            "The reactor shows a moderate exotherm, consistent with "
            "controlled first-order exothermic kinetics under adequate "
            "heat removal."
        )
    else:
        thermal_observation = (
            "The thermal response is mild; heat generation is largely "
            "offset by heat transfer to the surroundings throughout the "
            "simulated window."
        )

    if result.is_reaction_complete:
        completion_observation = (
            "The reaction reached effective completion within the "
            "simulated time horizon."
        )
    else:
        completion_observation = (
            "The reaction did not reach effective completion; extending "
            "the simulation time or increasing the reaction rate constant "
            "would drive further conversion."
        )

    lines = [
        "=" * 78,
        f"REACTOR ENGINEERING REPORT -- {APP_NAME} v{APP_VERSION}",
        "=" * 78,
        "",
        f"Reactor configuration : {config.name}",
        f"Solver method          : {config.solver.value} ({config.solver.description})",
        "",
        "-" * 78,
        "GOVERNING EQUATIONS",
        "-" * 78,
        "  Species balance   : dC/dt = -k * C",
        "  Energy balance    : dT/dt = alpha * C - beta * (T - T_room)",
        "",
        "-" * 78,
        "INPUT PARAMETERS",
        "-" * 78,
        f"  Reaction rate constant (k)        : {config.reaction_rate:.6g} 1/{TIME_UNITS}",
        f"  Heat release coefficient (alpha)  : {config.heat_release_coefficient:.6g} K*L/mol/{TIME_UNITS}",
        f"  Heat transfer coefficient (beta)  : {config.heat_transfer_coefficient:.6g} 1/{TIME_UNITS}",
        f"  Initial concentration (C0)        : {config.initial_concentration:.6g} {CONCENTRATION_UNITS}",
        f"  Initial temperature (T0)          : {config.initial_temperature:.6g} {TEMPERATURE_UNITS}",
        f"  Room / coolant temperature        : {config.room_temperature:.6g} {TEMPERATURE_UNITS}",
        f"  Simulation time span              : {config.simulation_time:.6g} {TIME_UNITS}",
        f"  Reported time points              : {config.number_of_points}",
        "",
        "-" * 78,
        "KEY RESULTS",
        "-" * 78,
        f"  Final concentration       : {summary['final_concentration_mol_l']:.6g} {CONCENTRATION_UNITS}",
        f"  Maximum temperature        : {summary['maximum_temperature_k']:.6g} {TEMPERATURE_UNITS}",
        f"  Temperature rise           : {summary['temperature_rise_k']:.6g} {TEMPERATURE_UNITS}",
        f"  Time of peak temperature   : {summary['peak_temperature_time_s']:.6g} {TIME_UNITS}",
        f"  Reaction completion        : {summary['reaction_completion_percent']:.2f} %",
        f"  Solver wall-clock runtime  : {summary['runtime_seconds']:.6g} s",
        f"  Right-hand-side evaluations: {summary['function_evaluations']}",
        f"  Solver reported success    : {summary['solver_success']}",
        "",
        "-" * 78,
        "OBSERVATIONS",
        "-" * 78,
        f"  {thermal_observation}",
        f"  {completion_observation}",
        "",
        "-" * 78,
        "ENGINEERING CONCLUSION",
        "-" * 78,
        (
            "  The simulation results are internally consistent with "
            "first-order exothermic reaction kinetics coupled to Newtonian "
            "cooling. Results should be validated against experimental or "
            "plant data before use in safety-critical decision making."
        ),
        "",
        "=" * 78,
    ]
    return "\n".join(lines)
