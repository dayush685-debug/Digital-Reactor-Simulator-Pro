"""Numerical simulation engine for the exothermic reactor digital twin.

This module owns the only two things a simulation engine should own: the
right-hand side of the ODE system, and the orchestration required to solve
it with :func:`scipy.integrate.solve_ivp` and package the result. It knows
nothing about Streamlit, Matplotlib, or file I/O -- those concerns live in
:mod:`app`, :mod:`plots`, and :mod:`utils` respectively, which keeps the
numerical core trivially unit-testable.

Mathematical model
-------------------
The reactor is modeled as a well-mixed batch vessel undergoing a first-order
exothermic reaction with Newtonian cooling to the surroundings::

    dC/dt = -k * C
    dT/dt = alpha * C - beta * (T - T_room)

where ``C`` is reactant concentration (mol/L), ``T`` is reactor temperature
(K), ``k`` is the first-order rate constant (1/s), ``alpha`` converts
reacted concentration into a temperature rise rate (K*L/mol/s), and ``beta``
is the heat-transfer (Newtonian cooling) coefficient (1/s).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.integrate import solve_ivp

from config import ReactorConfig
from constants import DEFAULT_ABSOLUTE_TOLERANCE, DEFAULT_RELATIVE_TOLERANCE
from logger import get_logger
from models import ComparisonSet, SensitivityRun, SimulationResult
from utils import PerformanceTimer

_LOGGER = get_logger(__name__)


class SimulationError(RuntimeError):
    """Raised when the ODE integration cannot produce a usable solution.

    This is distinct from an invalid :class:`~config.ReactorConfig` (which
    raises :class:`ValueError` from :meth:`~config.ReactorConfig.validate`);
    it signals that the *inputs* were valid but the *solver itself* failed
    to converge or was rejected by SciPy.
    """


def reactor_ode_system(
    time: float,
    state: npt.NDArray[np.float64],
    reaction_rate: float,
    heat_release_coefficient: float,
    heat_transfer_coefficient: float,
    room_temperature: float,
) -> list[float]:
    """Evaluate the right-hand side of the coupled reactor ODE system.

    Implements::

        dC/dt = -k * C
        dT/dt = alpha * C - beta * (T - T_room)

    Args:
        time: Current simulation time (s). Unused in this autonomous
            (time-invariant) system but required by the ``solve_ivp``
            calling convention.
        state: Current state vector ``[C, T]`` (concentration in mol/L,
            temperature in K).
        reaction_rate: First-order rate constant ``k`` (1/s).
        heat_release_coefficient: Coefficient ``alpha`` (K*L/mol/s).
        heat_transfer_coefficient: Coefficient ``beta`` (1/s).
        room_temperature: Ambient/coolant temperature ``T_room`` (K).

    Returns:
        The derivative vector ``[dC/dt, dT/dt]``.

    Example:
        >>> reactor_ode_system(0.0, [1.0, 300.0], 0.1, 5.0, 0.02, 298.15)
        [-0.1, 4.962999999999999]
    """
    concentration, temperature = state
    d_concentration_dt = -reaction_rate * concentration
    d_temperature_dt = heat_release_coefficient * concentration - (
        heat_transfer_coefficient * (temperature - room_temperature)
    )
    return [d_concentration_dt, d_temperature_dt]


def run_simulation(config: ReactorConfig) -> SimulationResult:
    """Integrate the reactor ODE system for the given configuration.

    Validates the configuration, builds the time grid, invokes
    :func:`scipy.integrate.solve_ivp` with the solver named in
    ``config.solver``, and packages the outcome into a
    :class:`~models.SimulationResult`.

    Args:
        config: The reactor configuration to simulate.

    Returns:
        A populated :class:`~models.SimulationResult`.

    Raises:
        ValueError: If ``config`` fails validation (see
            :meth:`~config.ReactorConfig.validate`).
        SimulationError: If SciPy's integrator fails to produce a solution
            (raises internally or reports ``success=False``).

    Example:
        >>> from config import DEFAULT_CONFIG
        >>> result = run_simulation(DEFAULT_CONFIG)
        >>> result.solver_success
        True
    """
    config.validate()

    initial_state = [config.initial_concentration, config.initial_temperature]
    time_span = (0.0, config.simulation_time)
    time_eval = np.linspace(0.0, config.simulation_time, config.number_of_points)

    _LOGGER.info(
        "Simulation started: reactor=%r solver=%s k=%.6g alpha=%.6g "
        "beta=%.6g C0=%.6g T0=%.6g T_room=%.6g t_end=%.6g points=%d",
        config.name,
        config.solver.value,
        config.reaction_rate,
        config.heat_release_coefficient,
        config.heat_transfer_coefficient,
        config.initial_concentration,
        config.initial_temperature,
        config.room_temperature,
        config.simulation_time,
        config.number_of_points,
    )

    try:
        with PerformanceTimer() as timer:
            solution = solve_ivp(
                fun=reactor_ode_system,
                t_span=time_span,
                y0=initial_state,
                method=config.solver.value,
                t_eval=time_eval,
                args=(
                    config.reaction_rate,
                    config.heat_release_coefficient,
                    config.heat_transfer_coefficient,
                    config.room_temperature,
                ),
                rtol=DEFAULT_RELATIVE_TOLERANCE,
                atol=DEFAULT_ABSOLUTE_TOLERANCE,
            )
    except Exception as exc:  # noqa: BLE001 - re-raised as a domain error
        _LOGGER.exception("Simulation raised an exception for reactor %r", config.name)
        raise SimulationError(
            f"solve_ivp raised an exception for solver "
            f"{config.solver.value!r}: {exc}"
        ) from exc

    if not solution.success:
        _LOGGER.error(
            "Simulation failed to converge for reactor %r: %s",
            config.name,
            solution.message,
        )
        raise SimulationError(
            f"solve_ivp did not converge for solver "
            f"{config.solver.value!r}: {solution.message}"
        )

    _LOGGER.info(
        "Simulation finished: reactor=%r runtime=%.6fs nfev=%d success=%s",
        config.name,
        timer.elapsed_seconds,
        solution.nfev,
        solution.success,
    )

    return SimulationResult(
        time=solution.t,
        concentration=solution.y[0],
        temperature=solution.y[1],
        config=config,
        solver_success=bool(solution.success),
        solver_message=str(solution.message),
        runtime_seconds=timer.elapsed_seconds,
        number_of_function_evaluations=int(solution.nfev),
    )


def run_sensitivity_analysis(
    base_config: ReactorConfig,
    parameter_name: str,
    parameter_values: list[float],
) -> list[SensitivityRun]:
    """Run a one-at-a-time sensitivity sweep over a single parameter.

    Args:
        base_config: The baseline configuration; all fields except
            ``parameter_name`` are held constant across the sweep.
        parameter_name: Name of the :class:`~config.ReactorConfig` field to
            vary (e.g. ``"reaction_rate"``).
        parameter_values: The sequence of values to substitute for
            ``parameter_name``, one simulation per value.

    Returns:
        One :class:`~models.SensitivityRun` per entry in
        ``parameter_values`, in the same order.

    Raises:
        AttributeError: If ``parameter_name`` is not a field of
            :class:`~config.ReactorConfig`.
        ValueError: If any generated configuration fails validation.

    Example:
        >>> from config import DEFAULT_CONFIG
        >>> runs = run_sensitivity_analysis(
        ...     DEFAULT_CONFIG, "reaction_rate", [0.02, 0.05, 0.08]
        ... )
        >>> len(runs)
        3
    """
    if not hasattr(base_config, parameter_name):
        raise AttributeError(
            f"ReactorConfig has no field named {parameter_name!r}."
        )

    _LOGGER.info(
        "Sensitivity analysis started: parameter=%s values=%s",
        parameter_name,
        parameter_values,
    )

    sensitivity_runs: list[SensitivityRun] = []
    for value in parameter_values:
        varied_config = base_config.with_overrides(**{parameter_name: value})
        result = run_simulation(varied_config)
        sensitivity_runs.append(
            SensitivityRun(
                parameter_name=parameter_name,
                parameter_value=value,
                result=result,
            )
        )

    _LOGGER.info("Sensitivity analysis finished: %d runs completed", len(sensitivity_runs))
    return sensitivity_runs


def run_comparison(configs: dict[str, ReactorConfig]) -> ComparisonSet:
    """Simulate multiple reactor configurations for side-by-side comparison.

    Args:
        configs: Mapping of a display label to the :class:`~config.ReactorConfig`
            to simulate under that label.

    Returns:
        A :class:`~models.ComparisonSet` containing one
        :class:`~models.SimulationResult` per input label.

    Example:
        >>> from config import REACTOR_PRESETS
        >>> labeled = {
        ...     preset.value: cfg for preset, cfg in REACTOR_PRESETS.items()
        ... }
        >>> comparison = run_comparison(labeled)
        >>> len(comparison) == len(labeled)
        True
    """
    comparison_set = ComparisonSet()
    for label, config in configs.items():
        comparison_set.add(label, run_simulation(config))
    return comparison_set
