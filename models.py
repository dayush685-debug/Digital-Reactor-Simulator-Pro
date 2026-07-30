"""Domain models for reactor simulation inputs, outputs, and derived metrics.

These dataclasses form the typed contract between :mod:`simulation`,
:mod:`plots`, and :mod:`app`. Keeping them separate from ``simulation.py``
lets the numerical engine depend only on plain data structures, which makes
the module easy to unit test in isolation from Streamlit or plotting
concerns.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from config import ReactorConfig
from constants import REACTION_COMPLETE_FRACTION


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Immutable container for the numerical output of a reactor simulation.

    Attributes:
        time: Array of time points (s), shape ``(n,)``.
        concentration: Reactant concentration at each time point (mol/L),
            shape ``(n,)``.
        temperature: Reactor temperature at each time point (K), shape
            ``(n,)``.
        config: The :class:`~config.ReactorConfig` that produced this
            result, retained for traceability and report generation.
        solver_success: Whether the underlying ``solve_ivp`` call reported
            success.
        solver_message: Diagnostic message returned by the solver.
        runtime_seconds: Wall-clock time taken to perform the integration.
        number_of_function_evaluations: Count of right-hand-side
            evaluations performed by the solver, a proxy for computational
            cost.
    """

    time: npt.NDArray[np.float64]
    concentration: npt.NDArray[np.float64]
    temperature: npt.NDArray[np.float64]
    config: ReactorConfig
    solver_success: bool
    solver_message: str
    runtime_seconds: float
    number_of_function_evaluations: int

    @property
    def final_concentration(self) -> float:
        """Concentration at the last simulated time point (mol/L)."""
        return float(self.concentration[-1])

    @property
    def maximum_temperature(self) -> float:
        """Peak reactor temperature reached during the simulation (K)."""
        return float(np.max(self.temperature))

    @property
    def peak_temperature_time(self) -> float:
        """Time at which the peak temperature occurs (s)."""
        return float(self.time[int(np.argmax(self.temperature))])

    @property
    def reaction_completion_percent(self) -> float:
        """Percentage of the initial reactant that has been consumed.

        Computed as ``100 * (1 - C_final / C_initial)``, clipped to the
        ``[0, 100]`` range to guard against floating point overshoot for
        reactions that are essentially complete.
        """
        initial = self.config.initial_concentration
        if initial <= 0:
            return 0.0
        consumed_fraction = 1.0 - (self.final_concentration / initial)
        return float(np.clip(consumed_fraction * 100.0, 0.0, 100.0))

    @property
    def is_reaction_complete(self) -> bool:
        """Whether the reaction has consumed at least the completion threshold.

        The threshold is defined by
        :data:`~constants.REACTION_COMPLETE_FRACTION`.
        """
        initial = self.config.initial_concentration
        if initial <= 0:
            return True
        remaining_fraction = self.final_concentration / initial
        return remaining_fraction <= (1.0 - REACTION_COMPLETE_FRACTION)

    @property
    def temperature_rise(self) -> float:
        """Net temperature rise from initial to peak temperature (K)."""
        return self.maximum_temperature - self.config.initial_temperature

    def to_summary_dict(self) -> dict[str, float | str | bool]:
        """Collapse the result into a flat dictionary of headline metrics.

        Returns:
            A dictionary suitable for populating dashboard metric cards or
            serializing into an engineering report.
        """
        return {
            "reactor_name": self.config.name,
            "solver": self.config.solver.value,
            "final_concentration_mol_l": round(self.final_concentration, 6),
            "maximum_temperature_k": round(self.maximum_temperature, 4),
            "peak_temperature_time_s": round(self.peak_temperature_time, 4),
            "reaction_completion_percent": round(
                self.reaction_completion_percent, 2
            ),
            "temperature_rise_k": round(self.temperature_rise, 4),
            "simulation_time_s": self.config.simulation_time,
            "runtime_seconds": round(self.runtime_seconds, 6),
            "function_evaluations": self.number_of_function_evaluations,
            "solver_success": self.solver_success,
        }


@dataclass(slots=True)
class SensitivityRun:
    """One row of a sensitivity analysis sweep over a single parameter.

    Attributes:
        parameter_name: Name of the :class:`~config.ReactorConfig` field
            that was varied.
        parameter_value: The value assigned to that field for this run.
        result: The resulting :class:`SimulationResult`.
    """

    parameter_name: str
    parameter_value: float
    result: SimulationResult


@dataclass(slots=True)
class ComparisonSet:
    """A named collection of simulation results for overlay comparison.

    Attributes:
        results: Mapping of a display label to its
            :class:`SimulationResult`, used to drive overlay plots when the
            user compares multiple reactor configurations side by side.
    """

    results: dict[str, SimulationResult] = field(default_factory=dict)

    def add(self, label: str, result: SimulationResult) -> None:
        """Register a new result under the given label.

        Args:
            label: Display name for this run (e.g. a preset name).
            result: The simulation result to store.
        """
        self.results[label] = result

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self):
        return iter(self.results.items())
