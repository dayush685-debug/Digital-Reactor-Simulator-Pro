"""User-tunable configuration for Digital-Reactor-Simulator-Pro.

This module centralizes every default value an engineer might reasonably
want to change between runs: kinetic parameters, initial conditions,
solver selection, and presentation preferences. It is the single source of
truth for defaults consumed by :mod:`app`, :mod:`simulation`, and
:mod:`plots`. Values that are physically or mathematically fixed (unit
strings, enums, numerical bounds) live in :mod:`constants` instead.

The module exposes:

* :class:`ReactorConfig` -- a dataclass describing one reactor scenario.
* :data:`DEFAULT_CONFIG` -- the application's default configuration.
* :data:`REACTOR_PRESETS` -- a mapping of :class:`~constants.ReactorPreset`
  to ready-made :class:`ReactorConfig` instances, used to power the
  "reactor presets" bonus feature in the dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from constants import (
    MAX_CONCENTRATION,
    MAX_NUMBER_OF_POINTS,
    MAX_REACTION_RATE,
    MAX_SIMULATION_TIME,
    MAX_TEMPERATURE_K,
    MIN_CONCENTRATION,
    MIN_NUMBER_OF_POINTS,
    MIN_REACTION_RATE,
    MIN_SIMULATION_TIME,
    MIN_TEMPERATURE_K,
    GraphTheme,
    ReactorPreset,
    SolverMethod,
)


@dataclass(frozen=True, slots=True)
class ReactorConfig:
    """Immutable description of a single reactor simulation scenario.

    All physical quantities use SI-adjacent engineering units: concentration
    in mol/L, temperature in Kelvin, and time in seconds. The dataclass is
    frozen so that a configuration object can be safely shared or cached
    without risk of accidental mutation; use :func:`dataclasses.replace`
    (or :meth:`with_overrides`) to derive a modified copy.

    Attributes:
        reaction_rate: First-order rate constant ``k`` in the concentration
            ODE ``dC/dt = -k * C`` (units: 1/s).
        heat_release_coefficient: Coefficient ``alpha`` translating reacted
            concentration into a temperature rise rate (units: K*L/mol/s).
        heat_transfer_coefficient: Coefficient ``beta`` governing Newtonian
            cooling toward room temperature (units: 1/s).
        initial_concentration: Concentration at ``t=0`` (mol/L).
        initial_temperature: Reactor temperature at ``t=0`` (K).
        room_temperature: Ambient/coolant temperature the reactor cools
            toward (K).
        simulation_time: Total simulated duration (s).
        number_of_points: Number of evenly spaced time points at which the
            solution is reported.
        solver: Integration method passed to ``scipy.integrate.solve_ivp``.
        graph_theme: Preferred color theme for generated figures.
        name: Human-readable label for this configuration.
    """

    reaction_rate: float = 0.05
    heat_release_coefficient: float = 5.0
    heat_transfer_coefficient: float = 0.02
    initial_concentration: float = 1.0
    initial_temperature: float = 300.0
    room_temperature: float = 298.15
    simulation_time: float = 300.0
    number_of_points: int = 500
    solver: SolverMethod = SolverMethod.RK45
    graph_theme: GraphTheme = GraphTheme.DARK
    name: str = "Custom Reactor"

    def with_overrides(self, **overrides: object) -> "ReactorConfig":
        """Return a new configuration with the given fields replaced.

        Args:
            **overrides: Field names and replacement values, matching the
                dataclass's attribute names.

        Returns:
            A new :class:`ReactorConfig` instance with the requested fields
            replaced and all others copied from ``self``.

        Example:
            >>> base = ReactorConfig()
            >>> hotter = base.with_overrides(initial_temperature=350.0)
            >>> hotter.initial_temperature
            350.0
        """
        return replace(self, **overrides)

    def validate(self) -> None:
        """Validate that all fields fall within physically sane bounds.

        Raises:
            ValueError: If any field violates its documented bound (see
                :mod:`constants` for the numerical limits enforced here).
        """
        if not (MIN_REACTION_RATE <= self.reaction_rate <= MAX_REACTION_RATE):
            raise ValueError(
                f"reaction_rate must be within "
                f"[{MIN_REACTION_RATE}, {MAX_REACTION_RATE}], got "
                f"{self.reaction_rate}."
            )
        if not (
            MIN_CONCENTRATION < self.initial_concentration <= MAX_CONCENTRATION
        ):
            raise ValueError(
                f"initial_concentration must be within "
                f"({MIN_CONCENTRATION}, {MAX_CONCENTRATION}], got "
                f"{self.initial_concentration}."
            )
        if not (MIN_TEMPERATURE_K <= self.room_temperature <= MAX_TEMPERATURE_K):
            raise ValueError(
                f"room_temperature must be within "
                f"[{MIN_TEMPERATURE_K}, {MAX_TEMPERATURE_K}], got "
                f"{self.room_temperature}."
            )
        if not (
            MIN_TEMPERATURE_K <= self.initial_temperature <= MAX_TEMPERATURE_K
        ):
            raise ValueError(
                f"initial_temperature must be within "
                f"[{MIN_TEMPERATURE_K}, {MAX_TEMPERATURE_K}], got "
                f"{self.initial_temperature}."
            )
        if not (MIN_SIMULATION_TIME <= self.simulation_time <= MAX_SIMULATION_TIME):
            raise ValueError(
                f"simulation_time must be within "
                f"[{MIN_SIMULATION_TIME}, {MAX_SIMULATION_TIME}], got "
                f"{self.simulation_time}."
            )
        if not (MIN_NUMBER_OF_POINTS <= self.number_of_points <= MAX_NUMBER_OF_POINTS):
            raise ValueError(
                f"number_of_points must be within "
                f"[{MIN_NUMBER_OF_POINTS}, {MAX_NUMBER_OF_POINTS}], got "
                f"{self.number_of_points}."
            )
        if self.heat_transfer_coefficient <= 0:
            raise ValueError(
                "heat_transfer_coefficient must be strictly positive, got "
                f"{self.heat_transfer_coefficient}."
            )


#: Application-wide default configuration, used when the dashboard first
#: loads and whenever the user presses "Reset".
DEFAULT_CONFIG: ReactorConfig = ReactorConfig()

#: Ready-made scenarios exposed through the Streamlit "Reactor Presets"
#: selector, keyed by :class:`~constants.ReactorPreset`.
REACTOR_PRESETS: dict[ReactorPreset, ReactorConfig] = {
    ReactorPreset.MILD_EXOTHERMIC: ReactorConfig(
        reaction_rate=0.03,
        heat_release_coefficient=3.0,
        heat_transfer_coefficient=0.03,
        initial_concentration=1.0,
        initial_temperature=300.0,
        room_temperature=298.15,
        simulation_time=300.0,
        number_of_points=500,
        solver=SolverMethod.RK45,
        name=ReactorPreset.MILD_EXOTHERMIC.value,
    ),
    ReactorPreset.FAST_EXOTHERMIC: ReactorConfig(
        reaction_rate=0.20,
        heat_release_coefficient=15.0,
        heat_transfer_coefficient=0.05,
        initial_concentration=1.5,
        initial_temperature=310.0,
        room_temperature=298.15,
        simulation_time=120.0,
        number_of_points=600,
        solver=SolverMethod.RADAU,
        name=ReactorPreset.FAST_EXOTHERMIC.value,
    ),
    ReactorPreset.SLOW_COOLING: ReactorConfig(
        reaction_rate=0.01,
        heat_release_coefficient=4.0,
        heat_transfer_coefficient=0.005,
        initial_concentration=1.0,
        initial_temperature=320.0,
        room_temperature=298.15,
        simulation_time=1200.0,
        number_of_points=800,
        solver=SolverMethod.BDF,
        name=ReactorPreset.SLOW_COOLING.value,
    ),
    ReactorPreset.RUNAWAY_RISK: ReactorConfig(
        reaction_rate=0.35,
        heat_release_coefficient=40.0,
        heat_transfer_coefficient=0.02,
        initial_concentration=2.0,
        initial_temperature=330.0,
        room_temperature=298.15,
        simulation_time=60.0,
        number_of_points=1000,
        solver=SolverMethod.LSODA,
        name=ReactorPreset.RUNAWAY_RISK.value,
    ),
    ReactorPreset.LABORATORY_SCALE: ReactorConfig(
        reaction_rate=0.08,
        heat_release_coefficient=2.5,
        heat_transfer_coefficient=0.04,
        initial_concentration=0.5,
        initial_temperature=298.15,
        room_temperature=296.0,
        simulation_time=180.0,
        number_of_points=400,
        solver=SolverMethod.DOP853,
        name=ReactorPreset.LABORATORY_SCALE.value,
    ),
}


@dataclass(frozen=True, slots=True)
class UIConfig:
    """Static UI-facing configuration for the Streamlit dashboard.

    Attributes:
        page_title: Browser tab title.
        page_icon: Emoji or icon shown in the browser tab.
        layout: Streamlit page layout mode ("centered" or "wide").
        sidebar_state: Initial sidebar visibility.
    """

    page_title: str = "Digital Reactor Simulator Pro"
    page_icon: str = "⚗️"
    layout: str = "wide"
    sidebar_state: str = "expanded"


UI_CONFIG: UIConfig = UIConfig()
