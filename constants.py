"""Static constants, enumerations, and fixed metadata for Digital-Reactor-Simulator-Pro.

This module holds values that are fixed by definition (unit labels, solver
names, numerical tolerances, application metadata) as opposed to *tunable*
simulation parameters, which live in :mod:`config`. Keeping the two separate
follows the single-responsibility principle: ``constants.py`` never changes
at runtime, while ``config.py`` is the surface users are expected to edit.
"""

from __future__ import annotations

from enum import Enum
from typing import Final


class SolverMethod(str, Enum):
    """Supported integration methods for :func:`scipy.integrate.solve_ivp`.

    Each member's value is the exact string SciPy expects for the
    ``method`` keyword argument, so members can be passed directly to
    ``solve_ivp`` without translation.
    """

    RK45 = "RK45"
    RADAU = "Radau"
    BDF = "BDF"
    DOP853 = "DOP853"
    LSODA = "LSODA"

    @property
    def description(self) -> str:
        """Human-readable summary of the numerical method.

        Returns:
            A short explanation of the solver's characteristics, suitable
            for display in the Streamlit sidebar or CLI help text.
        """
        descriptions = {
            SolverMethod.RK45: (
                "Explicit Runge-Kutta 4(5): adaptive-step, general-purpose "
                "solver for non-stiff systems. Default choice."
            ),
            SolverMethod.RADAU: (
                "Implicit Runge-Kutta (Radau IIA), order 5: robust for "
                "stiff systems with high accuracy requirements."
            ),
            SolverMethod.BDF: (
                "Backward Differentiation Formula: implicit multistep "
                "method well suited to stiff chemical kinetics."
            ),
            SolverMethod.DOP853: (
                "Explicit Runge-Kutta of order 8: high-precision solver "
                "for smooth, non-stiff problems."
            ),
            SolverMethod.LSODA: (
                "Automatically switches between non-stiff (Adams) and "
                "stiff (BDF) methods depending on detected stiffness."
            ),
        }
        return descriptions[self]


class ReactorPreset(str, Enum):
    """Named reactor configurations for quick scenario selection."""

    MILD_EXOTHERMIC = "Mild Exothermic Reaction"
    FAST_EXOTHERMIC = "Fast Exothermic Reaction"
    SLOW_COOLING = "Slow Cooling Reactor"
    RUNAWAY_RISK = "Runaway Risk Reactor"
    LABORATORY_SCALE = "Laboratory Scale Reactor"


class AppMode(str, Enum):
    """Presentation modes for the Streamlit dashboard."""

    ACADEMIC = "Academic Mode"
    INDUSTRIAL = "Industrial Mode"


class GraphTheme(str, Enum):
    """Supported color themes for Matplotlib/Plotly figures."""

    DARK = "dark"
    LIGHT = "light"


# --- Application metadata -------------------------------------------------
APP_NAME: Final[str] = "Digital-Reactor-Simulator-Pro"
APP_VERSION: Final[str] = "1.0.0"
APP_AUTHOR: Final[str] = "Digital Reactor Simulator Pro Contributors"

# --- Unit labels ------------------------------------------------------------
CONCENTRATION_UNITS: Final[str] = "mol/L"
TEMPERATURE_UNITS: Final[str] = "K"
TIME_UNITS: Final[str] = "s"

# --- Numerical safety bounds -------------------------------------------------
MIN_REACTION_RATE: Final[float] = 1.0e-6
MAX_REACTION_RATE: Final[float] = 10.0
MIN_CONCENTRATION: Final[float] = 0.0
MAX_CONCENTRATION: Final[float] = 100.0
MIN_TEMPERATURE_K: Final[float] = 0.0
MAX_TEMPERATURE_K: Final[float] = 2000.0
MIN_SIMULATION_TIME: Final[float] = 0.1
MAX_SIMULATION_TIME: Final[float] = 10_000.0
MIN_NUMBER_OF_POINTS: Final[int] = 10
MAX_NUMBER_OF_POINTS: Final[int] = 20_000

# --- Solver tolerances --------------------------------------------------------
DEFAULT_RELATIVE_TOLERANCE: Final[float] = 1.0e-6
DEFAULT_ABSOLUTE_TOLERANCE: Final[float] = 1.0e-9

# --- Reaction completion threshold -------------------------------------------
REACTION_COMPLETE_FRACTION: Final[float] = 0.99
