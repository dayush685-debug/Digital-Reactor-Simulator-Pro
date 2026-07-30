"""Command-line demonstration of the Digital-Reactor-Simulator-Pro library.

This script exercises the simulation engine directly -- with no Streamlit
involved -- to show that :mod:`simulation`, :mod:`config`, and :mod:`utils`
form a self-contained library usable from a plain script, a Jupyter
notebook, or a future CLI/API front end.

Run from the project root with::

    python examples/example_usage.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# The project uses a flat (non-package) layout, and this script lives one
# directory below the project root, so the root must be added to sys.path
# manually before the top-level modules (config, simulation, ...) can be
# imported when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DEFAULT_CONFIG, REACTOR_PRESETS  # noqa: E402
from simulation import run_comparison, run_sensitivity_analysis, run_simulation  # noqa: E402
from utils import generate_engineering_report, generate_random_reactor_config  # noqa: E402


def _print_section(title: str) -> None:
    """Print a formatted section header to the console.

    Args:
        title: The heading text to display.
    """
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def demonstrate_default_simulation() -> None:
    """Run and summarize a simulation using the application's default configuration."""
    _print_section("1. DEFAULT CONFIGURATION SIMULATION")
    result = run_simulation(DEFAULT_CONFIG)
    print(f"Reactor            : {result.config.name}")
    print(f"Solver              : {result.config.solver.value}")
    print(f"Final concentration : {result.final_concentration:.4f} mol/L")
    print(f"Maximum temperature : {result.maximum_temperature:.2f} K")
    print(f"Reaction completion : {result.reaction_completion_percent:.2f} %")
    print(f"Solver runtime      : {result.runtime_seconds * 1000:.3f} ms")


def demonstrate_custom_configuration() -> None:
    """Run a simulation using a hand-tuned, non-default reactor configuration."""
    _print_section("2. CUSTOM CONFIGURATION SIMULATION")
    custom_config = DEFAULT_CONFIG.with_overrides(
        reaction_rate=0.12,
        heat_release_coefficient=18.0,
        initial_temperature=305.0,
        name="High-Rate Demonstration Reactor",
    )
    result = run_simulation(custom_config)
    print(f"Reactor            : {result.config.name}")
    print(f"Temperature rise    : {result.temperature_rise:.2f} K")
    print(f"Peak temp. time     : {result.peak_temperature_time:.2f} s")


def demonstrate_reactor_presets() -> None:
    """Run every built-in reactor preset and print a one-line summary each."""
    _print_section("3. BUILT-IN REACTOR PRESETS")
    for preset, preset_config in REACTOR_PRESETS.items():
        result = run_simulation(preset_config)
        print(
            f"{preset.value:<28} | "
            f"C_final={result.final_concentration:7.4f} mol/L | "
            f"T_max={result.maximum_temperature:7.2f} K | "
            f"completion={result.reaction_completion_percent:6.2f}%"
        )


def demonstrate_sensitivity_analysis() -> None:
    """Sweep the reaction rate constant and show its effect on peak temperature."""
    _print_section("4. SENSITIVITY ANALYSIS: reaction_rate -> maximum_temperature")
    sweep_values = [0.02, 0.05, 0.08, 0.12, 0.18]
    runs = run_sensitivity_analysis(DEFAULT_CONFIG, "reaction_rate", sweep_values)
    for run in runs:
        print(
            f"k = {run.parameter_value:6.3f} 1/s  ->  "
            f"T_max = {run.result.maximum_temperature:7.2f} K, "
            f"completion = {run.result.reaction_completion_percent:6.2f}%"
        )


def demonstrate_comparison() -> None:
    """Simulate two named configurations and compare their peak temperatures."""
    _print_section("5. SIDE-BY-SIDE COMPARISON")
    configs = {
        "Baseline": DEFAULT_CONFIG,
        "Aggressive Kinetics": DEFAULT_CONFIG.with_overrides(
            reaction_rate=0.3, heat_release_coefficient=25.0
        ),
    }
    comparison = run_comparison(configs)
    for label, result in comparison:
        print(f"{label:<22} | T_max = {result.maximum_temperature:7.2f} K")


def demonstrate_random_reactor_and_report() -> None:
    """Generate a random valid reactor and print its full engineering report."""
    _print_section("6. RANDOM REACTOR GENERATOR + ENGINEERING REPORT")
    random_config = generate_random_reactor_config(
        name="Randomly Generated Demo Reactor", random_seed=2026
    )
    result = run_simulation(random_config)
    print(generate_engineering_report(result))


def main() -> None:
    """Run every demonstration in sequence."""
    demonstrate_default_simulation()
    demonstrate_custom_configuration()
    demonstrate_reactor_presets()
    demonstrate_sensitivity_analysis()
    demonstrate_comparison()
    demonstrate_random_reactor_and_report()


if __name__ == "__main__":
    main()
