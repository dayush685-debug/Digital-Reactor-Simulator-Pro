# Architecture

This document describes the internal structure of **Digital-Reactor-Simulator-Pro**:
why the codebase is split the way it is, how data flows between modules, and
the design decisions that keep the numerical core independent of the UI.

## Design principles

1. **The numerical core knows nothing about Streamlit.** `simulation.py`,
   `models.py`, `config.py`, and `utils.py` are plain Python/NumPy/SciPy/Pandas.
   They can be imported from a script, a notebook, a REST API, or a test
   suite without ever importing `streamlit`. `app.py` is the only module
   that imports it.
2. **Configuration is data, not code.** A simulation scenario is fully
   described by an immutable `ReactorConfig` dataclass. Functions take a
   config in and return a result out -- there is no hidden global state
   driving the numerics.
3. **Constants vs. configuration.** `constants.py` holds values that are
   fixed by definition (unit strings, enums, numerical safety bounds).
   `config.py` holds values a user is expected to tune (rate constants,
   initial conditions, solver choice). Mixing the two would make it unclear
   what is safe to edit.
4. **One responsibility per module.** Each file in the project root does
   exactly one job; see the table below.

## Module responsibilities

| Module | Responsibility |
|---|---|
| `constants.py` | Enums (`SolverMethod`, `ReactorPreset`, `AppMode`, `GraphTheme`), unit labels, numerical safety bounds. Never changes at runtime. |
| `config.py` | `ReactorConfig` dataclass (with validation and immutable `with_overrides`), `DEFAULT_CONFIG`, `REACTOR_PRESETS`, and static `UIConfig`. |
| `models.py` | `SimulationResult`, `SensitivityRun`, `ComparisonSet` -- typed containers for simulation inputs/outputs, decoupled from how they were produced. |
| `logger.py` | Centralized `get_logger()` factory: console + rotating file handlers, safe to call repeatedly (important under Streamlit's rerun model). |
| `simulation.py` | The ODE right-hand side (`reactor_ode_system`) and the `solve_ivp` orchestration (`run_simulation`, `run_sensitivity_analysis`, `run_comparison`). The only module that touches SciPy's integrator. |
| `plots.py` | Pure figure factories: Matplotlib (`create_concentration_figure`, `create_temperature_figure`, `create_combined_figure`) and Plotly (`create_interactive_dashboard_figure`, `create_overlay_comparison_figure`, `create_sensitivity_figure`, `create_animated_figure`). No Streamlit calls, no file I/O. |
| `utils.py` | Framework-agnostic helpers: `PerformanceTimer`, `generate_random_reactor_config`, DataFrame/CSV/Excel export, `generate_engineering_report`. |
| `app.py` | Streamlit presentation layer: sidebar controls, session-state management, tab rendering. Delegates all numerics and plotting to the modules above. |

## Data flow

```mermaid
flowchart LR
    User[User input\nsidebar widgets] --> Config[ReactorConfig]
    Config -->|validate| Validation{Valid?}
    Validation -- no --> Error[st.error]
    Validation -- yes --> Sim[simulation.run_simulation]
    Sim -->|solve_ivp| Result[SimulationResult]
    Result --> Plots[plots.py figure factories]
    Result --> Export[utils.py export helpers]
    Plots --> UI[Streamlit tabs]
    Export --> UI
```

A single call to `run_simulation(config)`:

1. Validates the configuration (`config.validate()`), raising `ValueError`
   on out-of-range inputs.
2. Builds the initial state vector `[C0, T0]` and the time grid via
   `numpy.linspace`.
3. Calls `scipy.integrate.solve_ivp` with the method named in
   `config.solver`, timed with `utils.PerformanceTimer`.
4. Wraps the raw `OdeResult` into an immutable `SimulationResult`, which
   exposes derived engineering metrics (`maximum_temperature`,
   `reaction_completion_percent`, etc.) as properties rather than
   pre-computed fields, so they're always consistent with the raw arrays.

## Why `solve_ivp` instead of a closed-form solution?

For *constant* coefficients, the concentration equation `dC/dt = -kC` has a
trivial analytical solution (`C(t) = C0 * exp(-kt)`), and the temperature
equation is a first-order linear ODE with a known integrating-factor
solution. The project deliberately uses numerical integration anyway,
because:

- It generalizes immediately to non-constant-coefficient extensions (e.g.
  Arrhenius-dependent rate constants, time-varying coolant temperature)
  without changing the solver call -- only `reactor_ode_system` would need
  a new term.
- It mirrors how an actual industrial digital twin would be built: plant
  models are simulated, not solved by hand, because real systems are
  rarely reducible to closed form.
- It lets the project demonstrate solver selection and stiffness handling
  (`RK45` vs. `Radau`/`BDF`/`LSODA`), which is a core scientific-computing
  skill this repository is meant to showcase.

## Session-state management in `app.py`

Streamlit reruns the entire script on every interaction. To let buttons
("Reset", "Random Reactor", preset selection) programmatically overwrite
slider values, `app.py` follows the standard Streamlit pattern:

1. Every slider/selectbox is created with an explicit `key=` bound to
   `st.session_state`, and no `value=` argument.
2. Button callbacks (`on_click=...`) write directly into
   `st.session_state[widget_key]` *before* the widgets are instantiated in
   the next script run -- callbacks execute prior to the script body that
   creates the widgets, which is what Streamlit requires for this pattern
   to be legal (mutating a widget's state after creation raises an
   exception).
3. The current `ReactorConfig` is reconstructed from session state on
   every run, so `_build_sidebar()` always returns a config consistent
   with what the user currently sees on screen.

## Testing strategy

Tests live in `tests/` and mirror the module boundaries above:

- `test_config.py` -- validation bounds and preset integrity.
- `test_models.py` -- derived-metric properties computed on hand-built arrays (no solver dependency).
- `test_simulation.py` -- ODE right-hand-side values, solver convergence across every `SolverMethod`, and cross-solver agreement.
- `test_utils.py` -- timing, random generation, and export round-trips.
- `test_plots.py` -- figure factories return the correct figure types and raise on invalid input.

`pytest.ini` sets `pythonpath = .` so the flat, non-package module layout
is importable from `tests/` without `sys.path` hacks in every test file.
