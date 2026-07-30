# ⚗️ Digital-Reactor-Simulator-Pro

**A professional digital twin for a first-order exothermic chemical reactor**, built with NumPy, SciPy, Pandas, Matplotlib, Plotly, and Streamlit.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![SciPy](https://img.shields.io/badge/solver-scipy.integrate.solve__ivp-8CAAE6)
![Tests](https://img.shields.io/badge/tests-100%20passing-brightgreen)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Digital Twin Concept](#digital-twin-concept)
3. [Scientific Background](#scientific-background)
4. [Numerical Methods](#numerical-methods)
5. [Software Architecture](#software-architecture)
6. [Folder Structure](#folder-structure)
7. [Installation](#installation)
8. [Usage](#usage)
9. [Features](#features)
10. [Screenshots](#screenshots)
11. [Testing](#testing)
12. [Engineering Applications](#engineering-applications)
13. [Future Scope](#future-scope)
14. [AI Integration Possibilities](#ai-integration-possibilities)
15. [License](#license)
16. [Author](#author)
17. [Acknowledgements](#acknowledgements)
18. [References](#references)

---

## Project Overview

Digital-Reactor-Simulator-Pro is a self-contained simulation and visualization
platform for a **first-order exothermic batch reactor**. It numerically
integrates a coupled species-and-energy balance, exposes every kinetic and
thermal parameter through an interactive Streamlit dashboard, and produces
publication-quality static and interactive plots, tabular exports, and
auto-generated engineering reports.

It was built to be a realistic reference implementation of a **scientific
computing + digital engineering** application: the numerical core is
solver-agnostic and UI-agnostic, fully unit-tested, and structured the way a
production research/engineering codebase would be structured, not the way a
single monolithic notebook would be.

## Digital Twin Concept

A **digital twin** is a live, parameterized virtual replica of a physical
asset -- here, a batch reactor -- that mirrors how the real system would
respond to a given set of operating conditions. This project implements the
core of that idea:

- The reactor's **state** (concentration, temperature) evolves according to
  the same governing equations an engineer would use to model the physical
  vessel.
- **Operating parameters** (rate constant, heat release/transfer
  coefficients, initial conditions, coolant temperature) are exposed as
  live-tunable inputs, mirroring how a plant operator would adjust setpoints.
- The twin can be **interrogated** for engineering KPIs (peak temperature,
  time-to-peak, conversion percentage) the same way a real reactor would be
  instrumented and monitored.
- **Reactor presets** (`Mild Exothermic`, `Fast Exothermic`, `Runaway Risk`,
  etc.) stand in for different physical vessels or campaigns, and the
  **sensitivity analysis** and **comparison** tools mirror the "what-if"
  studies engineers run before committing to real-world experiments.

Where this project stops short of a full industrial digital twin is live
sensor ingestion and closed-loop control -- see [Future
Scope](#future-scope) for how that gap could be closed.

## Scientific Background

The reactor is modeled as a well-mixed batch vessel in which a single
reactant decomposes via first-order kinetics while releasing heat, and the
vessel exchanges heat with its surroundings according to Newton's law of
cooling.

### Differential Equations

**Species balance** (reactant concentration `C`, mol/L):

```
dC/dt = -k * C
```

**Energy balance** (reactor temperature `T`, K):

```
dT/dt = alpha * C - beta * (T - T_room)
```

| Symbol | Meaning | Units |
|---|---|---|
| `C` | Reactant concentration | mol/L |
| `T` | Reactor temperature | K |
| `k` | First-order reaction rate constant | 1/s |
| `alpha` | Heat release coefficient | K·L/mol/s |
| `beta` | Heat transfer (cooling) coefficient | 1/s |
| `T_room` | Ambient / coolant temperature | K |

This is a **coupled, nonlinear-in-effect, ordinary differential equation
system**: concentration decay drives the heat generation term, while
temperature has no feedback into the reaction rate in this baseline model
(a natural, well-scoped extension is Arrhenius-dependent `k(T)`; see [Future
Scope](#future-scope)).

## Numerical Methods

The system is integrated with
[`scipy.integrate.solve_ivp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html),
configurable per run via `ReactorConfig.solver`:

| Method | Character | When it's the right tool |
|---|---|---|
| **RK45** (default) | Explicit Runge-Kutta 4(5), adaptive step | General-purpose, non-stiff systems. Fast and robust for most reactor regimes in this app. |
| **Radau** | Implicit Runge-Kutta (Radau IIA), order 5 | Stiff systems, high-accuracy requirements. |
| **BDF** | Backward Differentiation Formula, implicit multistep | Classic choice for stiff chemical kinetics. |
| **DOP853** | Explicit Runge-Kutta, order 8 | High-precision integration of smooth, non-stiff problems. |
| **LSODA** | Automatic Adams/BDF switching | Unknown or varying stiffness; lets SciPy decide. |

Switching solvers is a one-line configuration change
(`config.solver = SolverMethod.BDF`, or the sidebar dropdown in the
dashboard) -- `simulation.py` never hard-codes a method name.

### Why RK45?

RK45 (an embedded Runge-Kutta pair, the same family as the classic
Dormand-Prince method) evaluates the derivative function at several points
within each step and combines them into both a 4th-order and a 5th-order
estimate; the difference between the two gives a free, per-step error
estimate that SciPy uses to adapt the step size automatically. This makes it
an excellent default for reactor models like this one, where the dynamics
are smooth and non-stiff across most parameter regimes: it needs no
Jacobian, it is simple to reason about, and it is fast. The dashboard lets
you switch to an implicit method (Radau/BDF) the moment a parameter
combination (e.g. the "Runaway Risk" preset) pushes the system into stiffer
territory.

## Software Architecture

The codebase strictly separates numerical, presentation, and configuration
concerns. See [`docs/architecture.md`](docs/architecture.md) for the full
write-up, including a module-responsibility table and the Streamlit
session-state pattern used for the Reset/Random/Preset controls.

```mermaid
flowchart LR
    subgraph UI["app.py (Streamlit)"]
        Sidebar[Sidebar controls] --> SessionState[st.session_state]
    end
    SessionState --> Config[config.ReactorConfig]
    Config -->|validate| Sim["simulation.run_simulation()"]
    Sim -->|solve_ivp| Result[models.SimulationResult]
    Result --> Plots["plots.py\nMatplotlib + Plotly"]
    Result --> Export["utils.py\nCSV / Excel / Report"]
    Plots --> UI
    Export --> UI
```

Key architectural decisions:

- **No Streamlit imports outside `app.py`.** `simulation.py`, `models.py`,
  `plots.py`, and `utils.py` are plain Python and are exercised directly by
  the test suite and `examples/example_usage.py`.
- **Immutable configuration.** `ReactorConfig` is a frozen dataclass;
  derived scenarios are created with `with_overrides(...)`, never by
  mutation.
- **Constants vs. configuration.** Fixed metadata/enums/bounds live in
  `constants.py`; user-tunable defaults live in `config.py`.
- **Typed domain models.** `SimulationResult` exposes derived engineering
  metrics (`maximum_temperature`, `reaction_completion_percent`, ...) as
  computed properties, so they can never drift out of sync with the raw
  solver output.

## Folder Structure

```
Digital-Reactor-Simulator-Pro/
├── app.py                  # Streamlit dashboard (presentation layer only)
├── simulation.py           # ODE right-hand side + solve_ivp orchestration
├── models.py                # SimulationResult / SensitivityRun / ComparisonSet
├── config.py                 # ReactorConfig dataclass, defaults, presets, UI config
├── constants.py               # Enums, unit labels, numerical safety bounds
├── logger.py                   # Centralized rotating-file + console logging
├── plots.py                     # Matplotlib + Plotly figure factories
├── utils.py                      # Timing, random generation, export, reporting helpers
├── requirements.txt
├── pytest.ini
├── README.md
├── LICENSE
├── .gitignore
├── assets/                        # Static assets (screenshots, icons)
├── docs/
│   └── architecture.md              # Deep-dive architecture & design rationale
├── examples/
│   └── example_usage.py               # Library usage without Streamlit
└── tests/
    ├── conftest.py
    ├── test_config.py
    ├── test_models.py
    ├── test_simulation.py
    ├── test_utils.py
    └── test_plots.py
```

## Installation

Requires **Python 3.11+**.

```bash
git clone https://github.com/<your-username>/Digital-Reactor-Simulator-Pro.git
cd Digital-Reactor-Simulator-Pro

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

### Run the dashboard

```bash
streamlit run app.py
```

Then open the printed local URL (typically `http://localhost:8501`) in your
browser.

### Use the simulation engine as a library

```bash
python examples/example_usage.py
```

```python
from config import DEFAULT_CONFIG
from simulation import run_simulation

result = run_simulation(DEFAULT_CONFIG)
print(result.maximum_temperature, result.reaction_completion_percent)
```

## Features

### Dashboard

- Sidebar sliders for reaction rate, heat release/transfer coefficients,
  initial concentration/temperature, room temperature, simulation time, and
  time-point resolution.
- Reactor preset selector (`Mild Exothermic`, `Fast Exothermic`, `Slow
  Cooling`, `Runaway Risk`, `Laboratory Scale`).
- **Run Simulation**, **Reset**, and **Random Reactor** controls with full
  session-state synchronization.
- **Academic mode** (governing equations + theory shown inline) and
  **Industrial mode** (streamlined operational view).
- Dark/light graph theming, applied consistently across every figure.

### Visualizations

- Concentration-vs-time, temperature-vs-time, and combined dual-axis
  Matplotlib figures, each downloadable as **PNG** or **PDF**.
- Interactive dual-axis Plotly dashboard chart with unified hover.
- Animated concentration/temperature curve playback (Plotly frame
  animation with Play/Pause controls).
- Overlay comparison charts across multiple reactor presets.
- Sensitivity-sweep line charts (any numeric parameter vs. any output
  metric).

### Engineering dashboard cards

Maximum temperature, final concentration, reaction completion percentage,
simulation time, peak-temperature time, solver runtime, function
evaluation count, and net temperature rise.

### Export

- Download raw time-series data as **CSV** or **Excel**.
- Download any static figure as **PNG** or **PDF**.
- Download a full **engineering report** (`.txt`) with parameters,
  governing equations, key results, and narrative observations.

### Analysis tools

- **Sensitivity analysis**: sweep any numeric parameter across a range and
  chart its effect on any output metric.
- **Multi-reactor comparison**: overlay concentration or temperature curves
  across several presets and/or the current sidebar configuration.
- **Random reactor generator**: produce a randomized, physically valid
  scenario at the click of a button.

### Engineering rigor

- Centralized logging (`logger.py`) of every simulation start/finish,
  parameter set, runtime, and exception, to both console and a rotating
  log file.
- Input validation rejecting negative concentrations, negative simulation
  times, non-positive rate constants/heat-transfer coefficients, and
  out-of-range temperatures, with clear Streamlit warnings/errors.
- Configuration-driven solver selection -- no code changes required to
  switch between RK45, Radau, BDF, DOP853, or LSODA.

## Screenshots

Screenshots are not committed to this repository by default. After running
the dashboard locally (`streamlit run app.py`), capture your own and drop
them into `assets/`, then reference them here, for example:

```markdown
![Dashboard overview](assets/dashboard-overview.png)
![Interactive Plotly chart](assets/interactive-chart.png)
```

## Testing

```bash
pytest
```

The suite covers configuration validation and presets, domain-model derived
metrics, the ODE right-hand side and solver convergence across every
supported method, export/report helpers, and every plot factory --
100 tests, all passing.

```bash
pytest --cov=. --cov-report=term-missing
```

## Engineering Applications

### Chemical Engineering Applications

- Batch reactor thermal runaway screening before committing to a pilot run.
- Rapid comparison of cooling-jacket sizing (`beta`) against worst-case
  kinetics.
- Teaching tool for reaction engineering courses covering first-order
  kinetics and non-isothermal reactor design.

### Industrial Applications

- Prototype pattern for a plant digital-twin front end: swap
  `run_simulation` for a call into a live process historian and the
  dashboard's visualization/export layers require no changes.
- Operator training simulator for recognizing runaway-reaction signatures
  before they occur on real equipment.
- Rapid what-if analysis during process hazard analysis (PHA) workshops.

## Future Scope

- **Arrhenius kinetics**: replace the constant `k` with `k(T) = A *
  exp(-Ea / (R*T))`, coupling the two equations bidirectionally for true
  thermal runaway modeling.
- **Multi-reactant / multi-step reaction networks** via a generalized
  stoichiometric ODE system.
- **PID-controlled cooling** as a third state variable, turning the model
  into a closed-loop control simulator.
- **Live data ingestion** from OPC-UA/MQTT process historians to convert
  this from a digital twin into a live shadow of a running reactor.
- **REST API** wrapping `simulation.py` directly, enabling integration
  with other engineering tools without going through the Streamlit UI.

## AI Integration Possibilities

- **Surrogate modeling**: train a regression/neural surrogate on
  `run_sensitivity_analysis` sweeps to approximate `solve_ivp` output
  orders of magnitude faster for real-time optimization.
- **Anomaly detection**: flag operating regions where predicted
  `temperature_rise` crosses a safety threshold, feeding an LLM-based
  assistant that explains *why* a configuration is risky in plain
  engineering language.
- **Natural-language scenario building**: let an LLM translate a prompt
  like "simulate a reactor that runs away in under a minute" into a
  `ReactorConfig` via the existing `with_overrides` API.
- **Automated report narration**: extend `generate_engineering_report`
  with an LLM pass that turns the structured summary dict into a longer
  prose incident/inspection report.

## License

Distributed under the [MIT License](LICENSE).

## Author

Digital Reactor Simulator Pro Contributors

## Acknowledgements

- [SciPy](https://scipy.org/) for `scipy.integrate.solve_ivp` and its
  suite of ODE solvers.
- [Streamlit](https://streamlit.io/) for making interactive scientific
  dashboards approachable.
- [Plotly](https://plotly.com/python/) for interactive, publication-ready
  charting.
- The broader open-source scientific Python ecosystem (NumPy, Pandas,
  Matplotlib) this project is built entirely on top of.

## References

1. Hairer, E., Nørsett, S. P., & Wanner, G. *Solving Ordinary Differential
   Equations I: Nonstiff Problems*. Springer, 1993.
2. Fogler, H. S. *Elements of Chemical Reaction Engineering*. Prentice
   Hall.
3. Virtanen, P. et al. "SciPy 1.0: Fundamental Algorithms for Scientific
   Computing in Python." *Nature Methods*, 17, 261-272 (2020).
4. Dormand, J. R., & Prince, P. J. "A family of embedded Runge-Kutta
   formulae." *Journal of Computational and Applied Mathematics*, 6(1),
   19-26 (1980).
