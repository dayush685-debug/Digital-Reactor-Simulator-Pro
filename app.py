"""Streamlit dashboard for Digital-Reactor-Simulator-Pro.

This is the application's presentation layer: it wires user input (sliders,
buttons, selectors) to the pure domain logic in :mod:`simulation`,
:mod:`plots`, and :mod:`utils`, and renders the results. No numerical or
plotting logic lives in this module -- it only orchestrates calls to those
modules and manages Streamlit session state, which keeps the UI layer thin
and the domain logic independently testable.

Run with::

    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import fields

import matplotlib.figure
import streamlit as st

from config import DEFAULT_CONFIG, REACTOR_PRESETS, ReactorConfig, UI_CONFIG
from constants import (
    APP_AUTHOR,
    APP_NAME,
    APP_VERSION,
    AppMode,
    GraphTheme,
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
    ReactorPreset,
    SolverMethod,
)
from logger import get_logger
from models import SimulationResult
from plots import (
    create_animated_figure,
    create_combined_figure,
    create_concentration_figure,
    create_interactive_dashboard_figure,
    create_overlay_comparison_figure,
    create_sensitivity_figure,
    create_temperature_figure,
    matplotlib_figure_to_bytes,
)
from simulation import SimulationError, run_comparison, run_sensitivity_analysis, run_simulation
from utils import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    generate_engineering_report,
    generate_random_reactor_config,
    simulation_result_to_dataframe,
)

_LOGGER = get_logger(__name__)

#: Session-state keys backing each slider/selector, kept in one place so
#: `_apply_config_to_widgets` and the widgets themselves never drift apart.
_SLIDER_KEYS: dict[str, str] = {
    "reaction_rate": "widget_reaction_rate",
    "heat_release_coefficient": "widget_heat_release_coefficient",
    "heat_transfer_coefficient": "widget_heat_transfer_coefficient",
    "initial_concentration": "widget_initial_concentration",
    "initial_temperature": "widget_initial_temperature",
    "room_temperature": "widget_room_temperature",
    "simulation_time": "widget_simulation_time",
    "number_of_points": "widget_number_of_points",
}
_SOLVER_KEY = "widget_solver"
_THEME_KEY = "widget_theme"
_MODE_KEY = "widget_mode"
_PRESET_KEY = "widget_preset"


def _apply_config_to_widgets(config: ReactorConfig) -> None:
    """Push a :class:`ReactorConfig` into the widget-backing session state.

    Must be called *before* the corresponding widgets are instantiated in
    the current script run (Streamlit forbids mutating a widget's state
    after it has been created), which is why every caller of this function
    is a button callback -- callbacks run before the body of the script
    that creates the widgets.

    Args:
        config: The configuration whose values should populate the sidebar
            controls on the next run.
    """
    for field_name, widget_key in _SLIDER_KEYS.items():
        st.session_state[widget_key] = getattr(config, field_name)
    st.session_state[_SOLVER_KEY] = config.solver
    st.session_state[_THEME_KEY] = config.graph_theme


def _initialize_session_state() -> None:
    """Populate default session-state values on first load.

    Idempotent: subsequent reruns are no-ops because every key is only set
    if absent.
    """
    if "initialized" in st.session_state:
        return
    _apply_config_to_widgets(DEFAULT_CONFIG)
    st.session_state[_MODE_KEY] = AppMode.ACADEMIC
    st.session_state[_PRESET_KEY] = "Custom"
    st.session_state["result"] = None
    st.session_state["comparison_set"] = None
    st.session_state["sensitivity_runs"] = None
    st.session_state["initialized"] = True


def _handle_reset_clicked() -> None:
    """Callback: restore all controls to :data:`config.DEFAULT_CONFIG`."""
    _apply_config_to_widgets(DEFAULT_CONFIG)
    st.session_state[_PRESET_KEY] = "Custom"
    st.session_state["result"] = None
    _LOGGER.info("User reset configuration to defaults.")


def _handle_random_clicked() -> None:
    """Callback: populate all controls with a randomly generated reactor."""
    random_config = generate_random_reactor_config()
    _apply_config_to_widgets(random_config)
    st.session_state[_PRESET_KEY] = "Custom"
    st.session_state["result"] = None


def _handle_preset_changed() -> None:
    """Callback: apply the selected preset's parameters to the controls."""
    selected_label = st.session_state[_PRESET_KEY]
    for preset, preset_config in REACTOR_PRESETS.items():
        if preset.value == selected_label:
            _apply_config_to_widgets(preset_config)
            break


def _inject_custom_styles() -> None:
    """Inject supplementary CSS for a polished, professional dashboard look."""
    st.markdown(
        """
        <style>
        .metric-caption { font-size: 0.85rem; opacity: 0.75; }
        div[data-testid="stMetric"] {
            background-color: rgba(127, 127, 127, 0.08);
            border: 1px solid rgba(127, 127, 127, 0.18);
            border-radius: 0.6rem;
            padding: 0.75rem 1rem;
        }
        .reactor-status-badge {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        .status-converged { background-color: #1f7a4d33; color: #2fbf71; }
        .status-failed { background-color: #7a1f1f33; color: #e05252; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _build_sidebar() -> tuple[ReactorConfig, AppMode]:
    """Render the sidebar controls and assemble the resulting configuration.

    Returns:
        A tuple of ``(config, mode)`` reflecting the current widget state.
        ``config`` is not guaranteed to be valid; callers must still invoke
        :meth:`~config.ReactorConfig.validate` (or call
        :func:`simulation.run_simulation`, which validates internally)
        before trusting it.
    """
    with st.sidebar:
        st.markdown(f"## {UI_CONFIG.page_icon} {APP_NAME}")
        st.caption(f"v{APP_VERSION} -- Digital Twin Reactor Simulator")

        st.radio(
            "Dashboard mode",
            options=[AppMode.ACADEMIC, AppMode.INDUSTRIAL],
            format_func=lambda mode: mode.value,
            key=_MODE_KEY,
            horizontal=True,
        )

        st.divider()
        st.markdown("### Reactor Preset")
        preset_options = ["Custom"] + [preset.value for preset in ReactorPreset]
        st.selectbox(
            "Load a preset scenario",
            options=preset_options,
            key=_PRESET_KEY,
            on_change=_handle_preset_changed,
            help="Presets overwrite the sliders below with a ready-made scenario.",
        )

        st.divider()
        st.markdown("### Kinetic & Thermal Parameters")
        st.slider(
            "Reaction rate constant, k (1/s)",
            min_value=MIN_REACTION_RATE,
            max_value=2.0,
            key=_SLIDER_KEYS["reaction_rate"],
            format="%.4f",
            help="First-order rate constant in dC/dt = -k * C.",
        )
        st.slider(
            "Heat release coefficient, alpha (K*L/mol/s)",
            min_value=0.1,
            max_value=60.0,
            key=_SLIDER_KEYS["heat_release_coefficient"],
            help="Converts reacted concentration into temperature rise in dT/dt.",
        )
        st.slider(
            "Heat transfer coefficient, beta (1/s)",
            min_value=0.001,
            max_value=0.5,
            key=_SLIDER_KEYS["heat_transfer_coefficient"],
            format="%.4f",
            help="Newtonian cooling rate toward room temperature.",
        )

        st.divider()
        st.markdown("### Initial Conditions")
        st.slider(
            "Initial concentration, C0 (mol/L)",
            min_value=MIN_CONCENTRATION + 0.01,
            max_value=MAX_CONCENTRATION,
            key=_SLIDER_KEYS["initial_concentration"],
        )
        st.slider(
            "Initial temperature, T0 (K)",
            min_value=MIN_TEMPERATURE_K,
            max_value=MAX_TEMPERATURE_K,
            key=_SLIDER_KEYS["initial_temperature"],
        )
        st.slider(
            "Room / coolant temperature (K)",
            min_value=MIN_TEMPERATURE_K,
            max_value=MAX_TEMPERATURE_K,
            key=_SLIDER_KEYS["room_temperature"],
        )

        st.divider()
        st.markdown("### Simulation Settings")
        st.slider(
            "Simulation time (s)",
            min_value=MIN_SIMULATION_TIME,
            max_value=2000.0,
            key=_SLIDER_KEYS["simulation_time"],
        )
        st.slider(
            "Number of time points",
            min_value=MIN_NUMBER_OF_POINTS,
            max_value=MAX_NUMBER_OF_POINTS,
            key=_SLIDER_KEYS["number_of_points"],
            step=10,
        )
        st.selectbox(
            "ODE solver",
            options=list(SolverMethod),
            format_func=lambda method: method.value,
            key=_SOLVER_KEY,
        )
        st.caption(st.session_state[_SOLVER_KEY].description)
        st.radio(
            "Graph theme",
            options=[GraphTheme.DARK, GraphTheme.LIGHT],
            format_func=lambda theme: theme.value.title(),
            key=_THEME_KEY,
            horizontal=True,
        )

        st.divider()
        run_clicked = st.button("Run Simulation", type="primary", width="stretch")
        button_columns = st.columns(2)
        button_columns[0].button(
            "Reset", on_click=_handle_reset_clicked, width="stretch"
        )
        button_columns[1].button(
            "Random Reactor", on_click=_handle_random_clicked, width="stretch"
        )

    config = ReactorConfig(
        reaction_rate=st.session_state[_SLIDER_KEYS["reaction_rate"]],
        heat_release_coefficient=st.session_state[_SLIDER_KEYS["heat_release_coefficient"]],
        heat_transfer_coefficient=st.session_state[_SLIDER_KEYS["heat_transfer_coefficient"]],
        initial_concentration=st.session_state[_SLIDER_KEYS["initial_concentration"]],
        initial_temperature=st.session_state[_SLIDER_KEYS["initial_temperature"]],
        room_temperature=st.session_state[_SLIDER_KEYS["room_temperature"]],
        simulation_time=st.session_state[_SLIDER_KEYS["simulation_time"]],
        number_of_points=st.session_state[_SLIDER_KEYS["number_of_points"]],
        solver=st.session_state[_SOLVER_KEY],
        graph_theme=st.session_state[_THEME_KEY],
        name=st.session_state[_PRESET_KEY],
    )

    if run_clicked:
        _execute_simulation(config)

    return config, st.session_state[_MODE_KEY]


def _execute_simulation(config: ReactorConfig) -> None:
    """Validate and run a simulation, storing the outcome in session state.

    Any validation or solver failure is surfaced with ``st.error`` rather
    than raised, since this runs inside a Streamlit callback context where
    an uncaught exception would crash the whole page.

    Args:
        config: The configuration to simulate.
    """
    try:
        config.validate()
    except ValueError as exc:
        st.session_state["result"] = None
        st.error(f"Invalid configuration: {exc}")
        return

    with st.spinner(f"Integrating reactor ODEs with {config.solver.value}..."):
        try:
            result = run_simulation(config)
        except SimulationError as exc:
            st.session_state["result"] = None
            st.error(f"Simulation failed: {exc}")
            return

    st.session_state["result"] = result


def _render_header(mode: AppMode) -> None:
    """Render the page title and engineering description.

    Args:
        mode: Current dashboard mode, used to choose how much background
            theory to show.
    """
    st.title(f"{UI_CONFIG.page_icon} {APP_NAME}")
    st.markdown(
        "**A digital twin for a first-order exothermic batch reactor**, "
        "solving coupled species and energy balances with `scipy.integrate.solve_ivp`."
    )
    if mode is AppMode.ACADEMIC:
        with st.expander("Engineering description & governing equations", expanded=True):
            st.markdown(
                r"""
This simulator models a well-mixed batch reactor in which a single reactant
decomposes via first-order kinetics while releasing heat, and the vessel
exchanges heat with its surroundings according to Newton's law of cooling.

**Species balance**

$$\frac{dC}{dt} = -kC$$

**Energy balance**

$$\frac{dT}{dt} = \alpha C - \beta (T - T_{\text{room}})$$

Where $C$ is reactant concentration (mol/L), $T$ is reactor temperature
(K), $k$ is the first-order rate constant (1/s), $\alpha$ is the heat
release coefficient (K·L/mol/s), and $\beta$ is the heat transfer
coefficient (1/s).

The system is integrated numerically because, while each equation is
individually solvable in closed form for constant coefficients, the coupled
system's temperature-dependent behavior is far more naturally explored and
extended (e.g. Arrhenius kinetics) through numerical integration -- which is
also exactly how a real plant's digital twin would be built.
                """
            )
    else:
        st.caption(
            "Industrial mode: streamlined view for operational monitoring. "
            "Switch to Academic mode in the sidebar for governing equations."
        )


def _render_status_badge(result: SimulationResult) -> None:
    """Render a colored badge summarizing solver convergence.

    Args:
        result: The simulation result whose status should be displayed.
    """
    if result.solver_success:
        st.markdown(
            '<span class="reactor-status-badge status-converged">'
            "SOLVER CONVERGED</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="reactor-status-badge status-failed">'
            "SOLVER DID NOT CONVERGE</span>",
            unsafe_allow_html=True,
        )
    st.caption(result.solver_message)


def _render_metric_cards(result: SimulationResult) -> None:
    """Render the engineering dashboard metric cards.

    Displays maximum temperature, final concentration, reaction completion
    percentage, simulation time, and peak temperature time.

    Args:
        result: The simulation result to summarize.
    """
    columns = st.columns(5)
    columns[0].metric("Maximum Temperature", f"{result.maximum_temperature:.2f} K")
    columns[1].metric("Final Concentration", f"{result.final_concentration:.4f} mol/L")
    columns[2].metric("Reaction Completion", f"{result.reaction_completion_percent:.1f} %")
    columns[3].metric("Simulation Time", f"{result.config.simulation_time:.1f} s")
    columns[4].metric("Peak Temperature Time", f"{result.peak_temperature_time:.1f} s")

    performance_columns = st.columns(3)
    performance_columns[0].metric("Solver Runtime", f"{result.runtime_seconds * 1000:.2f} ms")
    performance_columns[1].metric("Function Evaluations", f"{result.number_of_function_evaluations}")
    performance_columns[2].metric("Temperature Rise", f"{result.temperature_rise:.2f} K")


def _render_visualizations_tab(result: SimulationResult) -> None:
    """Render the static and interactive visualization tab.

    Args:
        result: The simulation result to plot.
    """
    theme = result.config.graph_theme

    st.markdown("#### Interactive Reactor Response")
    st.plotly_chart(create_interactive_dashboard_figure(result, theme), width="stretch")

    static_tabs = st.tabs(["Concentration", "Temperature", "Combined", "Animated"])

    with static_tabs[0]:
        figure = create_concentration_figure(result, theme)
        st.pyplot(figure, width="stretch")
        _render_figure_download_buttons(figure, "concentration")

    with static_tabs[1]:
        figure = create_temperature_figure(result, theme)
        st.pyplot(figure, width="stretch")
        _render_figure_download_buttons(figure, "temperature")

    with static_tabs[2]:
        figure = create_combined_figure(result, theme)
        st.pyplot(figure, width="stretch")
        _render_figure_download_buttons(figure, "combined")

    with static_tabs[3]:
        animated_metric = st.radio(
            "Animate", options=["concentration", "temperature"], horizontal=True, key="animate_metric"
        )
        st.plotly_chart(
            create_animated_figure(result, animated_metric, theme), width="stretch"
        )


def _render_figure_download_buttons(
    figure: matplotlib.figure.Figure, name_prefix: str
) -> None:
    """Render PNG and PDF download buttons for a Matplotlib figure.

    Args:
        figure: The Matplotlib figure to offer for download.
        name_prefix: Filename prefix (without extension) for the downloads.
    """
    download_columns = st.columns(2)
    download_columns[0].download_button(
        "Download PNG",
        data=matplotlib_figure_to_bytes(figure, "png"),
        file_name=f"{name_prefix}.png",
        mime="image/png",
        width="stretch",
    )
    download_columns[1].download_button(
        "Download PDF",
        data=matplotlib_figure_to_bytes(figure, "pdf"),
        file_name=f"{name_prefix}.pdf",
        mime="application/pdf",
        width="stretch",
    )


def _render_export_tab(result: SimulationResult) -> None:
    """Render the data/report export tab.

    Args:
        result: The simulation result to export.
    """
    dataframe = simulation_result_to_dataframe(result)
    st.markdown("#### Raw Simulation Data")
    st.dataframe(dataframe, width="stretch", height=280)

    export_columns = st.columns(3)
    export_columns[0].download_button(
        "Download CSV",
        data=dataframe_to_csv_bytes(dataframe),
        file_name="reactor_simulation.csv",
        mime="text/csv",
        width="stretch",
    )
    export_columns[1].download_button(
        "Download Excel",
        data=dataframe_to_excel_bytes(dataframe),
        file_name="reactor_simulation.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
    report_text = generate_engineering_report(result)
    export_columns[2].download_button(
        "Download Report (.txt)",
        data=report_text.encode("utf-8"),
        file_name="reactor_engineering_report.txt",
        mime="text/plain",
        width="stretch",
    )

    with st.expander("Preview engineering report"):
        st.code(report_text, language=None)


def _render_sensitivity_tab(base_config: ReactorConfig) -> None:
    """Render the sensitivity analysis tab.

    Lets the user sweep one numeric parameter across a range and observe
    the effect on a chosen output metric.

    Args:
        base_config: The current sidebar configuration, used as the
            baseline for every run in the sweep.
    """
    st.markdown("#### Parameter Sensitivity Sweep")
    numeric_fields = [
        f.name
        for f in fields(ReactorConfig)
        if f.name
        in {
            "reaction_rate",
            "heat_release_coefficient",
            "heat_transfer_coefficient",
            "initial_concentration",
            "initial_temperature",
        }
    ]

    input_columns = st.columns(4)
    parameter_name = input_columns[0].selectbox("Parameter to vary", options=numeric_fields)
    base_value = getattr(base_config, parameter_name)
    range_low = input_columns[1].number_input(
        "Range start", value=float(base_value) * 0.5, format="%.4f"
    )
    range_high = input_columns[2].number_input(
        "Range end", value=float(base_value) * 1.5, format="%.4f"
    )
    number_of_runs = input_columns[3].number_input(
        "Number of runs", min_value=2, max_value=25, value=6, step=1
    )

    if st.button("Run Sensitivity Analysis"):
        step = (range_high - range_low) / (number_of_runs - 1) if number_of_runs > 1 else 0.0
        sweep_values = [range_low + step * i for i in range(int(number_of_runs))]
        with st.spinner("Running sensitivity sweep..."):
            try:
                st.session_state["sensitivity_runs"] = run_sensitivity_analysis(
                    base_config, parameter_name, sweep_values
                )
            except (ValueError, SimulationError) as exc:
                st.error(f"Sensitivity analysis failed: {exc}")
                st.session_state["sensitivity_runs"] = None

    sensitivity_runs = st.session_state.get("sensitivity_runs")
    if sensitivity_runs:
        metric = st.selectbox(
            "Output metric",
            options=[
                "final_concentration",
                "maximum_temperature",
                "reaction_completion_percent",
                "temperature_rise",
            ],
            format_func=lambda m: m.replace("_", " ").title(),
        )
        st.plotly_chart(
            create_sensitivity_figure(sensitivity_runs, metric, base_config.graph_theme),
            width="stretch",
        )


def _render_comparison_tab(current_config: ReactorConfig) -> None:
    """Render the multi-reactor overlay comparison tab.

    Args:
        current_config: The current sidebar configuration, always offered
            as one of the comparison candidates alongside the presets.
    """
    st.markdown("#### Compare Reactor Presets")
    preset_labels = [preset.value for preset in ReactorPreset]
    selected_labels = st.multiselect(
        "Select presets to compare", options=preset_labels, default=preset_labels[:2]
    )
    include_current = st.checkbox("Include current sidebar configuration", value=True)

    if st.button("Run Comparison"):
        configs_to_run: dict[str, ReactorConfig] = {
            preset.value: preset_config
            for preset, preset_config in REACTOR_PRESETS.items()
            if preset.value in selected_labels
        }
        if include_current:
            configs_to_run["Current Sidebar Config"] = current_config

        if not configs_to_run:
            st.warning("Select at least one preset or include the current configuration.")
        else:
            with st.spinner("Running comparison simulations..."):
                try:
                    st.session_state["comparison_set"] = run_comparison(configs_to_run)
                except (ValueError, SimulationError) as exc:
                    st.error(f"Comparison failed: {exc}")
                    st.session_state["comparison_set"] = None

    comparison_set = st.session_state.get("comparison_set")
    if comparison_set:
        metric = st.radio(
            "Metric to overlay", options=["concentration", "temperature"], horizontal=True
        )
        st.plotly_chart(
            create_overlay_comparison_figure(
                comparison_set, metric, current_config.graph_theme
            ),
            width="stretch",
        )


def _render_footer() -> None:
    """Render the application footer with author and license information."""
    st.divider()
    st.caption(
        f"{APP_NAME} v{APP_VERSION} -- built by {APP_AUTHOR} -- "
        "MIT License -- Powered by NumPy, SciPy, Pandas, Matplotlib, Plotly & Streamlit."
    )


def main() -> None:
    """Entry point for the Streamlit application.

    Configures the page, initializes session state, renders the sidebar,
    and dispatches to the appropriate content tabs based on whether a
    simulation has been run yet.
    """
    st.set_page_config(
        page_title=UI_CONFIG.page_title,
        page_icon=UI_CONFIG.page_icon,
        layout=UI_CONFIG.layout,
        initial_sidebar_state=UI_CONFIG.sidebar_state,
    )
    _inject_custom_styles()
    _initialize_session_state()

    config, mode = _build_sidebar()
    _render_header(mode)

    result: SimulationResult | None = st.session_state.get("result")

    if result is None:
        st.info("Configure the reactor in the sidebar and click **Run Simulation** to begin.")
        return

    _render_status_badge(result)
    _render_metric_cards(result)

    tab_titles = ["Visualizations", "Export & Report", "Sensitivity Analysis", "Compare Presets"]
    visualization_tab, export_tab, sensitivity_tab, comparison_tab = st.tabs(tab_titles)

    with visualization_tab:
        _render_visualizations_tab(result)
    with export_tab:
        _render_export_tab(result)
    with sensitivity_tab:
        _render_sensitivity_tab(config)
    with comparison_tab:
        _render_comparison_tab(config)

    _render_footer()


if __name__ == "__main__":
    main()
