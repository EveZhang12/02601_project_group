"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 11/28/2026
"""

from dataclasses import dataclass
import json
from time import monotonic

import streamlit as st

from src.explorer import COMPARTMENT_LABELS, COMPARTMENTS, FIT_DIR, FIT_STAGES, PLANAR_SCENARIOS, SCENARIOS
from src.explorer import anatomy_quantities, fine_grid_labels, read_fit, solve_planar, solve_two_way
from src.explorer_charts import concentration_chart, fit_chart, flow_diagram, series_chart, transfer_map


PAGES = ("Simulation", "Fit & Validation", "Planar Demo")
FRAME_PERIOD = 0.25
REFRESH_PERIOD = 0.5
FLOW_CHART_KEY = "compartment_map"
TRANSFER_MAP_KEY = "compartment_transfer_map"
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}
STYLE = """
<style>
  :root { --ink: #17263d; --muted: #51627b; --line: #dce5f1; }
  .stApp { background: #f4f6fa; }
  [data-testid="stHeader"] { background: #f4f6fa; }
  [data-testid="stStatusWidget"], [data-testid="stDeployButton"] { display: none; }
  .block-container { max-width: 77rem; padding-top: 2.6rem; padding-bottom: 2rem; }
  h1, h2, h3 { letter-spacing: -.035em; }
  h1 { font-size: clamp(2rem, 5vw, 3.1rem); line-height: 1.08; }
  [data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff; border-color: var(--line); border-radius: 1.1rem;
    box-shadow: 0 3px 14px rgba(23, 38, 61, .035);
  }
  [data-testid="stRadio"] [role="radiogroup"] { flex-wrap: wrap; row-gap: .2rem; }
  [data-testid="stRadio"] [role="radiogroup"] > label {
    padding: .33rem .6rem; margin-right: .25rem; border: 1px solid var(--line);
    border-radius: .7rem; background: #fff;
  }
  [data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {
    background: #e8f1ff; border-color: #a9c9fa;
  }
  [data-testid="stElementToolbar"] { display: none; }
  .player-time {
    color: var(--ink); font-size: 1.15rem; font-weight: 650;
    font-variant-numeric: tabular-nums; text-align: right; padding-top: .32rem;
  }
  .transfer-rates { margin: 0; font-variant-numeric: tabular-nums; }
  .transfer-rates > div {
    display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: .5rem;
    padding: .36rem 0; border-bottom: 1px solid var(--line); font-size: .83rem;
  }
  .transfer-rates > div:last-child { border-bottom: 0; }
  .transfer-rates dd { margin: 0; white-space: nowrap; color: var(--muted); }
  @media (max-width: 720px) {
    .block-container { padding: 2.4rem 1rem 1.5rem; }
    [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
    [data-testid="stHorizontalBlock"] > :is([data-testid="column"], [data-testid="stColumn"]) {
      min-width: 100%;
    }
    [data-testid="stHorizontalBlock"]:has(> :is([data-testid="column"], [data-testid="stColumn"]):nth-child(4))
      > :is([data-testid="column"], [data-testid="stColumn"]) {
      flex: 1 1 0; min-width: 0; width: auto;
    }
    [data-testid="stHorizontalBlock"]:has(> :is([data-testid="column"], [data-testid="stColumn"]):nth-child(4))
      > :is([data-testid="column"], [data-testid="stColumn"]):nth-child(4) { display: none; }
    .player-time { text-align: left; }
  }
  @media (max-width: 440px) {
    .st-key-compartment_map { margin-block: -2.6rem; }
    .st-key-compartment_map .annotation-text { font-size: 11px !important; }
    .st-key-compartment_transfer_map .annotation-text { font-size: 11px !important; }
  }
  @media (max-width: 360px) {
    .st-key-compartment_map { margin-block: -3.1rem; }
  }
</style>
"""


cached_two_way = st.cache_data(max_entries=12, show_spinner="Running simulation…")(solve_two_way)
cached_planar = st.cache_data(max_entries=2, show_spinner="Running simulation…")(solve_planar)


# Assigned contribution: Codex
# Stores the current frame, play state, and monotonic tick timestamp for one timeline.
@dataclass
class Playback:
    frame: int = 0
    playing: bool = False
    last_tick: float = 0.0


# Assigned contribution: Codex
# Displays a Plotly figure with the shared app configuration and forwards selection and key
# options to Streamlit.
def render_plot(figure, **options):
    return st.plotly_chart(figure, use_container_width=True, config=PLOT_CONFIG, **options)


# Assigned contribution: Codex
# Replaces the playback state for the given page prefix with a stopped timeline at frame zero.
def reset_playback(prefix):
    st.session_state[f"{prefix}_playback"] = Playback()


# Assigned contribution: Codex
# Builds playback controls for the saved times in seconds. The draw callback renders the active
# frame, while the page prefix isolates Streamlit session keys.
def player(times, prefix, draw):
    state_key = f"{prefix}_playback"
    state = st.session_state.setdefault(state_key, Playback())
    slider_key = f"{prefix}_time_slider"
    last_frame = len(times) - 1

    # Assigned contribution: Codex
    # Starts playback from the current frame, rewinds at the end, and records the monotonic time
    # used to advance frames.
    def start():
        state = st.session_state[state_key]
        if state.frame == last_frame:
            state.frame = 0
        state.playing = True
        state.last_tick = monotonic()

    # Assigned contribution: Codex
    # Stops the timeline while retaining the current frame.
    def pause():
        st.session_state[state_key].playing = False

    # Assigned contribution: Codex
    # Rewinds to the first frame and leaves the timeline paused.
    def reset():
        state = st.session_state[state_key]
        state.frame = 0
        state.playing = False

    # Assigned contribution: Codex
    # Copies the slider's selected index to playback state and pauses automatic advancement.
    def seek():
        state = st.session_state[state_key]
        state.frame = st.session_state[slider_key]
        state.playing = False

    with st.container(border=True):
        play, stop, rewind, _ = st.columns([1, 1, 1, 4])
        play.button("Play", key=f"{prefix}_play", type="primary", on_click=start,
                    disabled=state.playing, use_container_width=True)
        stop.button("Pause", key=f"{prefix}_pause", on_click=pause,
                    disabled=not state.playing, use_container_width=True)
        rewind.button("Reset", key=f"{prefix}_reset", on_click=reset, use_container_width=True)

    # Assigned contribution: Codex
    # Shows the current timestamp and slider, then calls the page-specific renderer for that
    # frame.
    def frame_content(frame):
        with st.container(border=True):
            st.markdown(f'<div class="player-time">{times[frame]:.2f} s</div>', unsafe_allow_html=True)
            st.session_state[slider_key] = frame
            st.select_slider("Time (s)", options=range(len(times)), key=slider_key,
                             format_func=lambda index: f"{times[index]:.2f}", on_change=seek)
        draw(frame)

    with st.container():
        if state.playing:
            # Assigned contribution: Codex
            # Advances by the elapsed number of frame periods, caps the index at the last
            # sample, and reruns the page when playback stops.
            @st.fragment(run_every=REFRESH_PERIOD)
            def advance():
                current = st.session_state[state_key]
                if not current.playing:
                    st.rerun()
                steps = int((monotonic() - current.last_tick) / FRAME_PERIOD)
                if steps:
                    current.frame = min(current.frame + steps, last_frame)
                    current.last_tick += steps * FRAME_PERIOD
                    if current.frame == last_frame:
                        current.playing = False
                        st.rerun()
                frame_content(current.frame)

            advance()
        else:
            with st.container():
                frame_content(state.frame)


# Assigned contribution: Eve Zhang
# Reads the selected chart points and updates the active compartment from the first valid point
# on the selection trace.
def change_compartment(chart_key=FLOW_CHART_KEY):
    selection = st.session_state[chart_key]["selection"]["points"]
    for point in selection:
        if point.get("curve_number") == 0 and point.get("customdata") in COMPARTMENTS:
            st.session_state["compartment"] = point["customdata"]
            break


# Assigned contribution: Eve Zhang
# Lists interval transfer rates in mg/s for the selected compartment, preserving signed
# peripheral exchanges and hiding negligible rates elsewhere.
def transfer_readout(data, frame, selected):
    rows = []
    for (source, target), rates in data.transfers.items():
        rate = float(rates[frame])
        if selected in (source, target) and (selected == "Peripheral Bed" or rate > 1e-12):
            source = COMPARTMENT_LABELS.get(source, source)
            target = COMPARTMENT_LABELS.get(target, target)
            rows.append(f"<div><dt>{source} → {target}</dt><dd>{rate:.4g} mg/s</dd></div>")
    st.caption(f"{COMPARTMENT_LABELS.get(selected, selected)} · transfer rates (mg/s)")
    if rows:
        st.markdown('<dl class="transfer-rates">' + "".join(rows) + "</dl>", unsafe_allow_html=True)
    else:
        st.caption("No transfer involving the selected compartment during this interval.")


# Assigned contribution: Codex
# Collects scenario and dose settings, obtains or reuses a simulation result, and connects its
# saved times to the playback controls.
def simulation_page():
    scenario_panel, settings_panel = st.columns([3, 1], gap="medium")
    with scenario_panel:
        scenario = st.radio("Scenario", tuple(SCENARIOS), horizontal=True, key="scenario",
                            on_change=reset_playback, args=("simulation",))
    dose = st.session_state.setdefault("active_dose", 1.0)
    with settings_panel, st.expander("Settings"):
        with st.form("dose_settings"):
            new_dose = st.number_input("Dose (mg)", min_value=0.1, max_value=10.0,
                                       value=dose, step=0.1, format="%.1f", key="demo_dose")
            if st.form_submit_button("Run Simulation", type="primary"):
                st.session_state["active_dose"] = dose = new_dose
                reset_playback("simulation")
    try:
        with st.container():
            data = cached_two_way(scenario, dose)
    except (OSError, ValueError, RuntimeError):
        st.error("This scenario could not be simulated. Check the model configuration and try again.")
        return
    st.caption(f"Synthetic scenario · {dose:g} mg simulated dose")
    st.session_state.setdefault("compartment", "Peripheral Bed")
    page_url = getattr(getattr(st, "context", None), "url", None)

    # Assigned contribution: Codex
    # Renders the selected frame's anatomy, concentration or amount readouts, vessel detail when
    # selected, and interval transfer map.
    def draw(frame):
        flow, detail = st.columns([1.25, 1], gap="medium")
        with flow, st.container(border=True):
            st.subheader("Compartment Flow")
            mode = st.radio("Anatomy quantity", ("Concentration", "Amount"), key="anatomy_quantity",
                            horizontal=True, label_visibility="collapsed")
            quantities, unit = anatomy_quantities(data, mode)
            figure = flow_diagram(data, frame, st.session_state["compartment"], mode=mode, page_url=page_url)
            render_plot(figure, key=FLOW_CHART_KEY,
                        on_select=change_compartment, selection_mode="points")
            caption = "Darker color means closer to that region’s peak in this simulation."
            if mode == "Concentration":
                caption += " Stomach and intestine show amount in mg."
            st.caption(caption)
            selected = st.radio("Compartment", COMPARTMENTS, horizontal=True, key="compartment",
                                format_func=lambda name: COMPARTMENT_LABELS.get(name, name))
            st.caption("Anatomy adapted from [BodyParts3D, © The Database Center for Life Science, "
                       "CC BY 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html).")
        with detail, st.container(border=True):
            if selected == "Peripheral Bed":
                st.subheader("Vessel & Tissue")
                vascular, tissue = st.columns(2)
                vascular.metric(f"Vascular {mode} ({unit})", f"{quantities['Vascular'][frame]:.4g}")
                tissue.metric(f"Tissue {mode} ({unit})", f"{quantities['Tissue'][frame]:.4g}")
                render_plot(concentration_chart(data.concentration, frame, data.x_edges, data.r_edges,
                                                radial=True, radius=data.radius), key="tissue_heatmap")
                st.caption("Dashed line: vessel wall.")
                render_plot(series_chart(data.time, {name: quantities[name] for name in ("Vascular", "Tissue")},
                                         frame=frame, y_label=f"{mode} ({unit})"), key="peripheral_amounts")
            else:
                st.subheader(selected)
                if selected in quantities:
                    values, quantity_label = quantities[selected], f"{mode} ({unit})"
                else:
                    values, quantity_label = data.amounts[:, COMPARTMENTS.index(selected)], "Amount (mg)"
                st.metric(quantity_label, f"{values[frame]:.4g}")
                render_plot(series_chart(data.time, {selected: values}, frame=frame, y_label=quantity_label,
                                         height=280), key="compartment_amount")

        with st.container(border=True):
            st.subheader("Transfer Map")
            st.caption("Dark arrows show drug transfer during the previous time interval.")
            render_plot(transfer_map(data, frame, selected), key=TRANSFER_MAP_KEY, selection_mode="points",
                        on_select=lambda: change_compartment(TRANSFER_MAP_KEY))
            transfer_readout(data, frame, selected)

    player(data.time, "simulation", draw)


# Assigned contribution: Eve Zhang
# Loads the bundled fine-grid report and overlays progress from the optional progress file when
# it refers to the same case.
def read_fine_report():
    report = json.loads((FIT_DIR / "fine_report.json").read_text(encoding="utf-8"))
    progress_file = FIT_DIR / "fine_progress.json"
    if progress_file.is_file():
        progress = json.loads(progress_file.read_text(encoding="utf-8"))
        if progress.get("case") == report.get("active"):
            report["progress"] = progress
    return report


# Assigned contribution: Victoria Liu
# Shows observations, model predictions, and RMSE for the selected fit dataset, plus the saved
# verification status for each route.
def fit_page():
    st.subheader("Acetaminophen Fit")
    stage = st.radio("Dataset", tuple(FIT_STAGES), horizontal=True, key="fit_dataset")
    try:
        curves, observed, rmse = read_fit(FIT_STAGES[stage])
    except (OSError, ValueError, KeyError, TypeError):
        st.info("Fit results are unavailable. Generate the calibration outputs to view this dataset.")
    else:
        with st.container(border=True):
            st.metric("RMSE (mg/L)", f"{rmse:.2f}")
            render_plot(fit_chart(curves, observed), key=f"fit_{FIT_STAGES[stage]}")
    with st.container(border=True):
        st.subheader("Fine-grid Status")
        try:
            labels = fine_grid_labels(read_fine_report())
        except (OSError, ValueError, KeyError, TypeError):
            st.info("Fine-grid status is unavailable.")
        else:
            iv, oral = st.columns(2)
            iv.markdown(f"**IV Reference**  \n{labels['iv']}")
            oral.markdown(f"**Oral Reference**  \n{labels['oral']}")


# Assigned contribution: Codex
# Runs the planar model for a constant or pulsed inlet and sets up playback for the
# concentration field and outlet series.
def planar_page():
    scenario = st.radio("Inlet", PLANAR_SCENARIOS, horizontal=True, key="planar_inlet",
                        on_change=reset_playback, args=("planar",))
    try:
        with st.container():
            data = cached_planar(scenario)
    except (OSError, ValueError, RuntimeError):
        st.error("The planar scenario could not be simulated. Check the model configuration and try again.")
        return
    inlet_duration = "Continuous inflow" if data.pulse_duration is None else f"{data.pulse_duration:g} s pulse"
    st.caption(f"{data.inlet_concentration:g} mg/L inlet · {inlet_duration}")

    # Assigned contribution: Codex
    # Renders the planar concentration heatmap and outlet readouts for the selected sample
    # index.
    def draw(frame):
        field, outlet = st.columns([1.25, 1], gap="medium")
        with field, st.container(border=True):
            st.subheader("Planar Concentration")
            render_plot(concentration_chart(data.concentration, frame, data.x_edges,
                                            data.y_edges, radial=False), key="planar_field")
        with outlet, st.container(border=True):
            st.subheader("Outlet Concentration")
            st.metric("Outlet Concentration (mg/L)", f"{data.outlet[frame]:.3f}")
            render_plot(series_chart(data.time, {"Outlet": data.outlet}, frame=frame,
                                     y_label="Concentration (mg/L)"), key="planar_outlet")

    player(data.time, "planar", draw)


# Assigned contribution: Codex
# Pauses both interactive timelines when the user changes the active view.
def stop_playback():
    for prefix in ("simulation", "planar"):
        state = st.session_state.get(f"{prefix}_playback")
        if state is not None:
            state.playing = False


# Assigned contribution: Codex
# Configures the Streamlit page, renders the view selector, and dispatches to the selected page
# renderer.
def main():
    st.set_page_config(page_title="Drug Transport Explorer", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title("Drug Transport Explorer")
    st.caption("Five-compartment model of drug distribution and tissue diffusion")
    page = st.radio("View", PAGES, horizontal=True, label_visibility="collapsed", key="view",
                    on_change=stop_playback)
    {"Simulation": simulation_page, "Fit & Validation": fit_page, "Planar Demo": planar_page}[page]()


if __name__ == "__main__":
    main()
