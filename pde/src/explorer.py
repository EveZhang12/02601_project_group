"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 11/20/2026
"""
import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from . import BolusInlet, ConstantInlet, Dose, TwoWayModel, VesselModel
from . import load_parameters, load_twoway_parameters
from .twoway import SYSTEMIC_COMPARTMENTS


ROOT = Path(__file__).resolve().parents[1]
FIT_DIR = ROOT / "artifacts" / "twoway_acetaminophen_fit"
COMPARTMENTS = (*SYSTEMIC_COMPARTMENTS, "Peripheral Bed")
COMPARTMENT_LABELS = {"Peripheral Bed": "Peripheral Tissue"}
SCENARIOS = {
    "IV Bolus": ("iv", 30, 0),
    "IV Infusion": ("iv", 90, 30),
    "Oral Dose": ("oral", 180, 0),
}
PLANAR_SCENARIOS = ("Constant Inlet", "Bolus")
FIT_STAGES = {"IV Training": "iv", "Oral Training": "oral", "Oral Holdout": "holdout"}


# Assigned contribution: Eve Zhang
# Bundles sampled coupled-model amounts, concentrations, transfer rates, and vessel-grid
# geometry for the interactive timeline.
@dataclass(frozen=True)
class TwoWayPlayback:
    time: np.ndarray
    amounts: np.ndarray
    vascular_amount: np.ndarray
    tissue_amount: np.ndarray
    concentrations: dict[str, np.ndarray]
    transfers: dict[tuple[str, str], np.ndarray]
    concentration: np.ndarray
    x_edges: np.ndarray
    r_edges: np.ndarray
    radius: float
    dose_target: str
    infusion_end: float


# Assigned contribution: Eve Zhang
# Bundles sampled planar concentration fields, grid edges, outlet values, and inlet settings for
# the planar timeline.
@dataclass(frozen=True)
class PlanarPlayback:
    time: np.ndarray
    concentration: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    outlet: np.ndarray
    inlet_concentration: float
    pulse_duration: float | None


# Assigned contribution: Eve Zhang
# Converts cumulative model exchanges into displayed interval transfer rates in mg/s, including
# directional systemic exchanges.
def transfer_rates(result):
    """Convert cumulative exchanges to mean rates over adjacent saved frames."""
    dt = np.diff(result.time)
    systemic = result.parameters.systemic
    local = result.local_result
    units = result.parameters.n_units

    # Assigned contribution: Eve Zhang
    # Converts cumulative mass differences to mean rates over consecutive saved times and
    # supplies a first-frame value.
    def interval_rates(amounts):
        return np.r_[0.0, amounts / dt]

    stomach, intestine = result.systemic_amounts_mg[:, :2].T
    # The presets use a single dose at t=0, so later stomach losses all enter the intestine.
    gastric = np.maximum(-np.diff(stomach), 0.0)
    removed_from_intestine = np.maximum(gastric - np.diff(intestine), 0.0)
    intestinal_rate = systemic.absorption_s_inv + systemic.intestinal_transit_s_inv
    liver_fraction = systemic.gut_escape_fraction * systemic.absorption_s_inv
    liver_fraction = liver_fraction / intestinal_rate if intestinal_rate else 0.0

    hepatic = interval_rates(np.diff(result.hepatic_exchange_mg))
    return {
        ("Stomach", "Intestine"): interval_rates(gastric),
        ("Intestine", "Liver"): interval_rates(removed_from_intestine * liver_fraction),
        ("Central Blood", "Liver"): np.maximum(hepatic, 0.0),
        ("Liver", "Central Blood"): np.maximum(-hepatic, 0.0),
        ("Central Blood", "Peripheral Bed"): interval_rates(units * np.diff(local.mass_in)),
        ("Peripheral Bed", "Central Blood"): interval_rates(units * np.diff(local.mass_out)),
    }


# Assigned contribution: Victoria Liu
# Loads the scenario and dose, solves the axisymmetric coupled model on the display grid, and
# packages concentrations and transfers for playback.
def solve_two_way(scenario, dose_mg, config=ROOT / "data" / "twoway_demo.json"):
    route, duration, infusion = SCENARIOS[scenario]
    parameters = load_twoway_parameters(config)
    vessel = replace(parameters.vessel, nx=12, nr=3, nr_tissue=8)
    model = TwoWayModel(replace(parameters, vessel=vessel), axisymmetric=True)
    result = model.solve([Dose(route, dose_mg, duration_s=infusion)], duration,
                         n_frames=121, store_fields=True)
    local = result.local_result
    vascular = result.peripheral_vascular_amount_mg
    tissue = result.peripheral_tissue_amount_mg
    return TwoWayPlayback(
        time=result.time,
        amounts=np.column_stack((result.systemic_amounts_mg, vascular + tissue)),
        vascular_amount=vascular,
        tissue_amount=tissue,
        concentrations={
            "Central Blood": result.blood_concentration,
            "Liver": result.liver_concentration,
            "Vascular": local.mean_lumen_concentration(),
            "Tissue": local.mean_tissue_concentration(),
        },
        transfers=transfer_rates(result),
        concentration=local.concentration[:, :, 0, :],
        x_edges=local.x_edges,
        r_edges=local.r_edges,
        radius=local.vessel_radius,
        dose_target="Stomach" if route == "oral" else "Central Blood",
        infusion_end=infusion,
    )


# Assigned contribution: Eve Zhang
# Returns the named time series for the selected anatomy display mode together with its common
# unit, mg or mg/L.
def anatomy_quantities(data, mode):
    """Series colored on the body diagram, with one common unit per mode."""
    if mode == "Concentration":
        return data.concentrations, "mg/L"
    amounts = {name: data.amounts[:, i] for i, name in enumerate(SYSTEMIC_COMPARTMENTS)}
    amounts.update(Vascular=data.vascular_amount, Tissue=data.tissue_amount)
    return amounts, "mg"


# Assigned contribution: Yudi Wu
# Builds a planar model for the specified inlet scenario and returns its time series, grid
# edges, and concentration field for playback.
def solve_planar(scenario):
    parameters = load_parameters(geometry="planar", nx=60, ny=16)
    concentration = parameters.inlet_concentration_mg_L
    pulse_duration = None if scenario == "Constant Inlet" else parameters.bolus_duration_s
    inlet = ConstantInlet(concentration) if pulse_duration is None else BolusInlet(concentration, pulse_duration)
    vessel = VesselModel.from_parameters(parameters)
    result = vessel.solve(inlet, parameters.duration_s, n_frames=121)
    return PlanarPlayback(
        time=result.time,
        concentration=result.concentration,
        x_edges=np.linspace(0.0, parameters.length_mm, len(result.x) + 1),
        y_edges=np.linspace(-parameters.radius_mm, parameters.radius_mm, len(result.y) + 1),
        outlet=result.outlet_concentration(),
        inlet_concentration=concentration,
        pulse_duration=pulse_duration,
    )


# Assigned contribution: Victoria Liu
# Loads the predictions, observations, and stored RMSE for one dataset. Missing prediction or
# observation rows raise ValueError.
def read_fit(stage, folder=FIT_DIR):
    # Assigned contribution: Victoria Liu
    # Reads the requested CSV from the fit folder, retaining rows for the selected stage sorted
    # by simulated time.
    def table(name):
        with (folder / name).open(encoding="utf-8", newline="") as stream:
            return sorted((row for row in csv.DictReader(stream) if row["stage"] == stage),
                          key=lambda row: float(row["time_s"]))

    curves = table("curves.csv")
    observed = table("observed_vs_predicted.csv")
    if not curves or not observed:
        raise ValueError(f"No fit data for {stage}.")
    with (folder / "fit_summary.json").open(encoding="utf-8") as stream:
        rmse = float(json.load(stream)["datasets"][stage]["rmse_mg_L"])
    return curves, observed, rmse


# Assigned contribution: Victoria Liu
# Returns per-route display labels using completed comparison results or the saved progress and
# planned durations.
def fine_grid_labels(report):
    """Format each saved window independently of the supervisor's overall status."""
    active = report.get("active", "")
    progress = report.get("progress", {})
    windows = report.get("planned_windows_s", {})
    cases = report.get("cases", {})
    status = report.get("status", "")
    labels = {}
    for route in ("iv", "oral"):
        duration = windows.get(route)
        target = f" of {duration:g} s" if duration is not None else ""
        case = cases.get(route, {})
        if case.get("completed_simulated_s") is not None:
            outcome = "Passed" if case.get("passed") else "Comparison failed"
            labels[route] = f"{outcome} · {case['completed_simulated_s']:g} s"
        elif active.startswith(f"{route}_") and status == "paused":
            time = progress.get("simulated_s")
            if time is None and route == "iv":
                time = report.get("snapshot_time_s")
            position = f" · {time:.3f} s{target}" if time is not None else ""
            labels[route] = f"Paused{position}"
        elif active.startswith(f"{route}_") and status in {"running", "resuming_iv", "running_oral"}:
            labels[route] = "Running"
        elif (active.startswith(f"{route}_") and status in {"verification_failed", "comparison_failed"}):
            labels[route] = "Verification failed"
        else:
            suffix = f" · {duration:g} s planned" if duration is not None else ""
            labels[route] = f"Pending{suffix}"
    return labels
