"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 11/08/2026
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import (load_parameters, VesselModel, BolusInlet, stokes_einstein_mm2_s,
                 run_sweep)

# Assigned contribution: Claude AI
# Builds a reduced vessel model with keyword overrides to keep regression solves small.
def small_model(**kw):
    """A coarse model so each test runs in a fraction of a second."""
    return VesselModel(5.28e-4, 10.0, 0.1, 2.0, nx=60, ny=12, **kw)

# Assigned contribution: Claude AI
# Constructs a reduced-grid sweep case with a label and case-specific parameter overrides.
def small_case(label, **overrides):
    """A coarse, short sweep case."""
    settings = dict(nx=40, ny=8, inlet_kind="bolus")
    settings.update(overrides)
    return {"label": label, "overrides": settings, "duration_s": 2.0, "n_frames": 21}

# ---- parameters ----
# Assigned contribution: Victoria Liu
# Checks that the bundled JSON supplies the expected baseline vessel values.
def test_parameters_load_from_json():
    p = load_parameters()
    assert p.drug_name.startswith("Acetaminophen")
    assert p.inlet_concentration_mg_L == 10.0

# Assigned contribution: Victoria Liu
# Checks that keyword overrides replace values loaded from the JSON configuration.
def test_overrides_replace_json_values():
    p = load_parameters(molecular_radius_nm=50.0, ny=96)
    assert p.molecular_radius_nm == 50.0
    assert p.ny == 96
    assert p.diffusion_coefficient_mm2_s < 1e-5

# Assigned contribution: Victoria Liu
# Checks that the computed acetaminophen diffusivity falls in the expected physical range.
def test_paracetamol_diffusivity_is_plausible():
    assert 3e-4 < stokes_einstein_mm2_s(151.16, 1.2e-3) < 8e-4

# ---- model setup ----
# Assigned contribution: Yudi Wu
# Checks that the discretized flow profile reproduces the specified mean velocity.
def test_mean_velocity_matches_input():
    m = VesselModel(5.28e-4, 10.0, 0.1, 2.0, nx=10, ny=400)
    assert m.u_row.mean() == pytest.approx(2.0, rel=1e-3)

# Assigned contribution: Yudi Wu
# Checks that wall leakage requires a modeled tissue layer.
def test_leaky_wall_without_tissue_is_rejected():
    with pytest.raises(ValueError):
        small_model(wall_permeability=1e-2)

# Assigned contribution: Yudi Wu
# Checks that ny still counts the lumen grid when tissue is enabled.
def test_ny_keeps_its_meaning_with_tissue():
    m = small_model(wall_permeability=1e-2, tissue_thickness=0.05)
    assert m.ny == 12
    assert m.ny_total > m.ny

# Assigned contribution: Yudi Wu
# Checks that the active step-size restriction changes between flow and diffusion across the
# tested cases.
def test_time_step_limit_switches_from_flow_to_diffusion():
    assert VesselModel.from_parameters(load_parameters(ny=24)).dt_limited_by == "flow"
    assert VesselModel.from_parameters(load_parameters(ny=96)).dt_limited_by == "diffusion"

# ---- conservation and boundedness ----
# Assigned contribution: Yudi Wu
# Checks that the filled-vessel solution retains a uniform field under the matching inlet.
def test_filled_vessel_stays_uniform():
    r = small_model().solve(10.0, 2.0, 5, initial="filled")
    assert np.allclose(r.concentration[-1], 10.0, atol=1e-10)

# Assigned contribution: Yudi Wu
# Checks normalized mass balance for a pulsed inlet in the vessel without tissue.
def test_mass_is_conserved():
    r = small_model().solve(BolusInlet(10.0, 1.0), 5.0, 11)
    assert r.mass_balance_error() < 1e-10

# Assigned contribution: Chengjun Lu
# Checks mass conservation with tissue uptake and verifies that cumulative elimination becomes
# positive.
def test_mass_is_conserved_with_tissue_uptake():
    m = small_model(wall_permeability=1e-2, tissue_thickness=0.05, tissue_uptake=0.5)
    r = m.solve(10.0, 3.0, 7)
    assert r.mass_balance_error() < 1e-10
    assert r.mass_eliminated[-1] > 0

# Assigned contribution: Chengjun Lu
# Checks that the pulse concentration stays within expected bounds to numerical tolerance.
def test_no_negative_or_overshooting_values():
    r = small_model().solve(BolusInlet(10.0, 1.0), 5.0, 26)
    assert r.concentration.min() >= -1e-12
    assert r.concentration.max() <= 10.0 + 1e-12

# ---- linearity ----
# Assigned contribution: Chengjun Lu
# Checks that multiplying the inlet amplitude scales the concentration field and outlet series
# by the same factor.
def test_scaling_the_inlet_scales_the_answer_exactly():
    m = small_model()
    r1 = m.solve(BolusInlet(1.0, 1.0), 4.0, 9)
    r10 = m.solve(BolusInlet(10.0, 1.0), 4.0, 9)
    scaled = r1.scaled(10.0)
    assert np.allclose(scaled.concentration, r10.concentration, rtol=0, atol=1e-12)
    assert np.allclose(scaled.outlet_concentration(), r10.outlet_concentration(), atol=1e-12)
    assert scaled.mass_balance_error() < 1e-10

# ---- helpers ----
# Assigned contribution: Chengjun Lu
# Checks that the outlet value equals a velocity-weighted average of the final axial slice.
def test_outlet_concentration_is_flow_weighted_average():
    r = small_model().solve(BolusInlet(10.0, 1.0), 5.0, 11)
    k = 7
    expected = np.sum(r.u_profile * r.concentration[k][:, -1]) / np.sum(r.u_profile)
    assert r.outlet_concentration()[k] == pytest.approx(expected)

# Assigned contribution: Chengjun Lu
# Checks that a two-worker sweep reproduces the serial case order and outlet curves.
def test_parallel_sweep_matches_serial_sweep():
    cases = [small_case("small", molecular_radius_nm=0.5),
             small_case("nano", molecular_radius_nm=50.0)]
    serial = run_sweep(cases, parallel=False)
    parallel = run_sweep(cases, parallel=True, processes=2)
    assert [r["label"] for r in parallel] == ["small", "nano"]
    for a, b in zip(serial, parallel):
        assert np.array_equal(a["outlet"], b["outlet"])