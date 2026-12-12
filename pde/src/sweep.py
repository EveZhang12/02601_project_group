"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 11/08/2026
"""

import time
from multiprocessing import Pool

import numpy as np
from .parameters import load_parameters
from .inlet import InletProfile
from .vessel import VesselModel

# Assigned contribution: Chengjun Lu
# Extracts peak outlet level, peak time, first crossing of one percent of inlet concentration,
# curve data, and mass-balance error.
def summarize(result, inlet_max):
    """
    Reduce one simulation to a few numbers worth comparing.
    """
    outlet = result.outlet_concentration()
    k_peak = int(np.argmax(outlet))
    reached = np.nonzero(outlet >= 0.01 * inlet_max)[0]
    arrival = float(result.time[reached[0]]) if len(reached) > 0 else float("nan")
    return {"peak_mg_L": float(outlet[k_peak]),
            "peak_time_s": float(result.time[k_peak]),
            "arrival_s": arrival,
            "time": result.time,
            "outlet": outlet,
            "mass_balance_error": result.mass_balance_error()}

# Assigned contribution: Chengjun Lu
# Loads overrides for one case, runs the configured vessel and inlet, and returns transport
# diagnostics and elapsed solve time.
def run_case(case):
    """
    Run one simulation
    """
    p = load_parameters(**case.get("overrides", {}))
    model = VesselModel.from_parameters(p)
    inlet = InletProfile.from_parameters(p)
    start = time.perf_counter()
    result = model.solve(inlet, case.get("duration_s", p.duration_s),
                         case.get("n_frames", p.n_frames))
    elapsed = time.perf_counter() - start
    out = {"label": case.get("label", ""),
           "overrides": case.get("overrides", {}),
           "D_mm2_s": p.diffusion_coefficient_mm2_s,
           "peclet": p.peclet_number(),
           "dt_limited_by": model.dt_limited_by,
           "run_time_s": elapsed}
    out.update(summarize(result, p.inlet_concentration_mg_L))
    return out

# Assigned contribution: Chengjun Lu
# Evaluates an ordered sequence of cases directly or with a multiprocessing pool, preserving the
# original case order in the returned list.
def run_sweep(cases, parallel=True, processes=None):
    """
    Run every case and return the results in the same order.
    """
    if not parallel:
        results = []
        for c in cases:
            results.append(run_case(c))
        return results
    with Pool(processes) as p:
        return p.map(run_case, cases)

# Assigned contribution: Chengjun Lu
# Creates labeled bolus cases for a list of particle radii in nm, applying shared simulation
# settings and optional overrides.
def radius_cases(radii_nm, duration_s=12.0, n_frames=241, **overrides):
    """
    Build bolus cases that differ only in particle radius.
    """
    cases = []
    for r in radii_nm:
        settings = {"inlet_kind": "bolus", "molecular_radius_nm": r}
        settings.update(overrides)
        cases.append({"label": f"{r:g} nm", "overrides": settings,
                      "duration_s": duration_s, "n_frames": n_frames})
    return cases