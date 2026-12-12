"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 11/08/2026
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import run_sweep, radius_cases
from src.visualization import VesselVisualizer

RADII_NM = [0.5, 1, 2, 5, 10, 20, 50]   # small molecule up to a 50-nm nanoparticle

# Assigned contribution: Chengjun Lu
# Runs the supplied cases in serial or parallel and returns ordered results plus elapsed wall
# time in seconds.
def timed_sweep(cases, parallel, processes):
    """
    Run a sweep and measure how long it takes.

    Returns:
        tuple: (results, seconds)
    """
    start = time.perf_counter()
    results = run_sweep(cases, parallel=parallel, processes=processes)
    return results, time.perf_counter() - start

# Assigned contribution: Chengjun Lu
# Parses sweep settings, compares serial and parallel runs when requested, prints summary
# metrics, and saves the radius-sweep figure.
def main():
    """
    Run the sweep serially and in parallel, print the speedup, save the figure.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures"))
    ap.add_argument("--processes", type=int, default=None,
                    help="worker processes in the Pool (default: all cores)")
    ap.add_argument("--skip-serial", action="store_true", help="only run the parallel version")
    args = ap.parse_args()
    viz = VesselVisualizer(args.out)
    processes = args.processes or os.cpu_count()

    cases = radius_cases(RADII_NM, ny=96)
    print(f"{len(cases)} cases, Pool of {processes} processes, {os.cpu_count()} cores")

    if not args.skip_serial:
        serial, t_serial = timed_sweep(cases, parallel=False, processes=processes)
        print(f"serial:   {t_serial:.1f} s")
    parallel, t_parallel = timed_sweep(cases, parallel=True, processes=processes)
    print(f"parallel: {t_parallel:.1f} s")

    if not args.skip_serial:
        print(f"speedup:  {t_serial / t_parallel:.2f}x with {processes} processes")
        same = all(abs(a["peak_mg_L"] - b["peak_mg_L"]) < 1e-12 for a, b in zip(serial, parallel))
        print(f"serial and parallel results identical: {same}")

    print(f"\n{'radius':>8} {'D (mm^2/s)':>11} {'dt set by':>10} {'peak':>7} {'peak t':>7} "
          f"{'arrival':>8} {'run t':>6}")
    for r in parallel:
        print(f"{r['label']:>8} {r['D_mm2_s']:11.2e} {r['dt_limited_by']:>10} "
              f"{r['peak_mg_L']:7.2f} {r['peak_time_s']:7.2f} {r['arrival_s']:8.2f} "
              f"{r['run_time_s']:6.1f}")
    viz.plot_sweep(parallel, save="radius_sweep.png")

if __name__ == "__main__":
    main()