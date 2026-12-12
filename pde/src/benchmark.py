"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 11/08/2026
Author: Claude
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import load_parameters, VesselModel

DURATION_S = 10.0

# Assigned contribution: Claude AI
# Times ten-second vessel solves at several transverse grid sizes and reports the time-step
# constraint, elapsed time, and time per cell per step.
def main():
    """
    Time one 10-second run for several grid sizes and print a table.

    Work = cells x time steps. The last column (time per cell per step)
    should stay roughly constant; if it does, the run time is explained
    by those two numbers alone.
    """
    print(f"{'ny':>4} {'cells':>7} {'dt (ms)':>8} {'set by':>10} {'steps':>7} "
          f"{'run (s)':>8} {'us/cell/step':>13}")
    for ny in (12, 24, 48, 96):
        model = VesselModel.from_parameters(load_parameters(ny=ny))
        start = time.perf_counter()
        model.solve(10.0, DURATION_S, 11)
        elapsed = time.perf_counter() - start
        steps = int(round(DURATION_S / model.dt))
        cells = model.nx * model.ny_total
        per = elapsed / (cells * steps) * 1e6
        print(f"{ny:>4} {cells:>7} {model.dt * 1000:8.2f} {model.dt_limited_by:>10} "
              f"{steps:>7} {elapsed:8.2f} {per:13.3f}")

if __name__ == "__main__":
    main()