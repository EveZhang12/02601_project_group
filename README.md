# Multiscale Drug Transport Model

**02-601 Programming for Scientists — Final Project**
Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang

This project simulates how a drug moves through the body at two scales at once:

- **Whole body:** a physiologically based pharmacokinetic (PBPK) model with stomach, intestine, liver and central blood compartments, for oral or IV dosing.
- **Single vessel:** a finite-volume advection–diffusion model of drug carried by blood flow through a small vessel, diffusing across the wall into surrounding tissue, where it can be partitioned and metabolized.

The two are coupled in both directions. The peripheral tissue in the body model is a real spatial PDE. Central blood feeds the vessel inlet, and whatever leaves the vessel outlet returns to central blood in the same time step. A Streamlit app lets you play back the simulations and explore them interactively.

---

## Installation

You need Python 3.10 or newer.

```bash
pip install numpy matplotlib plotly pillow streamlit pytest
```

**ffmpeg** is optional. If it is installed, animations are saved as MP4; otherwise they fall back to GIF.

---

## Quick start

```bash
# Run the test suite
python -m pytest tests/

# Generate the vessel figures and movies into docs/figures/
python scripts/run_vessel.py

# Launch the interactive explorer
python -m streamlit run app.py
```

---

## The models

### 1. Drug diffusivity (`diffusion.py`)

The diffusion coefficient comes from the **Stokes–Einstein** relation:

$$D = \frac{k_B T}{6 \pi \mu r}$$

If no particle radius is given, `r` is estimated from molecular weight by assuming a sphere of density 1.3 g/cm³. For acetaminophen (151.16 g/mol) in plasma at 37 °C, this gives D ≈ 5 × 10⁻⁴ mm²/s. With the default vessel (R = 0.1 mm, mean velocity 2 mm/s), the Péclet number is in the hundreds, so in the default vessel flow carries the drug much faster than it diffuses across.

### 2. Planar vessel (`vessel.py`)

The original 2-D model treats the vessel as a slab of half-width R and length L.

- **Velocity:** plane Poiseuille flow, u(y) = 1.5 ū (1 − (y/R)²).
- **Transport:** ∂c/∂t + u ∂c/∂x = D ∇²c.
- **Optional tissue layer:** a permeable wall (permeability P) connects the lumen to tissue rows. The tissue has its own diffusivity (0.3 D by default) and first-order uptake.
- **Inlet:** a constant concentration or a finite-duration bolus (`inlet.py`).

### 3. Cylindrical vessel (`cylindrical.py`)

This is the main local model: conservative finite volumes on an (r, θ, x) grid of a straight circular vessel.

- **Velocity:** the Hagen–Poiseuille paraboloid 2ū (1 − r²/R²), integrated exactly over each radial ring, so the discrete flow rate matches the continuous one.
- **Geometry:** the centreline is a zero-area face, so there is no singular point unknown. An axisymmetric mode collapses θ to a single cell.
- **Tissue annulus:** an optional layer outside the wall with
  - wall permeability,
  - a tissue-to-blood partition coefficient K (wall flux q = G (c_blood − c_tissue / K)),
  - tissue diffusivity,
  - first-order metabolism, and
  - an optional geometrically graded mesh (`tissue_mesh_beta`) that refines cells near the wall.
- **Mass bookkeeping:** separate ledgers for inflow, outflow, wall transfer and elimination. Blood, tissue and total mass balances can be checked independently.

### 4. Systemic PBPK model (`pbpk.py`)

There are four well-mixed compartments: **Stomach → Intestine → Liver ⇄ Central Blood**.

| Process | Parameter |
|---|---|
| Gastric emptying | `gastric_emptying_s_inv` |
| Intestinal absorption / fecal transit | `absorption_s_inv`, `intestinal_transit_s_inv` |
| First-pass gut metabolism | `gut_escape_fraction` |
| Hepatic blood exchange | `liver_flow_L_s`, `liver_partition` |
| Hepatic metabolism | `hepatic_intrinsic_clearance_L_s`, `unbound_blood_fraction` |
| Renal clearance | `renal_clearance_L_s` |
| Peripheral tissue flow / volume | `tissue_flow_L_s`, `tissue_volume_L`, `tissue_partition` |

Doses are `Dose` objects:

- **Oral:** an instant addition to the stomach.
- **IV:** an instant bolus into central blood, or a constant-rate infusion when `duration_s > 0`.

### 5. Two-way coupling (`twoway.py`)

The peripheral tissue bed is represented by **one cylindrical vessel PDE scaled by `n_units`**, the number of identical vessel units:

$$n_\text{units} = \frac{Q_\text{tissue}}{Q_\text{vessel}}$$

When the coupled parameters are built, the code checks that:

- the scaled vessel flow equals the systemic tissue flow,
- the scaled tissue-layer volume equals `tissue_volume_L`, and
- the local and systemic partition coefficients match.

At each step:

1. The current central-blood concentration is the vessel inlet.
2. n_units × (outlet − inlet) flux is returned to central blood.
3. The ODEs and the PDE advance together in one SSP-RK2 step.

There is no separate peripheral ODE and no precomputed blood curve.

The solver also:

- splits steps exactly at dose and infusion events,
- reports a global mass-balance residual and an interface residual (whether the exchange flux and the change in PDE inventory cancel),
- can store full concentration fields or only summary curves, and
- supports checkpoint and resume for long CPU runs.

### 6. Parameter sweeps (`sweep.py`)

`radius_cases` builds bolus runs that differ only in particle radius, for example a 0.5-nm small molecule up to a 50-nm nanoparticle. `run_sweep` runs them serially or across a `multiprocessing.Pool`, and returns the peak outlet concentration, peak time and arrival time for each case. Serial and parallel results are identical.

---

## Numerical methods

| Aspect | Choice |
|---|---|
| Spatial discretization | Cell-centred finite volumes |
| Advection | MUSCL reconstruction with the van Leer limiter (bounded, second order in smooth regions) |
| Diffusion | Central differences using face conductances K = D A / d; series resistances at material interfaces and across the wall |
| Time integration | Two-stage SSP Runge–Kutta (Heun) |
| Time step | `cfl` × the most restrictive of the flow, diffusion and metabolism limits; the model reports which one applies (`dt_limited_by`) |
| Inlet events | Steps are split exactly at bolus end times and dose events |
| Conservation | Mass ledgers are integrated alongside the solution and checked to round-off |

---

## Interactive explorer

```bash
python -m streamlit run app.py
```

The explorer has three pages.

- **Simulation:** IV bolus, IV infusion or oral dose through the coupled model, with an adjustable dose. Play back the run on:
  - an anatomical compartment diagram, colored by concentration or amount,
  - a clickable transfer map with live inter-compartment rates, and
  - a radial heat map of drug in the peripheral vessel and tissue.
- **Fit & Validation:** model predictions against observed mean ± SD plasma acetaminophen data for the IV training, oral training and oral holdout sets, with RMSE and the status of the fine-grid reference runs. This page reads its data from `artifacts/twoway_acetaminophen_fit/`.
- **Planar Demo:** constant-inlet and bolus runs of the 2-D planar vessel, with the outlet concentration over time.

The anatomy image is served as a static asset (`app/static/anatomy-torso.png`). Turn on `enableStaticServing` in `.streamlit/config.toml`. If the app cannot find a page URL, it embeds the image instead.

---

## Scripts

| Script | What it does |
|---|---|
| `scripts/run_vessel.py` | Velocity profile, constant-inlet wash-in snapshots and profiles, 1-s bolus snapshots, small drug vs 50-nm nanoparticle breakthrough curves, and MP4s. Options: `--out DIR`, `--no-movie`. |
| `scripts/run_sweep.py` | Sweeps particle radius from 0.5 to 50 nm, times serial vs parallel runs, prints a summary table and saves `radius_sweep.png`. Options: `--processes N`, `--skip-serial`, `--out DIR`. |
| `scripts/benchmark.py` | Times a 10-s run for ny = 12, 24, 48 and 96, and prints microseconds per cell per step to show that run time scales with cells × steps. |

Figures go to `docs/figures/` by default.

---

## Testing

```bash
python -m pytest tests/ -v
```

The suite uses coarse grids, so it runs in seconds. It checks:

- **Parameters:** JSON loading, overrides, and a plausible Stokes–Einstein value for paracetamol.
- **Setup:** the mean velocity matches the input, invalid wall and tissue settings are rejected, and the time-step limit switches from flow to diffusion as the grid is refined.
- **Conservation:**
  - a filled vessel stays uniform,
  - mass is conserved to 10⁻¹⁰ with and without tissue uptake, and
  - concentrations never go negative or overshoot the inlet.
- **Linearity:** scaling the inlet scales the solution exactly.
- **Helpers:** the outlet concentration is the flow-weighted average, and parallel sweeps match serial ones bit for bit.

---

## Contributors

- Chengjun Lu
- Victoria Liu
- Yudi Wu
- Eve Zhang

All four members worked across every part of the project. AI coding assistants (Claude and Codex) helped with parts of the implementation. Files that Claude authored or co-authored are marked in their headers.

---

## Acknowledgements

- The torso illustration and region mask were created by projecting, cropping, and coloring anatomical meshes from BodyParts3D 4.0. BodyParts3D, © The Database Center for Life Science, licensed under CC Attribution 4.0 International. [Asset source and license](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html)
- The observations shown in Fit & Validation come from the Open Systems Pharmacology Paracetamol-Model archive. The IV fitting data come from Liukas et al. (2011). The oral fitting and held-out data come from Rawlins et al. (1977). [Observation archive](https://github.com/Open-Systems-Pharmacology/Paracetamol-Model/tree/25c711511186ca64432a52320afa06f4a152f05e) · [Liukas et al.](https://pubmed.ncbi.nlm.nih.gov/21241071/) · [Rawlins et al.](https://pubmed.ncbi.nlm.nih.gov/862649/)
