"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 11/14/2026
"""

from dataclasses import dataclass, field, replace

import numpy as np

MM3_TO_L = 1e-6


# Assigned contribution: Yudi Wu
# Stores the inlet, outlet, elimination, and signed wall mass rates in mg/s for a representative
# cylindrical unit.
@dataclass(frozen=True)
class TransportRates:
    """Single-unit drug rates, already converted to mg/s."""
    inlet_mg_s: float
    outlet_mg_s: float
    eliminated_mg_s: float
    wall_mg_s: float


# Assigned contribution: Chengjun Lu
# Holds saved cylindrical concentrations, grid geometry, and cumulative mass budgets. Summary
# outputs can omit the full concentration field.
@dataclass
class CylindricalVesselResult:
    time: np.ndarray
    x: np.ndarray
    r: np.ndarray
    theta: np.ndarray
    x_edges: np.ndarray
    r_edges: np.ndarray
    theta_edges: np.ndarray
    concentration: np.ndarray | None  # (frame, r, theta, x)
    cell_volumes: np.ndarray  # mm^3
    cross_section_areas: np.ndarray  # (r, theta), mm^2
    u_profile: np.ndarray  # sector-area averaged velocity, mm/s
    vessel_radius: float
    mass_in: np.ndarray  # cumulative boundary inflow, mg (excludes initial mass)
    mass_out: np.ndarray
    mass_stored: np.ndarray
    mass_eliminated: np.ndarray
    initial_mass_mg: float
    inlet_values: np.ndarray
    dt: float
    n_steps: int
    lumen_rows: np.ndarray
    tissue_rows: np.ndarray
    mass_blood: np.ndarray
    mass_tissue: np.ndarray
    mass_wall_net: np.ndarray  # signed cumulative blood -> tissue transfer, mg
    initial_blood_mass_mg: float
    initial_tissue_mass_mg: float
    outlet_values_mg_L: np.ndarray | None = None

    # Assigned contribution: Chengjun Lu
    # Computes volumetric cross-section flow in mm³/s by summing axial velocity times cell area.
    @property
    def flow_rate_mm3_s(self):
        return float(np.sum(self.u_profile * self.cross_section_areas))

    # Assigned contribution: Chengjun Lu
    # Returns the mass residual in mg at each saved time for the total, blood, or tissue budget.
    # An unknown compartment raises ValueError.
    def mass_balance_residual(self, compartment="total"):
        if compartment == "blood":
            return self.initial_blood_mass_mg + self.mass_in - self.mass_out - self.mass_wall_net - self.mass_blood
        if compartment == "tissue":
            return self.initial_tissue_mass_mg + self.mass_wall_net - self.mass_eliminated - self.mass_tissue
        if compartment != "total":
            raise ValueError("compartment must be total, blood, or tissue")
        return self.initial_mass_mg + self.mass_in - self.mass_out - self.mass_eliminated - self.mass_stored

    # Assigned contribution: Chengjun Lu
    # Returns the maximum absolute total-budget residual normalized by the available mass scale.
    def mass_balance_error(self):
        """Maximum budget residual over ALL saved frames, normalized by supply."""
        scale = max(self.initial_mass_mg + float(np.max(self.mass_in)),
                    float(np.max(self.mass_stored)), np.finfo(float).tiny)
        return float(np.max(np.abs(self.mass_balance_residual())) / scale)

    # Assigned contribution: Chengjun Lu
    # Returns separate normalized residual maxima for the total, blood, and tissue budgets using
    # one common mass scale.
    def mass_balance_errors(self):
        """All budgets use the same total initial-plus-administered mass scale."""
        scale = max(self.initial_mass_mg + float(np.max(self.mass_in)),
                    float(np.max(self.mass_stored)), np.finfo(float).tiny)
        return {name: float(np.max(np.abs(self.mass_balance_residual(name))) / scale)
                for name in ("total", "blood", "tissue")}

    # Assigned contribution: Yudi Wu
    # Returns the volume-weighted mean blood concentration in mg/L at each time. Summary results
    # recover the mean from stored blood mass and volume.
    def mean_lumen_concentration(self):
        volumes = self.cell_volumes[self.lumen_rows]
        if self.concentration is None:
            return self.mass_blood / (MM3_TO_L * volumes.sum())
        return np.sum(self.concentration[:, self.lumen_rows] * volumes, axis=(1, 2, 3)) / volumes.sum()

    # Assigned contribution: Yudi Wu
    # Returns the volume-weighted mean tissue concentration in mg/L. An absent tissue layer
    # raises ValueError.
    def mean_tissue_concentration(self):
        if not self.tissue_rows.any():
            raise ValueError("this result has no tissue layer")
        volumes = self.cell_volumes[self.tissue_rows]
        if self.concentration is None:
            return self.mass_tissue / (MM3_TO_L * volumes.sum())
        return np.sum(self.concentration[:, self.tissue_rows] * volumes, axis=(1, 2, 3)) / volumes.sum()

    # Assigned contribution: Yudi Wu
    # Returns the flow-weighted outlet concentration in mg/L, reusing saved outlet values when
    # present and returning zeros when flow is zero.
    def outlet_concentration(self):
        if self.outlet_values_mg_L is not None:
            return self.outlet_values_mg_L
        weights = self.u_profile * self.cross_section_areas
        if weights.sum() == 0:
            return np.zeros(len(self.time))
        return np.sum(self.concentration[..., -1] * weights, axis=(1, 2)) / weights.sum()

    # Assigned contribution: Yudi Wu
    # Copies the result with all stored concentrations and mass quantities multiplied by a
    # finite, nonnegative factor. Grid geometry stays the same.
    def scaled(self, factor):
        if not np.isfinite(factor) or factor < 0:
            raise ValueError("scale factor must be finite and non-negative")
        names = ("concentration", "outlet_values_mg_L", "mass_in", "mass_out", "mass_stored",
                 "mass_eliminated", "inlet_values", "initial_mass_mg", "mass_blood",
                 "mass_tissue", "mass_wall_net", "initial_blood_mass_mg", "initial_tissue_mass_mg")
        return replace(self, **{name: getattr(self, name) * factor for name in names if getattr(self, name) is not None})


# Assigned contribution: Victoria Liu
# Represents the finite-volume vessel and optional tissue layer on a radial, angular, and axial
# grid, with an axisymmetric mode.
@dataclass
class CylindricalVesselModel:
    diffusion_coefficient: float
    vessel_length: float
    vessel_radius: float
    blood_velocity: float
    nx: int = 200
    nr: int = 12
    ntheta: int = 16
    cfl: float = 0.4
    wall_permeability: float = 0.0
    tissue_thickness: float = 0.0
    tissue_diffusion: float = None
    tissue_uptake: float = 0.0
    nr_tissue: int = 8
    tissue_partition_coefficient: float = 1.0
    tissue_metabolism_s_inv: float = 0.0
    tissue_mesh_beta: float = 0.0
    axisymmetric: bool = field(default=False, kw_only=True)

    # Assigned contribution: Codex
    # Validates geometry and coefficients, builds cell and face geometry, and precomputes
    # velocity, flux coefficients, and the stable time step.
    def __post_init__(self):
        for name in ("vessel_length", "vessel_radius"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("diffusion_coefficient", "blood_velocity"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.axisymmetric:
            self.ntheta = 1  # The single angular cell represents the full annulus.
        for name, minimum in (("nx", 1), ("nr", 1), ("ntheta", 1 if self.axisymmetric else 3), ("nr_tissue", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not np.isfinite(self.cfl) or not 0 < self.cfl <= 1:
            raise ValueError("cfl must be in (0, 1]")
        for name in ("wall_permeability", "tissue_thickness", "tissue_metabolism_s_inv"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.tissue_uptake != 0:
            raise ValueError("tissue_uptake is the planar legacy option; use tissue_metabolism_s_inv")
        if not np.isfinite(self.tissue_mesh_beta) or self.tissue_mesh_beta < 0:
            raise ValueError("tissue_mesh_beta must be finite and non-negative")
        if not np.isfinite(self.tissue_partition_coefficient) or self.tissue_partition_coefficient <= 0:
            raise ValueError("tissue_partition_coefficient must be finite and positive")
        if self.tissue_thickness == 0:
            if self.wall_permeability > 0 or self.tissue_metabolism_s_inv > 0 or self.tissue_diffusion is not None:
                raise ValueError("permeability, tissue diffusion and metabolism require tissue_thickness > 0")
        self.D_t = self.tissue_diffusion if self.tissue_diffusion is not None else 0.3*self.diffusion_coefficient
        if self.tissue_thickness > 0 and (not np.isfinite(self.D_t) or self.D_t <= 0):
            raise ValueError("a tissue layer requires finite, positive tissue_diffusion")

        self.D = self.diffusion_coefficient
        self.L = self.vessel_length
        self.R = self.vessel_radius
        self.u_mean = self.blood_velocity
        self.nr_total = self.nr + (self.nr_tissue if self.tissue_thickness > 0 else 0)
        self.shape = (self.nr_total, self.ntheta, self.nx)
        self.dx = self.L / self.nx
        self.dr = self.R / self.nr
        self.dtheta = 2 * np.pi / self.ntheta
        self.x_edges = np.linspace(0, self.L, self.nx + 1)
        self.r_edges = np.linspace(0, self.R, self.nr + 1)
        if self.tissue_thickness > 0:
            if self.tissue_mesh_beta == 0:
                tissue_edges = np.linspace(0, self.tissue_thickness, self.nr_tissue + 1)
            else:
                s = np.linspace(0, 1, self.nr_tissue + 1)
                with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                    tissue_edges = self.tissue_thickness*np.expm1(self.tissue_mesh_beta*s)/np.expm1(self.tissue_mesh_beta)
            self.r_edges = np.concatenate((self.r_edges, self.R + tissue_edges[1:]))
        if not np.all(np.isfinite(self.r_edges)) or np.any(np.diff(self.r_edges) <= 0):
            raise ValueError("radial mesh must have finite, strictly increasing edges and positive volumes")
        self.theta_edges = np.linspace(0, 2 * np.pi, self.ntheta + 1)
        self.x = (self.x_edges[:-1] + self.x_edges[1:]) / 2
        self.r = (self.r_edges[:-1] + self.r_edges[1:]) / 2
        self.theta = (self.theta_edges[:-1] + self.theta_edges[1:]) / 2
        inner, outer = self.r_edges[:-1], self.r_edges[1:]
        self.radial_widths = outer - inner
        self.lumen_rows = np.arange(self.nr_total) < self.nr
        self.tissue_rows = ~self.lumen_rows
        self.D_row = np.where(self.lumen_rows, self.D, self.D_t)
        self.k_row = np.where(self.tissue_rows, self.tissue_metabolism_s_inv, 0.0)
        sector = 0.5 * (outer**2 - inner**2) * self.dtheta
        self.cross_section_areas = np.broadcast_to(sector[:, None], (self.nr_total, self.ntheta)).copy()
        self.cell_volumes = np.broadcast_to(self.cross_section_areas[..., None] * self.dx, self.shape).copy()
        if not np.all(np.isfinite(self.cell_volumes)) or np.any(self.cell_volumes <= 0):
            raise ValueError("cell volumes must be finite and strictly positive")
        self.radial_face_areas = np.broadcast_to(
            (self.r_edges * self.dtheta * self.dx)[:, None, None],
            (self.nr_total + 1, self.ntheta, self.nx))
        self.theta_face_areas = np.broadcast_to((self.radial_widths*self.dx)[:, None, None], self.shape)

        # Integrate the paraboloid over each sector: no empirical flow correction.
        speed = np.zeros(self.nr_total)
        speed[:self.nr] = 2*self.u_mean*(1-(inner[:self.nr]**2+outer[:self.nr]**2)/(2*self.R**2))
        self.u_profile = np.broadcast_to(speed[:, None], (self.nr_total, self.ntheta)).copy()
        self.volume_flux = self.u_profile * self.cross_section_areas
        self.flow_rate_mm3_s = float(self.volume_flux.sum())

        # Face conductances K = D A / d, mm^3/s. Boundary conductance is zero.
        self.K_x = self.D_row[:, None, None] * self.cross_section_areas[..., None] / self.dx
        self.K_r = np.zeros((self.nr_total + 1, self.ntheta, self.nx))
        for face in range(1, self.nr_total):
            if self.D_row[face-1] == 0 or self.D_row[face] == 0:
                continue
            left = self.radial_widths[face-1]/(2*self.D_row[face-1])
            right = self.radial_widths[face]/(2*self.D_row[face])
            if face == self.nr:
                if self.wall_permeability == 0:
                    continue
                resistance = left + 1/self.wall_permeability + right/self.tissue_partition_coefficient
            else:
                resistance = left + right
            self.K_r[face] = self.radial_face_areas[face] / resistance
        diffusion = self.K_r[:-1] + self.K_r[1:]
        if not self.axisymmetric:
            self.K_theta = self.D_row[:, None, None] * self.theta_face_areas / (self.r[:, None, None]*self.dtheta)
            diffusion += 2 * self.K_theta
        if self.tissue_rows.any():
            # q=G(cb-ct/K): tissue diagonal loss is G/K, not G.
            diffusion[self.nr] += self.K_r[self.nr]*(1/self.tissue_partition_coefficient - 1)
        diffusion[..., :-1] += self.K_x
        diffusion[..., 1:] += self.K_x
        # Factor 2 gives a forward-Euler bound for the MUSCL/van Leer outflow.
        flow = np.broadcast_to(2 * self.volume_flux[..., None], self.shape)
        metabolism = self.k_row[:, None, None]*self.cell_volumes
        loss_rate = (diffusion + flow + metabolism) / self.cell_volumes
        limiting_cell = np.unravel_index(np.argmax(loss_rate), self.shape)
        rate = loss_rate[limiting_cell]
        self.dt = self.cfl / rate if rate > 0 else float("inf")
        self.dt_limited_by = "flow" if flow[limiting_cell] >= diffusion[limiting_cell] else "diffusion"
        if metabolism[limiting_cell] > max(flow[limiting_cell], diffusion[limiting_cell]):
            self.dt_limited_by = "metabolism"

    # Assigned contribution: Victoria Liu
    # Constructs a cylindrical model from vessel parameters, forwarding the requested
    # axisymmetry setting.
    @classmethod
    def from_parameters(cls, p, *, axisymmetric=False):
        return cls(p.diffusion_coefficient_mm2_s, p.length_mm, p.radius_mm,
                   p.mean_velocity_mm_s, nx=p.nx, nr=p.nr, ntheta=p.ntheta, cfl=p.cfl,
                   wall_permeability=p.wall_permeability, tissue_thickness=p.tissue_thickness,
                   tissue_diffusion=p.tissue_diffusion, tissue_uptake=p.tissue_uptake,
                   nr_tissue=p.nr_tissue, tissue_partition_coefficient=p.tissue_partition_coefficient,
                   tissue_metabolism_s_inv=p.tissue_metabolism_s_inv, tissue_mesh_beta=p.tissue_mesh_beta,
                   axisymmetric=axisymmetric)

    # Assigned contribution: Yudi Wu
    # Returns the axial velocity field broadcast to the cylindrical concentration grid.
    def velocity_field(self):
        """Sector-average velocity, broadcast over all axial cells (mm/s)."""
        return np.broadcast_to(self.u_profile[..., None], self.shape).copy()

    # Assigned contribution: Yudi Wu
    # Evaluates the continuous axial velocity profile at radius r in mm.
    def continuous_velocity(self, r):
        """Pointwise Poiseuille profile, for plots and analytical comparisons."""
        return 2 * self.u_mean * np.maximum(1 - (np.asarray(r) / self.R)**2, 0)

    # Assigned contribution: Yudi Wu
    # Reconstructs axial face concentrations with a limiter and evaluates advective and
    # diffusive fluxes using the specified inlet concentration.
    def _axial_fluxes(self, c, c_in):
        ext = np.empty((self.nr_total, self.ntheta, self.nx + 4))
        ext[..., 2:-2] = c
        ext[..., :2] = c_in
        ext[..., -2:] = c[..., -1:]
        upstream2, upstream, downstream = ext[..., :-3], ext[..., 1:-2], ext[..., 2:-1]
        difference = upstream - upstream2
        ratio = np.zeros_like(difference)
        np.divide(downstream - upstream, difference, out=ratio, where=np.abs(difference) > 1e-14)
        limiter = (ratio + np.abs(ratio)) / (1 + np.abs(ratio))
        face_c = upstream + 0.5 * limiter * difference
        flux_x = self.volume_flux[..., None] * face_c
        flux_x[..., 1:-1] -= self.K_x * (c[..., 1:] - c[..., :-1])
        return flux_x

    # Assigned contribution: Yudi Wu
    # Returns cell concentration derivatives and the boundary, elimination, and wall rates. The
    # angular flux term is included for non-axisymmetric grids.
    def _rhs(self, c, c_in):
        flux_x = self._axial_fluxes(c, c_in)
        flux_r = np.zeros((self.nr_total + 1, self.ntheta, self.nx))
        flux_r[1:-1] = -self.K_r[1:-1] * (c[1:] - c[:-1])
        wall_rate = 0.0
        if self.tissue_rows.any():
            flux_r[self.nr] = self.K_r[self.nr]*(c[self.nr-1]-c[self.nr]/self.tissue_partition_coefficient)
            wall_rate = flux_r[self.nr].sum()
        net = flux_x[..., 1:] - flux_x[..., :-1] + flux_r[1:] - flux_r[:-1]
        if not self.axisymmetric:
            # Face k points from theta cell k to k+1, including the periodic seam.
            flux_theta = -self.K_theta * (np.roll(c, -1, axis=1) - c)
            net = net + flux_theta - np.roll(flux_theta, 1, axis=1)
        uptake = self.k_row[:, None, None]*c
        rates = MM3_TO_L * np.array([flux_x[..., 0].sum(), flux_x[..., -1].sum(),
                                    np.sum(uptake*self.cell_volumes), wall_rate])
        return -net / self.cell_volumes - uptake, rates

    # Assigned contribution: Yudi Wu
    # Evaluates transport for input cell concentrations and an inlet in mg/L, returning the
    # concentration derivative and a structured set of rates.
    def evaluate_transport(self, concentration, inlet):
        """Pure RHS evaluation; never advances time or modifies input/model state.

        concentration: cell averages in mg/L; inlet: mg/L. The returned drug
        rates are per representative unit, mg/s; wall rate is signed blood->tissue.
        """
        change, rates = self._rhs(concentration, inlet)
        return change, TransportRates(*map(float, rates))

    # Assigned contribution: Codex
    # Advances one two-stage time step using current and optional end-of-step inlet values,
    # returning updated concentrations and integrated mass transfers.
    def step(self, concentration, inlet, t=0.0, inlet_next=None, dt=None):
        if inlet_next is None:
            inlet_next = inlet
        if dt is None:
            dt = self.dt
        k1, rates1 = self._rhs(concentration, inlet)
        stage = concentration + dt * k1
        k2, rates2 = self._rhs(stage, inlet_next)
        return 0.5 * (concentration + stage + dt * k2), 0.5 * dt * (rates1 + rates2)

    # Assigned contribution: Codex
    # Integrates the vessel model over the requested duration in seconds, honoring inlet
    # breakpoints and saving fields and mass budgets at regular output times.
    def solve(self, inlet_concentration, duration, n_frames=121, initial="empty", max_dt=None):
        if not np.isfinite(duration) or duration < 0:
            raise ValueError("duration must be finite and non-negative")
        if isinstance(n_frames, bool) or not isinstance(n_frames, (int, np.integer)) or n_frames < 2:
            raise ValueError("n_frames must be an integer >= 2")
        if max_dt is not None and (not np.isfinite(max_dt) or max_dt <= 0):
            raise ValueError("max_dt must be finite and positive")
        cin = inlet_concentration if callable(inlet_concentration) else lambda t: float(inlet_concentration)

        # Assigned contribution: Codex
        # Evaluates the inlet at time t and rejects values that are negative or non-finite.
        def inlet(t):
            value = float(cin(t))
            if not np.isfinite(value) or value < 0:
                raise ValueError("inlet concentration must be finite and non-negative")
            return value

        if isinstance(initial, str):
            if initial not in ("empty", "filled"):
                raise ValueError("initial must be 'empty', 'filled', or a cell-average array")
            c = np.zeros(self.shape)
            if initial == "filled":
                c[self.lumen_rows] = inlet(0)
        else:
            c = np.array(initial, dtype=float, copy=True)
            if c.shape != self.shape or not np.all(np.isfinite(c)) or np.any(c < 0):
                raise ValueError(f"initial must be finite, non-negative, and have shape {self.shape}")

        dt_limit = min(self.dt, max_dt if max_dt is not None else float("inf"))
        events = sorted({float(t) for t in getattr(cin, "breakpoints", ()) if 0 < t <= duration})
        event_index = 0
        times = np.linspace(0, duration, n_frames)
        frames = np.empty((n_frames,) + self.shape)
        mass = np.zeros((n_frames, 4))
        stored = np.zeros(n_frames)
        blood = np.zeros(n_frames)
        tissue = np.zeros(n_frames)
        initial_mass = float(np.sum(c * self.cell_volumes) * MM3_TO_L)
        initial_blood = float(np.sum((c*self.cell_volumes)[self.lumen_rows])*MM3_TO_L)
        initial_tissue = float(np.sum((c*self.cell_volumes)[self.tissue_rows])*MM3_TO_L)
        frames[0], stored[0] = c, initial_mass
        blood[0], tissue[0] = initial_blood, initial_tissue
        totals = np.zeros(4)
        t, n_steps = 0.0, 0
        for frame in range(1, n_frames):
            while t < times[frame]:
                event = events[event_index] if event_index < len(events) else float("inf")
                target = min(times[frame], event)
                h = min(dt_limit, target - t)
                end = target if h == target - t else t + h
                if end <= t:
                    raise RuntimeError("time step cannot advance floating-point time")
                # The end of a bolus belongs to the preceding interval for RK2.
                endpoint = np.nextafter(end, t) if end == event else end
                c, moved = self.step(c, inlet(t), t, inlet(endpoint), dt=end - t)
                totals += moved
                t = end
                n_steps += 1
                if t == event:
                    event_index += 1
            frames[frame] = c
            mass[frame] = totals
            stored[frame] = np.sum(c * self.cell_volumes) * MM3_TO_L
            blood[frame] = np.sum((c*self.cell_volumes)[self.lumen_rows])*MM3_TO_L
            tissue[frame] = np.sum((c*self.cell_volumes)[self.tissue_rows])*MM3_TO_L

        return CylindricalVesselResult(
            time=times, x=self.x.copy(), r=self.r.copy(), theta=self.theta.copy(),
            x_edges=self.x_edges.copy(), r_edges=self.r_edges.copy(), theta_edges=self.theta_edges.copy(),
            concentration=frames, cell_volumes=self.cell_volumes.copy(),
            cross_section_areas=self.cross_section_areas.copy(), u_profile=self.u_profile.copy(),
            vessel_radius=self.R, mass_in=mass[:, 0], mass_out=mass[:, 1], mass_stored=stored,
            mass_eliminated=mass[:, 2], initial_mass_mg=initial_mass,
            inlet_values=np.array([inlet(t) for t in times]), dt=dt_limit, n_steps=n_steps,
            lumen_rows=self.lumen_rows.copy(), tissue_rows=self.tissue_rows.copy(),
            mass_blood=blood, mass_tissue=tissue, mass_wall_net=mass[:, 3],
            initial_blood_mass_mg=initial_blood, initial_tissue_mass_mg=initial_tissue)


# Assigned contribution: Victoria Liu
# Builds a cylindrical or planar model according to the supplied geometry setting and rejects
# unsupported geometries.
def create_model(parameters):
    """Default to a circular vessel; the legacy planar class remains public."""
    if parameters.geometry == "cylindrical":
        return CylindricalVesselModel.from_parameters(parameters)
    if parameters.geometry == "planar":
        from .vessel import VesselModel
        return VesselModel(parameters.diffusion_coefficient_mm2_s, parameters.length_mm,
                           parameters.radius_mm, parameters.mean_velocity_mm_s,
                           nx=parameters.nx, ny=parameters.ny, cfl=parameters.cfl,
                           wall_permeability=parameters.wall_permeability,
                           tissue_thickness=parameters.tissue_thickness,
                           tissue_diffusion=parameters.tissue_diffusion,
                           tissue_uptake=parameters.tissue_uptake)
    raise ValueError("geometry must be 'cylindrical' or 'planar'")
