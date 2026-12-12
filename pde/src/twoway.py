"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 11/22/2026
"""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np

from .cylindrical import CylindricalVesselModel, CylindricalVesselResult, MM3_TO_L
from .parameters import VesselParameters
from .pbpk import PBPKParameters, Dose

SYSTEMIC_COMPARTMENTS = ("Stomach", "Intestine", "Liver", "Central Blood")
DEFAULT_PARAMETERS = Path(__file__).resolve().parents[1] / "data" / "twoway_demo.json"


# Assigned contribution: Victoria Liu
# Groups systemic and vessel parameters with the scale factor for the representative peripheral
# bed.
@dataclass(frozen=True)
class TwoWayParameters:
    systemic: PBPKParameters
    vessel: VesselParameters
    n_units: float | None = None

    # Assigned contribution: Codex
    # Validates the bed scale and consistency of vessel geometry, flow, and the coupled systemic
    # configuration.
    def __post_init__(self):
        if not isinstance(self.systemic, PBPKParameters) or not isinstance(self.vessel, VesselParameters):
            raise ValueError("systemic and vessel must be their respective parameter objects")
        v, p = self.vessel, self.systemic
        if v.geometry != "cylindrical" or v.tissue_thickness <= 0:
            raise ValueError("two-way coupling requires a cylindrical vessel with a tissue layer")
        model = CylindricalVesselModel.from_parameters(v)
        n = self.n_units
        if n is None:
            if model.flow_rate_mm3_s <= 0 or p.tissue_flow_L_s <= 0:
                raise ValueError("zero flow requires an explicit positive n_units")
            n = p.tissue_flow_L_s/(model.flow_rate_mm3_s*MM3_TO_L)
        if not np.isfinite(n) or n <= 0:
            raise ValueError("n_units must be finite and positive")
        object.__setattr__(self, "n_units", float(n))
        flow_atol = 1e-14 if p.tissue_flow_L_s == 0 else 0.0
        if not np.isclose(n*model.flow_rate_mm3_s*MM3_TO_L, p.tissue_flow_L_s, rtol=1e-10, atol=flow_atol):
            raise ValueError("n_units * vessel flow must equal tissue_flow_L_s")
        tissue_volume = n*float(model.cell_volumes[model.tissue_rows].sum())*MM3_TO_L
        if not np.isclose(tissue_volume, p.tissue_volume_L, rtol=1e-10, atol=0):
            raise ValueError("scaled tissue geometry must equal tissue_volume_L")
        if not np.isclose(v.tissue_partition_coefficient, p.tissue_partition, rtol=1e-12, atol=0):
            raise ValueError("systemic and local tissue partition coefficients must match")

    # Assigned contribution: Victoria Liu
    # Serializes the coupled configuration into dictionaries for the systemic and vessel inputs
    # and the bed scale.
    def to_dict(self):
        return {"systemic": self.systemic.to_dict(), "vessel": self.vessel.to_dict(), "n_units": self.n_units}


# Assigned contribution: Victoria Liu
# Loads a JSON coupled-model configuration and constructs validated systemic and vessel
# parameter objects.
def load_twoway_parameters(path=DEFAULT_PARAMETERS):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return TwoWayParameters(PBPKParameters(**data["systemic"]), VesselParameters(**data["vessel"]), data.get("n_units"))


# Assigned contribution: Chengjun Lu
# Holds the jointly sampled systemic amounts, local vessel results, and cumulative exchange and
# elimination ledgers.
@dataclass
class TwoWayResult:
    time: np.ndarray
    systemic_amounts_mg: np.ndarray  # (sample,4), NO peripheral ODE state
    local_result: CylindricalVesselResult  # single representative unit
    ode_losses_mg: np.ndarray  # fecal, gut metabolism, liver metabolism, renal
    administered_mg: np.ndarray
    initial_mass_mg: float  # all four systemic amounts + scaled initial PDE inventory, pre-dose
    initial_systemic_amounts_mg: np.ndarray
    parameters: TwoWayParameters
    doses: tuple
    central_exchange_mg: np.ndarray  # cumulative bed -> central (signed)
    hepatic_exchange_mg: np.ndarray  # cumulative central -> liver (signed)
    interface_residual_mg: np.ndarray
    stats: dict

    # Assigned contribution: Chengjun Lu
    # Returns the sampled central blood concentration in mg/L from mass divided by the central
    # blood volume.
    @property
    def blood_concentration(self):
        return self.systemic_amounts_mg[:, 3]/self.parameters.systemic.blood_volume_L

    # Assigned contribution: Chengjun Lu
    # Returns the sampled liver concentration in mg/L by dividing liver drug amount by liver
    # volume.
    @property
    def liver_concentration(self):
        return self.systemic_amounts_mg[:, 2]/self.parameters.systemic.liver_volume_L

    # Assigned contribution: Chengjun Lu
    # Scales the representative vessel's blood mass to the total peripheral vascular amount in
    # mg.
    @property
    def peripheral_vascular_amount_mg(self):
        return self.parameters.n_units*self.local_result.mass_blood

    # Assigned contribution: Chengjun Lu
    # Scales the representative tissue inventory to the total peripheral tissue amount in mg.
    @property
    def peripheral_tissue_amount_mg(self):
        return self.parameters.n_units*self.local_result.mass_tissue

    # Assigned contribution: Chengjun Lu
    # Scales the representative tissue's cumulative elimination to the total peripheral mass
    # removed in mg.
    @property
    def peripheral_eliminated_mg(self):
        return self.parameters.n_units*self.local_result.mass_eliminated

    # Assigned contribution: Chengjun Lu
    # Sums systemic, peripheral blood, and peripheral tissue mass at each saved time in mg.
    @property
    def stored_mass_mg(self):
        return self.systemic_amounts_mg.sum(axis=1)+self.peripheral_vascular_amount_mg+self.peripheral_tissue_amount_mg

    # Assigned contribution: Eve Zhang
    # Returns the per-frame discrepancy between supplied mass and mass stored or eliminated, in
    # mg.
    def mass_balance_residual(self):
        return self.initial_mass_mg+self.administered_mg-self.stored_mass_mg-self.ode_losses_mg.sum(axis=1)-self.peripheral_eliminated_mg

    # Assigned contribution: Yudi Wu
    # Returns the normalization scale for mass checks from initial and administered mass,
    # bounded away from zero.
    def mass_scale_mg(self):
        return max(self.initial_mass_mg+float(self.administered_mg.max()), np.finfo(float).tiny)

    # Assigned contribution: Eve Zhang
    # Returns the largest absolute total mass residual over saved times divided by the mass
    # scale.
    def mass_balance_error(self):
        return float(np.max(np.abs(self.mass_balance_residual()))/self.mass_scale_mg())

    # Assigned contribution: Yudi Wu
    # Returns the largest absolute discrepancy in central-to-peripheral interface accounting
    # divided by the mass scale.
    def interface_balance_error(self):
        return float(np.max(np.abs(self.interface_residual_mg))/self.mass_scale_mg())

    # Assigned contribution: Victoria Liu
    # Checks the central blood ledger by comparing its saved inventory with its initial mass, IV
    # dosing, and cumulative fluxes and losses.
    def central_mass_balance_residual(self):
        iv = np.zeros(len(self.time))
        for d in self.doses:
            if d.route == "iv":
                fraction = (self.time >= d.time_s) if d.duration_s == 0 else np.clip((self.time-d.time_s)/d.duration_s, 0, 1)
                iv += d.amount_mg*fraction
        return (self.initial_systemic_amounts_mg[3]+iv-self.hepatic_exchange_mg-self.ode_losses_mg[:, 3]
                +self.central_exchange_mg-self.systemic_amounts_mg[:, 3])


# Assigned contribution: Codex
# Couples the four systemic amounts to the representative cylindrical transport grid and
# advances both with a shared time step.
class TwoWayModel:
    """Joint solver. In axisymmetric mode, local arrays have shape (r, 1, x)."""

    # Assigned contribution: Codex
    # Copies and validates parameters, constructs the local model, and combines transport and
    # systemic constraints into the step limit.
    def __init__(self, parameters=None, *, axisymmetric=False):
        self.parameters = deepcopy(parameters if parameters is not None else load_twoway_parameters())
        # Revalidate copies so later mutations of user parameter objects cannot
        # silently change an already-built geometry or the coupling scale.
        self.parameters = TwoWayParameters(self.parameters.systemic, self.parameters.vessel, self.parameters.n_units)
        self.local_model = CylindricalVesselModel.from_parameters(self.parameters.vessel, axisymmetric=axisymmetric)
        p = self.parameters.systemic
        self.n_units = self.parameters.n_units
        losses = [p.gastric_emptying_s_inv, p.absorption_s_inv+p.intestinal_transit_s_inv,
                  (p.liver_flow_L_s+p.unbound_blood_fraction*p.hepatic_intrinsic_clearance_L_s)/(p.liver_partition*p.liver_volume_L),
                  (p.liver_flow_L_s+p.renal_clearance_L_s+p.tissue_flow_L_s)/p.blood_volume_L]
        rate = max(losses)
        self.macro_dt = self.parameters.vessel.cfl/rate if rate > 0 else float("inf")
        self.dt = min(self.local_model.dt, self.macro_dt)
        self.volume_litres = self.local_model.cell_volumes*MM3_TO_L

    # Assigned contribution: Codex
    # Computes systemic and local derivatives, transport ledgers in mg/s, and the instantaneous
    # interface closure residual.
    def evaluate_rhs(self, systemic_amounts, concentration, infusion_rate_mg_s=0.0):
        """Pure joint RHS. Returned ledgers: four ODE losses, four local fluxes,
        signed central exchange, and signed hepatic exchange. All rates in mg/s.
        """
        p, n = self.parameters.systemic, self.n_units
        dc, transport = self.local_model.evaluate_transport(concentration, systemic_amounts[3]/p.blood_volume_L)
        da, ledgers = self._systemic_rates(systemic_amounts, transport, infusion_rate_mg_s)
        # The independently summed spatial RHS checks cancellation of internal fluxes.
        interface_rate_residual = ledgers[8]+n*(float(np.sum(dc*self.volume_litres))+transport.eliminated_mg_s)
        return da, dc, ledgers, interface_rate_residual

    # Assigned contribution: Codex
    # Evaluates gastric emptying, absorption, systemic clearance, liver exchange, and net
    # exchange with the peripheral bed.
    def _systemic_rates(self, systemic_amounts, transport, infusion_rate_mg_s):
        p, n = self.parameters.systemic, self.n_units
        stomach, intestine, liver, blood = systemic_amounts
        cb = blood/p.blood_volume_L
        cv_liver = liver/(p.liver_partition*p.liver_volume_L)
        gastric = p.gastric_emptying_s_inv*stomach
        absorbed = p.absorption_s_inv*intestine
        fecal = p.intestinal_transit_s_inv*intestine
        gut_metabolism = (1-p.gut_escape_fraction)*absorbed
        hepatic_exchange = p.liver_flow_L_s*(cb-cv_liver)
        hepatic_metabolism = p.hepatic_intrinsic_clearance_L_s*p.unbound_blood_fraction*cv_liver
        renal = p.renal_clearance_L_s*cb
        central_exchange = n*(transport.outlet_mg_s-transport.inlet_mg_s)
        da = np.array([-gastric, gastric-absorbed-fecal,
                       absorbed-gut_metabolism+hepatic_exchange-hepatic_metabolism,
                       infusion_rate_mg_s-hepatic_exchange-renal+central_exchange])
        ledgers = np.array([fecal, gut_metabolism, hepatic_metabolism, renal,
                            transport.inlet_mg_s, transport.outlet_mg_s,
                            transport.eliminated_mg_s, transport.wall_mg_s, central_exchange, hepatic_exchange])
        return da, ledgers

    # Assigned contribution: Codex
    # Advances both models by one two-stage step and returns updated states, integrated ledgers,
    # and the stage interface residuals.
    def step(self, amounts, concentration, infusion_rate_mg_s=0.0, dt=None):
        h = self.dt if dt is None else dt
        da1, dc1, ledger1, residual1 = self.evaluate_rhs(amounts, concentration, infusion_rate_mg_s)
        a1, c1 = amounts+h*da1, concentration+h*dc1
        da2, dc2, ledger2, residual2 = self.evaluate_rhs(a1, c1, infusion_rate_mg_s)
        return (0.5*(amounts+a1+h*da2), 0.5*(concentration+c1+h*dc2),
                0.5*h*(ledger1+ledger2), np.abs([residual1, residual2]))

    # Assigned contribution: Codex
    # Runs a dosing schedule with optional initial states, output sampling, field storage, and a
    # progress callback, returning the coupled result.
    def solve(self, doses, duration, n_frames=201, initial_systemic_amounts=None,
              initial_local="empty", max_dt=None, *, backend="cpu", method="ssprk2",
              sample_times_s=None, store_fields=True, progress_callback=None):
        """Integrate with optional sampling, curve-only storage, and progress reporting.

        progress_callback(simulated_s, duration_s, accepted_steps) receives completed
        samples after the CPU or CUDA state has been synchronized.
        """
        return self._solve(doses, duration, n_frames, initial_systemic_amounts, initial_local,
                           max_dt, backend=backend, method=method, sample_times_s=sample_times_s,
                           store_fields=store_fields, progress_callback=progress_callback)

    # Assigned contribution: Codex
    # Validates inputs, integrates between dose and output events, and accumulates budgets.
    # Optional checkpoint state enables resuming supported CPU summary runs.
    def _solve(self, doses, duration, n_frames=201, initial_systemic_amounts=None,
               initial_local="empty", max_dt=None, *, backend="cpu", method="ssprk2",
               sample_times_s=None, store_fields=True, progress_callback=None,
               resume_state=None, checkpoint_callback=None):
        if backend not in ("cpu", "cuda"):
            raise ValueError("backend must be 'cpu' or 'cuda'")
        if method not in ("ssprk2", "imex"):
            raise ValueError("method must be 'ssprk2' or 'imex'")
        if method == "imex" and (backend != "cpu" or not self.local_model.axisymmetric):
            raise ValueError("The legacy 'imex' option requires an axisymmetric CPU model")
        if (resume_state is not None or checkpoint_callback is not None) and (store_fields or backend != "cpu"):
            raise ValueError("Checkpoints require a CPU run with summary output")
        if not np.isfinite(duration) or duration < 0:
            raise ValueError("duration must be finite and non-negative")
        if isinstance(n_frames, bool) or not isinstance(n_frames, (int, np.integer)) or n_frames < 2:
            raise ValueError("n_frames must be an integer >= 2")
        if max_dt is not None and (not np.isfinite(max_dt) or max_dt <= 0):
            raise ValueError("max_dt must be finite and positive")
        doses = tuple(doses)
        if any(not isinstance(d, Dose) for d in doses):
            raise ValueError("doses must contain Dose objects")
        a = np.zeros(4) if initial_systemic_amounts is None else np.array(initial_systemic_amounts, dtype=float, copy=True)
        if a.shape != (4,) or not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError("initial_systemic_amounts must contain FOUR finite non-negative amounts")
        initial_a = a.copy()
        m = self.local_model
        if isinstance(initial_local, str):
            if initial_local not in ("empty", "filled"):
                raise ValueError("initial_local must be 'empty', 'filled', or a cell-average array")
            c = np.zeros(m.shape)
            if initial_local == "filled":
                c[m.lumen_rows] = a[3]/self.parameters.systemic.blood_volume_L  # PRE-dose
        else:
            c = np.array(initial_local, dtype=float, copy=True)
            if c.shape != m.shape or not np.all(np.isfinite(c)) or np.any(c < 0):
                raise ValueError(f"initial_local must be finite, non-negative, and have shape {m.shape}")
        initial_blood = float(np.sum((c*self.volume_litres)[m.lumen_rows]))
        initial_tissue = float(np.sum((c*self.volume_litres)[m.tissue_rows]))
        initial_total = float(a.sum())+self.n_units*(initial_blood+initial_tissue)

        boluses = {}
        boundaries = {0.0, float(duration)}
        for d in doses:
            if d.time_s > duration:
                continue
            boundaries.add(float(d.time_s))
            if d.duration_s == 0:
                change = boluses.setdefault(float(d.time_s), np.zeros(4))
                change[0 if d.route == "oral" else 3] += d.amount_mg
            else:
                rate = d.amount_mg/d.duration_s
                if not np.isfinite(rate):
                    raise ValueError("infusion rate must be finite")
                if d.end_s <= duration:
                    boundaries.add(float(d.end_s))
        # Assigned contribution: Codex
        # Sums the active infusion rates in mg/s at time t, excluding doses at or past their end
        # time.
        def infusion_rate(t):
            # Sum active infusions directly: subtraction of accumulated rate
            # changes can leave a spurious negative input after the last stop.
            return sum(d.amount_mg/d.duration_s for d in doses
                       if d.duration_s > 0 and d.time_s <= t < d.end_s)
        if sample_times_s is None:
            samples = np.linspace(0, duration, n_frames)
        else:
            samples = np.asarray(sample_times_s, dtype=float)
            if (samples.ndim != 1 or not np.all(np.isfinite(samples)) or np.any(samples < 0)
                    or np.any(samples > duration) or np.any(np.diff(samples) <= 0)):
                raise ValueError("sample_times_s must be strictly increasing within [0, duration]")
        times = np.unique(np.r_[samples, sorted(boundaries)])
        frames = np.empty((len(times),)+m.shape) if store_fields else None
        outlet = None if store_fields else np.empty(len(times))
        minimum_c = float("inf")
        amounts = np.empty((len(times), 4))
        ledger_history = np.zeros((len(times), 10))
        local_blood, local_tissue = np.zeros(len(times)), np.zeros(len(times))
        ledgers = np.zeros(10)
        dt_limit = min(self.dt, max_dt if max_dt is not None else float("inf"))
        a += boluses.get(0.0, 0)
        device = None
        if backend == "cuda":
            from .twoway_cuda import CudaStepper
            device = CudaStepper(self, a, c)
        rate = infusion_rate(0.0)
        t, steps = 0.0, 0
        first_sample = 0
        max_interface_rate = np.zeros(2)
        min_used_dt, max_used_dt = float("inf"), 0.0
        if resume_state is not None:
            state = resume_state
            t, first_sample, steps = float(state["t"]), int(state["k"]), int(state["steps"])
            if (not np.array_equal(state["times"], times) or not 0 <= first_sample <= len(times)
                    or not 0 <= t <= duration or steps < 0
                    or (first_sample and t < times[first_sample-1])
                    or (first_sample < len(times) and t >= times[first_sample] and (first_sample or t != 0))):
                raise ValueError("Checkpoint position does not match the sample schedule")
            a, c, ledgers = (state[key].copy() for key in ("a", "c", "ledgers"))
            if (a.shape != (4,) or c.shape != m.shape or ledgers.shape != (10,)
                    or not np.all(np.isfinite(a)) or not np.all(np.isfinite(c))
                    or not np.all(np.isfinite(ledgers)) or a.min() < -1e-10 or c.min() < -1e-10):
                raise ValueError("Invalid checkpoint state")
            initial_a = state["initial_a"]
            initial_blood, initial_tissue, initial_total = (
                float(state[key]) for key in ("initial_blood", "initial_tissue", "initial_total"))
            minimum_c, min_used_dt, max_used_dt = (
                float(state[key]) for key in ("minimum_c", "min_used_dt", "max_used_dt"))
            max_interface_rate = state["max_interface_rate"].copy()
            amounts[:first_sample] = state["amounts"]
            ledger_history[:first_sample] = state["ledger_history"]
            local_blood[:first_sample] = state["local_blood"]
            local_tissue[:first_sample] = state["local_tissue"]
            outlet[:first_sample] = state["outlet"]
            rate = infusion_rate(t)

        # Assigned contribution: Codex
        # Passes the current solver state and saved history through the checkpoint callback so a
        # summary run can resume at the next sample.
        def checkpoint(next_sample, force=False):
            checkpoint_callback({
                "t": t, "k": next_sample, "steps": steps, "times": times, "a": a, "c": c,
                "initial_a": initial_a, "initial_blood": initial_blood, "initial_tissue": initial_tissue,
                "initial_total": initial_total, "ledgers": ledgers, "minimum_c": minimum_c,
                "min_used_dt": min_used_dt, "max_used_dt": max_used_dt, "max_interface_rate": max_interface_rate,
                "amounts": amounts[:next_sample], "ledger_history": ledger_history[:next_sample],
                "local_blood": local_blood[:next_sample], "local_tissue": local_tissue[:next_sample],
                "outlet": outlet[:next_sample],
            }, force)

        start = time.perf_counter()
        for k in range(first_sample, len(times)):
            target = times[k]
            if device is not None and not store_fields and np.isfinite(dt_limit):
                # Batch identical full steps within this output/event interval.
                full_steps = int((target - t) // dt_limit)
                if full_steps >= device.batch_steps:
                    end = t + full_steps * dt_limit
                    if end > target:
                        full_steps -= 1
                        end = t + full_steps * dt_limit
                    device.advance_steps(dt_limit, rate, full_steps)
                    steps += full_steps
                    t = end
                    min_used_dt, max_used_dt = min(min_used_dt, dt_limit), max(max_used_dt, dt_limit)
            while t < target:
                h = min(dt_limit, target-t)
                end = target if h == target-t else t+h
                if end <= t:
                    raise RuntimeError("time step cannot advance floating-point time")
                if device is None:
                    a, c, moved, residual = self.step(a, c, rate, dt=end-t)
                    ledgers += moved
                    max_interface_rate = np.maximum(max_interface_rate, residual)
                else:
                    device.advance(end-t, rate)
                min_used_dt, max_used_dt = min(min_used_dt, end-t), max(max_used_dt, end-t)
                t = end
                steps += 1
                if checkpoint_callback is not None and t < target and steps % 256 == 0:
                    checkpoint(k)
            if k > 0:
                # Stage 2 was evaluated BEFORE this event. Only the subsequent
                # step sees the updated bolus or infusion rate.
                change = boluses.get(float(target))
                if change is not None:
                    if device is None:
                        a += change
                    else:
                        device.dose(change)
                rate = infusion_rate(float(target))
            if device is not None:
                a, c, ledgers = device.snapshot()
            amounts[k], ledger_history[k] = a, ledgers
            if frames is not None:
                frames[k] = c
            else:
                outlet[k] = (np.sum(c[..., -1] * m.volume_flux) / m.flow_rate_mm3_s
                             if m.flow_rate_mm3_s else 0.0)
            minimum_c = min(minimum_c, float(c.min())) if np.all(np.isfinite(c)) else float("nan")
            local_blood[k] = np.sum((c*self.volume_litres)[m.lumen_rows])
            local_tissue[k] = np.sum((c*self.volume_litres)[m.tissue_rows])
            if progress_callback is not None:
                progress_callback(float(target), float(duration), steps)
            if checkpoint_callback is not None:
                checkpoint(k+1, force=k+1 == len(times))
        if device is not None:
            max_interface_rate = device.residuals.get()
        administered = np.zeros(len(times))
        for d in doses:
            if d.duration_s == 0:
                administered += d.amount_mg*(times >= d.time_s)
            else:
                administered += d.amount_mg*np.clip((times-d.time_s)/d.duration_s, 0, 1)
        local = CylindricalVesselResult(
            time=times.copy(), x=m.x.copy(), r=m.r.copy(), theta=m.theta.copy(),
            x_edges=m.x_edges.copy(), r_edges=m.r_edges.copy(), theta_edges=m.theta_edges.copy(),
            concentration=frames, cell_volumes=m.cell_volumes.copy(), cross_section_areas=m.cross_section_areas.copy(),
            u_profile=m.u_profile.copy(), vessel_radius=m.R, mass_in=ledger_history[:, 4],
            mass_out=ledger_history[:, 5], mass_stored=local_blood+local_tissue,
            mass_eliminated=ledger_history[:, 6], initial_mass_mg=initial_blood+initial_tissue,
            inlet_values=amounts[:, 3]/self.parameters.systemic.blood_volume_L,
            dt=dt_limit, n_steps=steps, lumen_rows=m.lumen_rows.copy(), tissue_rows=m.tissue_rows.copy(),
            mass_blood=local_blood, mass_tissue=local_tissue, mass_wall_net=ledger_history[:, 7],
            initial_blood_mass_mg=initial_blood, initial_tissue_mass_mg=initial_tissue, outlet_values_mg_L=outlet)
        interface = ledger_history[:, 8]+self.n_units*(local.mass_stored-local.initial_mass_mg+local.mass_eliminated)
        stats = {"method": "shared-flux SSP-RK2", "backend": backend, "steps": steps, "dt_s": dt_limit,
                 "axisymmetric": m.axisymmetric, "grid_shape_r_theta_x": list(m.shape),
                 "minimum_local_concentration_mg_L": minimum_c,
                 "pde_dt_s": m.dt, "macro_dt_s": self.macro_dt,
                 "max_stage_interface_residual_mg_s": float(max_interface_rate.max()),
                 "stage_interface_maxima_mg_s": max_interface_rate.tolist(),
                 "minimum_used_dt_s": min_used_dt if steps else None,
                 "maximum_used_dt_s": max_used_dt,
                 "run_time_s": time.perf_counter()-start}
        if method == "imex" or checkpoint_callback is not None:
            axial_loss = np.broadcast_to(2 * m.volume_flux[..., None], m.shape).copy()
            axial_loss[..., :-1] += m.K_x
            axial_loss[..., 1:] += m.K_x
            axial_rate = float(np.max(axial_loss / m.cell_volumes))
            stats.update(accepted_steps=steps, rejected_steps=0, radial_solve_time_s=0.0,
                         axial_cfl_dt_s=m.cfl / axial_rate if axial_rate else float("inf"),
                         factorization_count=0)
        return TwoWayResult(times, amounts, local, ledger_history[:, :4], administered, initial_total,
                            initial_a, self.parameters, doses, ledger_history[:, 8], ledger_history[:, 9], interface, stats)
