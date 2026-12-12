"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 11/14/2026
"""
from dataclasses import asdict, dataclass

import numpy as np


LOSS_PATHWAYS = ("fecal", "gut_metabolism", "liver_metabolism", "renal")


# Assigned contribution: Victoria Liu
# Holds volumes, flows, partitioning, absorption, and clearance inputs for the four systemic
# compartments.
@dataclass(frozen=True)
class PBPKParameters:
    liver_volume_L: float = 1.0
    blood_volume_L: float = 1.0
    tissue_volume_L: float = 2.0
    liver_flow_L_s: float = 0.01
    tissue_flow_L_s: float = 0.02
    liver_partition: float = 2.0
    tissue_partition: float = 3.0
    gastric_emptying_s_inv: float = 0.02
    absorption_s_inv: float = 0.01
    intestinal_transit_s_inv: float = 0.001
    gut_escape_fraction: float = 0.8
    unbound_blood_fraction: float = 0.5
    hepatic_intrinsic_clearance_L_s: float = 0.002
    renal_clearance_L_s: float = 0.001

    # Assigned contribution: Victoria Liu
    # Checks the systemic parameter values for finiteness and the required physical ranges.
    def __post_init__(self):
        positive = {"liver_volume_L", "blood_volume_L", "tissue_volume_L",
                    "liver_partition", "tissue_partition"}
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value < 0 or (name in positive and value == 0):
                raise ValueError(f"{name} must be finite and {'positive' if name in positive else 'non-negative'}")
        for name in ("gut_escape_fraction", "unbound_blood_fraction"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must be in [0, 1]")

    # Assigned contribution: Victoria Liu
    # Serializes the systemic configuration into a dictionary for model configuration or result
    # metadata.
    def to_dict(self):
        return asdict(self)


# Assigned contribution: Eve Zhang
# Represents an oral or IV administration with amount in mg and timing in seconds. A positive
# duration represents an infusion.
@dataclass(frozen=True)
class Dose:
    route: str
    amount_mg: float
    time_s: float = 0.0
    duration_s: float = 0.0

    # Assigned contribution: Eve Zhang
    # Validates dose route, amount, start, and duration, including the restriction on oral
    # infusions.
    def __post_init__(self):
        if self.route not in ("oral", "iv"):
            raise ValueError("route must be 'oral' or 'iv'")
        for name in ("amount_mg", "time_s", "duration_s"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.route == "oral" and self.duration_s != 0:
            raise ValueError("oral doses are instantaneous depot additions; duration_s must be zero")
        if not np.isfinite(self.end_s) or (self.duration_s > 0 and self.end_s <= self.time_s):
            raise ValueError("dose end must be finite and representably after its start")

    # Assigned contribution: Eve Zhang
    # Returns the scheduled dose end in seconds as the sum of start time and duration.
    @property
    def end_s(self):
        return self.time_s + self.duration_s
