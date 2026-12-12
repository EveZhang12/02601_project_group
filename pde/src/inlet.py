"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 10/22/2026
"""

# Assigned contribution: Eve Zhang
# Defines the callable inlet concentration interface and constructs concrete profiles from
# vessel parameters.
class InletProfile:
    """
    Base class for the drug concentration entering the vessel over time.
    """
    breakpoints = ()

    # Assigned contribution: Eve Zhang
    # Defines the inlet evaluation contract at time t in seconds, yielding concentration in mg/L
    # in concrete profiles.
    def __call__(self, t):
        """
        Return the inlet concentration at time t. 

        Args:
            t (float): time in seconds
        """
        raise NotImplementedError
    
    # Assigned contribution: Eve Zhang
    # Chooses the constant or bolus inlet implementation from the configured profile kind and
    # its parameters.
    @staticmethod
    def from_parameters(p):
        """
        Build the inlet profile

        Args:
            p (VesselParameters): Parameters containing inlet_kind, inlet_concentration_mg_L and bolus_duration_s. 
        
        Returns:
        InletProfile: A ConstantInlet or BolusInlet object.
        """
        c0 = p.inlet_concentration_mg_L
        if p.inlet_kind == "constant":
            return ConstantInlet(c0)
        elif p.inlet_kind == "bolus":
            return BolusInlet(c0, p.bolus_duration_s)
        else:
            raise ValueError

# Assigned contribution: Eve Zhang
# Represents an inlet that supplies the same concentration throughout the simulation.
class ConstantInlet(InletProfile):
    """
    Inlet that always delivers the same concentration. 
    """
    # Assigned contribution: Eve Zhang
    # Stores the constant concentration level in mg/L for subsequent inlet evaluations.
    def __init__(self, c0):
        self.c0 = c0

    # Assigned contribution: Eve Zhang
    # Returns the stored concentration in mg/L independently of the requested time.
    def __call__(self, t):
        """
        Return the inlet concentration at time t. 

        Args: 
            t (float): time in seconds
        """
        return self.c0

# Assigned contribution: Eve Zhang
# Represents a rectangular inlet pulse with a specified concentration and duration in seconds.
class BolusInlet(InletProfile):
    """
    Inlet that delivers drug for a short time, and then stops. 
    """
    # Assigned contribution: Eve Zhang
    # Stores the supplied pulse concentration in mg/L and duration in seconds.
    def __init__(self, c0, duration):
        self.c0 = c0
        self.duration = duration

    # Assigned contribution: Eve Zhang
    # Returns a one-element tuple with the pulse end time for time-step scheduling.
    @property
    def breakpoints(self):
        return (self.duration,)
        
    # Assigned contribution: Eve Zhang
    # Returns the pulse concentration in mg/L for times before the specified duration and zero
    # at or after its end.
    def __call__(self, t):
        """
        Return the inlet concentration at time t.
        """
        if t < self.duration:
            return self.c0
        else:
            return 0.0
