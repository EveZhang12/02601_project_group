"""
Name: Chengjun Lu, Victoria Liu, Yudi Wu, Eve Zhang
Date: 11/22/2026
Author: Codex
"""
# Assigned contribution: Codex
# Provides the legacy CUDA entry point retained for compatibility with older callers.
class CudaStepper:
    # Assigned contribution: Codex
    # Raises the archived-backend error immediately when a caller requests a CUDA stepper.
    def __init__(self, model, amounts, concentration):
        raise RuntimeError("The CUDA backend was archived. Use the default CPU backend.")
