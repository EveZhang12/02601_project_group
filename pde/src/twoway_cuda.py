"""Compatibility error for callers of the archived CUDA backend."""


class CudaStepper:
    def __init__(self, model, amounts, concentration):
        raise RuntimeError("The CUDA backend was archived. Use the default CPU backend.")
