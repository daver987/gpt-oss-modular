"""
Shared MXFP4 testing helpers.

These wrappers expose the deterministic reference implementations that
live under ``packages/gpt_oss_max/__tests__`` so other test suites
(``packages/mojo-kernels`` and the repro harness) can import them
without duplicating code or reaching into private modules directly.
"""

from packages.gpt_oss_max.__tests__.mxfp4 import (  # noqa: F401
    MXFP4Reference,
    QK_MXFP4,
    run_dequantize,
    run_grouped_matmul,
    run_matmul,
    run_matvec,
    run_quantize,
)

__all__ = [
    "MXFP4Reference",
    "QK_MXFP4",
    "run_quantize",
    "run_dequantize",
    "run_matvec",
    "run_matmul",
    "run_grouped_matmul",
]
