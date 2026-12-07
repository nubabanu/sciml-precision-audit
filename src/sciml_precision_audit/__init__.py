"""Numerical invariant auditing and selective fp32 guarding for SciML surrogates."""

from .attribution import LayerGroupAuditEntry, layer_group_quantization_audit
from .guard import (
    QuantizedLinear,
    VALID_QUANTIZATION_MODES,
    quantize_linear_module,
    selective_fp32_guard,
)
from .invariants import (
    RankingFidelityReport,
    SweepMonotonicityReport,
    ranking_fidelity_audit,
    sweep_monotonicity_audit,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "LayerGroupAuditEntry",
    "QuantizedLinear",
    "RankingFidelityReport",
    "SweepMonotonicityReport",
    "VALID_QUANTIZATION_MODES",
    "layer_group_quantization_audit",
    "quantize_linear_module",
    "ranking_fidelity_audit",
    "selective_fp32_guard",
    "sweep_monotonicity_audit",
]
