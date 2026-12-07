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
from .presets import (
    Esm2PresetResult,
    Esm2RegimeMetrics,
    format_esm2_preset_report,
    run_esm2_8m_preset,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "Esm2PresetResult",
    "Esm2RegimeMetrics",
    "LayerGroupAuditEntry",
    "QuantizedLinear",
    "RankingFidelityReport",
    "SweepMonotonicityReport",
    "VALID_QUANTIZATION_MODES",
    "format_esm2_preset_report",
    "layer_group_quantization_audit",
    "quantize_linear_module",
    "ranking_fidelity_audit",
    "run_esm2_8m_preset",
    "selective_fp32_guard",
    "sweep_monotonicity_audit",
]
