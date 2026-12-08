"""Submodule-group quantization attribution for PyTorch models."""

from __future__ import annotations

import copy
import inspect
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .guard import (
    QuantizedLinear,
    quantize_linear_module,
    replace_submodule,
    validate_quantization_mode,
)


def _to_fp32_tensor(output: Any) -> torch.Tensor:
    """Normalize an evaluation output (scalar, sequence, or tensor) to a float32 tensor."""
    if isinstance(output, torch.Tensor):
        return output.detach().to(dtype=torch.float32)
    return torch.as_tensor(output, dtype=torch.float32)


def _resolve_group_name(
    group_fn: Optional[Callable[..., Optional[str]]],
    name: str,
    module: nn.Module,
) -> Optional[str]:
    """Map a linear layer to its attribution group name."""
    if group_fn is None:
        return name.split(".")[0] if name else "root"

    sig = inspect.signature(group_fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == p.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(params) >= 2:
        return group_fn(name, module)
    return group_fn(name)


@dataclass(frozen=True)
class LayerGroupAuditEntry:
    """Drift attribution record for a single quantized submodule group."""

    group: str
    drift: float
    max_abs_drift: float
    rel_drift: float
    n_linear_layers: int
    layer_names: Tuple[str, ...]
    mode: str

    def to_dict(self) -> dict[str, Any]:
        """Return entry fields as a plain dictionary."""
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


def layer_group_quantization_audit(
    model: nn.Module,
    eval_fn: Callable[[nn.Module], Any],
    group_fn: Optional[Callable[..., Optional[str]]] = None,
    mode: str = "weight_only",
) -> List[LayerGroupAuditEntry]:
    """Attribute quantization drift by quantizing one submodule group at a time.

    Deep-copies ``model``, evaluates ``eval_fn(fp32_model)`` as the baseline,
    then for each submodule group containing ``nn.Linear`` layers produces an
    isolated copy where only that group is quantized and evaluates
    ``eval_fn(quantized_model)``.

    Args:
        model: Source PyTorch module (never mutated).
        eval_fn: Callable taking a model and returning a scalar float, sequence,
            or ``torch.Tensor`` of reference predictions.
        group_fn: Optional callable ``(name) -> group_name`` or
            ``(name, module) -> group_name``. Returning ``None`` excludes a layer.
            Defaults to grouping by the top-level submodule name.
        mode: Either ``"weight_only"`` (W8A32) or ``"dynamic"`` (W8A8).

    Returns:
        List of ``LayerGroupAuditEntry`` sorted descending by ``drift``
        (mean absolute difference from the fp32 evaluation output).
    """
    validate_quantization_mode(mode)
    fp32_model = copy.deepcopy(model)

    grouped_layers: Dict[str, List[str]] = {}
    for name, module in fp32_model.named_modules():
        if isinstance(module, nn.Linear):
            group = _resolve_group_name(group_fn, name, module)
            if group is not None:
                grouped_layers.setdefault(group, []).append(name)

    if not grouped_layers:
        raise ValueError("No nn.Linear layers matched for layer-group quantization audit.")

    ref_tensor = _to_fp32_tensor(eval_fn(fp32_model))
    ref_scale = float(ref_tensor.abs().mean().item())

    entries: List[LayerGroupAuditEntry] = []
    for group_name, layer_names in grouped_layers.items():
        cand_model = copy.deepcopy(fp32_model)
        module_map = dict(cand_model.named_modules())

        for layer_name in layer_names:
            linear = module_map[layer_name]
            assert isinstance(linear, nn.Linear)
            quantized = quantize_linear_module(linear, mode=mode)
            if layer_name == "":
                cand_model = quantized
            else:
                replace_submodule(cand_model, layer_name, quantized)

        cand_tensor = _to_fp32_tensor(eval_fn(cand_model))
        if not (cand_tensor.shape == ref_tensor.shape):
            raise ValueError(
                f"eval_fn output shape changed for group {repr(group_name)}: "
                f"expected {tuple(ref_tensor.shape)}, got {tuple(cand_tensor.shape)}."
            )

        diff = (cand_tensor - ref_tensor).abs()
        drift = float(diff.mean().item())
        max_abs_drift = float(diff.max().item())
        if ref_scale == 0.0:
            rel_drift = 0.0 if drift == 0.0 else float("inf")
        else:
            rel_drift = drift / ref_scale

        entries.append(
            LayerGroupAuditEntry(
                group=group_name,
                drift=drift,
                max_abs_drift=max_abs_drift,
                rel_drift=rel_drift,
                n_linear_layers=len(layer_names),
                layer_names=tuple(layer_names),
                mode=mode,
            )
        )

    entries.sort(key=lambda item: (-item.drift, item.group))
    return entries


__all__ = [
    "LayerGroupAuditEntry",
    "QuantizedLinear",
    "layer_group_quantization_audit",
]
