"""Pure-PyTorch int8 linear quantization and selective fp32 guarding."""

from __future__ import annotations

import copy
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_QUANTIZATION_MODES = ("weight_only", "dynamic")
INT8_BOUND = 127


def validate_quantization_mode(mode: str) -> str:
    """Validate that a quantization mode is supported."""
    if mode not in VALID_QUANTIZATION_MODES:
        raise ValueError(
            f"Unsupported quantization mode {repr(mode)}. "
            f"Expected one of {VALID_QUANTIZATION_MODES}."
        )
    return mode


class QuantizedLinear(nn.Module):
    """Deterministic pure-PyTorch int8 Linear replacement.

    Supports two quantization modes without deprecated ``torch.ao`` kernels:
    - ``"weight_only"``: symmetric per-output-channel W8A32 weight quantization.
    - ``"dynamic"``: symmetric per-tensor W8A8 activation quantization combined
      with symmetric per-output-channel W8 weight quantization.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_int8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        mode: str = "weight_only",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.mode = validate_quantization_mode(mode)

        self.register_buffer("weight_int8", weight_int8)
        self.register_buffer("weight_scale", weight_scale)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear, mode: str = "weight_only") -> QuantizedLinear:
        """Build a quantized replacement from an existing ``nn.Linear`` layer."""
        validate_quantization_mode(mode)
        with torch.no_grad():
            w_fp32 = linear.weight.detach().to(dtype=torch.float32)
            row_max = w_fp32.abs().amax(dim=1, keepdim=True)
            weight_scale = torch.where(
                row_max > 0.0,
                row_max / INT8_BOUND,
                torch.ones_like(row_max),
            )
            weight_int8 = torch.clamp(
                torch.round(w_fp32 / weight_scale),
                -INT8_BOUND,
                INT8_BOUND,
            ).to(dtype=torch.int8)
            bias = (
                linear.bias.detach().to(dtype=torch.float32).clone()
                if linear.bias is not None
                else None
            )

        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            weight_int8=weight_int8,
            weight_scale=weight_scale,
            bias=bias,
            mode=mode,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply quantized linear projection in the configured precision mode."""
        x_in = x
        if self.mode == "dynamic":
            x_fp32 = x_in.to(dtype=torch.float32)
            act_max = x_fp32.abs().amax()
            if float(act_max.item()) > 0.0:
                act_scale = act_max / INT8_BOUND
                x_q = torch.clamp(torch.round(x_fp32 / act_scale), -INT8_BOUND, INT8_BOUND) * act_scale
            else:
                x_q = x_fp32
            x_in = x_q.to(dtype=x.dtype)

        weight = self.weight_int8.to(dtype=x_in.dtype) * self.weight_scale.to(dtype=x_in.dtype)
        bias = self.bias.to(dtype=x_in.dtype) if self.bias is not None else None
        return F.linear(x_in, weight, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, mode={repr(self.mode)}"
        )


def quantize_linear_module(linear: nn.Linear, mode: str = "weight_only") -> QuantizedLinear:
    """Quantize a single ``nn.Linear`` layer into a ``QuantizedLinear`` module."""
    if not isinstance(linear, nn.Linear):
        raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}.")
    return QuantizedLinear.from_linear(linear, mode=mode)


def replace_submodule(root: nn.Module, qualified_name: str, replacement: nn.Module) -> None:
    """Replace a nested submodule on ``root`` addressed by its dotted qualified name."""
    parts = qualified_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def selective_fp32_guard(
    model: nn.Module,
    keep_fp32_prefixes: Iterable[str],
    mode: str = "weight_only",
) -> nn.Module:
    """Return a quantized copy of ``model`` with selected linear prefixes kept in fp32.

    Every ``nn.Linear`` whose qualified module name starts with any prefix in
    ``keep_fp32_prefixes`` remains an exact ``fp32`` ``nn.Linear`` layer. Every
    other ``nn.Linear`` layer is replaced by a ``QuantizedLinear`` module using
    the requested quantization ``mode``.

    Args:
        model: Source PyTorch module (left untouched).
        keep_fp32_prefixes: Iterable of non-empty module-name prefixes to keep in fp32.
        mode: Either ``"weight_only"`` (W8A32) or ``"dynamic"`` (W8A8).

    Returns:
        A deep copy of ``model`` with selective quantization applied.
    """
    validate_quantization_mode(mode)
    prefixes = tuple(keep_fp32_prefixes)
    for prefix in prefixes:
        if not isinstance(prefix, str) or len(prefix) == 0:
            raise ValueError(
                "All entries in keep_fp32_prefixes must be non-empty strings."
            )

    guarded = copy.deepcopy(model)

    if isinstance(guarded, nn.Linear):
        if guarded.weight.dtype is not torch.float32:
            guarded = guarded.float()
        return quantize_linear_module(guarded, mode=mode)

    linear_modules = [
        (name, module)
        for name, module in guarded.named_modules()
        if isinstance(module, nn.Linear)
    ]

    for name, module in linear_modules:
        if any(name.startswith(prefix) for prefix in prefixes):
            if module.weight.dtype is not torch.float32:
                module.float()
        else:
            replace_submodule(guarded, name, quantize_linear_module(module, mode=mode))

    return guarded
