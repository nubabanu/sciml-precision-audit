"""Command-line interface for sciml-precision-audit."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn

from .attribution import LayerGroupAuditEntry, layer_group_quantization_audit
from .guard import VALID_QUANTIZATION_MODES, QuantizedLinear, selective_fp32_guard
from .invariants import (
    RankingFidelityReport,
    SweepMonotonicityReport,
    ranking_fidelity_audit,
    sweep_monotonicity_audit,
)
from .presets import (
    AVAILABLE_PRESETS,
    format_esm2_preset_report,
    run_esm2_8m_preset,
)

# Fourth geometry channel. The first three weights are 0.45, 0.25, and 0.15.
GEOMETRY_CHANNEL_4_WEIGHT = 0.10
# Scale on each residual trunk block.
TRUNK_RESIDUAL_SCALE = 0.10


class MultiScaleAeroSurrogate(nn.Module):
    """Compact 6-group aerodynamic surrogate taking multi-scale [AoA, Mach] conditions.

    Module groups:
        - c_embedder: multi-scale operating-condition MLP on [AoA_deg, Mach]
        - x_encoder: normalized airfoil geometry encoder
        - trunk_block_1, trunk_block_2, trunk_block_3: residual hidden blocks
        - head: scalar drag-coefficient readout
    """

    def __init__(self, hidden_dim: int = 32, seed: int = 42) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)

        self.c_embedder = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.x_encoder = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
        )
        self.trunk_block_1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.trunk_block_2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.trunk_block_3 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.head = nn.Linear(hidden_dim, 1)

        self._init_physical_weights(hidden_dim, gen)

    def _init_physical_weights(self, hidden_dim: int, gen: torch.Generator) -> None:
        with torch.no_grad():
            # Multi-scale conditioning layer: AoA_deg ~ O(10), Mach ~ [0.68, 0.82].
            # Steep positive weights on Mach centered across the transonic drag rise
            # paired with small AoA weights mirror unnormalized physical coordinates.
            mach_knots = torch.linspace(0.68, 0.81, hidden_dim)
            w_aoa = torch.full((hidden_dim,), 0.045) + 0.005 * torch.rand(hidden_dim, generator=gen)
            w_mach = torch.linspace(22.0, 30.0, hidden_dim)
            self.c_embedder[0].weight[:, 0] = w_aoa
            self.c_embedder[0].weight[:, 1] = w_mach
            self.c_embedder[0].bias.copy_(-(w_mach * mach_knots + w_aoa * 8.0))

            # Positive-dominated second embedder layer preserves transonic monotonicity.
            w_c2 = torch.eye(hidden_dim) * 0.65 + 0.04 * torch.rand(
                (hidden_dim, hidden_dim), generator=gen
            )
            self.c_embedder[2].weight.copy_(w_c2)
            self.c_embedder[2].bias.zero_()

            # Balanced O(1) geometry encoder (thickness/camber increase profile drag).
            w_geom = torch.zeros((hidden_dim, 4))
            w_geom[:, 0] = 0.45
            w_geom[:, 1] = 0.25
            w_geom[:, 2] = 0.15
            w_geom[:, 3] = GEOMETRY_CHANNEL_4_WEIGHT
            w_geom += 0.03 * torch.randn((hidden_dim, 4), generator=gen)
            self.x_encoder[0].weight.copy_(w_geom)
            self.x_encoder[0].bias.zero_()

            # Mild residual trunk blocks with well-conditioned O(1/sqrt(d)) weights.
            for block in (self.trunk_block_1, self.trunk_block_2, self.trunk_block_3):
                for layer in block:
                    if isinstance(layer, nn.Linear):
                        w = 0.05 * torch.randn(layer.weight.shape, generator=gen)
                        layer.weight.copy_(w)
                        layer.bias.zero_()

            # Positive scalar readout head into drag coefficient scale.
            self.head.weight.fill_(0.015)
            self.head.bias.fill_(0.012)

    def forward(self, cond: torch.Tensor, geom: torch.Tensor) -> torch.Tensor:
        h = self.c_embedder(cond) + 0.25 * self.x_encoder(geom)
        for block in (self.trunk_block_1, self.trunk_block_2, self.trunk_block_3):
            h = h + TRUNK_RESIDUAL_SCALE * block(h)
        return self.head(h).squeeze(-1)


@dataclass(frozen=True)
class DemoAuditResult:
    """Structured results returned by the built-in multi-scale surrogate demo."""

    mode: str
    full_quant_sweep: SweepMonotonicityReport
    guarded_sweep: SweepMonotonicityReport
    full_quant_ranking: RankingFidelityReport
    guarded_ranking: RankingFidelityReport
    attribution: List[LayerGroupAuditEntry]
    drift_reduction_factor: float
    total_linear_layers: int
    quantized_linear_layers: int
    fp32_linear_layers: int


def build_demo_inputs() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create deterministic Mach-sweep and design-ranking tensors for the demo."""
    mach_grid = torch.linspace(0.68, 0.82, 29)
    aoa_const = torch.full_like(mach_grid, 12.0)
    sweep_cond = torch.stack([aoa_const, mach_grid], dim=-1)
    sweep_geom = torch.tensor([[0.12, 0.02, 0.08, 0.05]]).repeat(len(mach_grid), 1)

    gen = torch.Generator().manual_seed(123)
    n_designs = 16
    design_aoa = torch.full((n_designs,), 11.5) + 0.6 * torch.randn(n_designs, generator=gen)
    design_mach = torch.linspace(0.70, 0.80, n_designs)
    design_cond = torch.stack([design_aoa, design_mach], dim=-1)
    design_geom = 0.05 + 0.15 * torch.rand((n_designs, 4), generator=gen)

    return mach_grid, sweep_cond, sweep_geom, design_cond, design_geom


def run_demo(mode: str = "dynamic") -> DemoAuditResult:
    """Run the built-in multi-scale [AoA, Mach] surrogate precision audit."""
    model = MultiScaleAeroSurrogate(hidden_dim=32, seed=42)
    model.eval()

    mach_grid, sweep_cond, sweep_geom, design_cond, design_geom = build_demo_inputs()

    def eval_sweep(candidate: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return candidate(sweep_cond, sweep_geom)

    def eval_designs(candidate: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return candidate(design_cond, design_geom)

    ref_sweep = eval_sweep(model)
    ref_designs = eval_designs(model)

    full_quant_model = selective_fp32_guard(model, keep_fp32_prefixes=(), mode=mode)
    full_quant_sweep_pred = eval_sweep(full_quant_model)
    full_quant_design_pred = eval_designs(full_quant_model)

    full_quant_sweep = sweep_monotonicity_audit(
        x_grid=mach_grid,
        y_ref=ref_sweep,
        y_cand=full_quant_sweep_pred,
        expected_direction="increasing",
    )
    full_quant_ranking = ranking_fidelity_audit(
        ref_scores=ref_designs,
        cand_scores=full_quant_design_pred,
        lower_is_better=True,
    )

    attribution = layer_group_quantization_audit(
        model=model,
        eval_fn=eval_sweep,
        mode=mode,
    )
    top_culprit = attribution[0].group

    guarded_model = selective_fp32_guard(
        model,
        keep_fp32_prefixes=[top_culprit],
        mode=mode,
    )
    guarded_sweep_pred = eval_sweep(guarded_model)
    guarded_design_pred = eval_designs(guarded_model)

    guarded_sweep = sweep_monotonicity_audit(
        x_grid=mach_grid,
        y_ref=ref_sweep,
        y_cand=guarded_sweep_pred,
        expected_direction="increasing",
    )
    guarded_ranking = ranking_fidelity_audit(
        ref_scores=ref_designs,
        cand_scores=guarded_design_pred,
        lower_is_better=True,
    )

    fp32_count = sum(1 for m in guarded_model.modules() if isinstance(m, nn.Linear))
    quant_count = sum(1 for m in guarded_model.modules() if isinstance(m, QuantizedLinear))
    total_count = fp32_count + quant_count

    if guarded_sweep.mean_abs_drift == 0.0:
        reduction = float("inf") if full_quant_sweep.mean_abs_drift > 0.0 else 1.0
    else:
        reduction = full_quant_sweep.mean_abs_drift / guarded_sweep.mean_abs_drift

    return DemoAuditResult(
        mode=mode,
        full_quant_sweep=full_quant_sweep,
        guarded_sweep=guarded_sweep,
        full_quant_ranking=full_quant_ranking,
        guarded_ranking=guarded_ranking,
        attribution=attribution,
        drift_reduction_factor=reduction,
        total_linear_layers=total_count,
        quantized_linear_layers=quant_count,
        fp32_linear_layers=fp32_count,
    )


def format_demo_report(result: DemoAuditResult) -> str:
    """Format the built-in demo audit into a plain aligned text summary."""
    lines: List[str] = []
    lines.append("sciml-precision-audit demo: multi-scale [AoA, Mach] surrogate")
    lines.append(f"Quantization mode: {result.mode}")
    lines.append("")
    lines.append("1. Layer-Group Quantization Attribution (sorted by mean abs drift)")
    lines.append(
        f"{'Group':<18} {'Layers':>6} {'Mean Drift':>12} {'Max Drift':>12} {'Rel Drift':>11}"
    )
    lines.append("-" * 63)
    for entry in result.attribution:
        lines.append(
            f"{entry.group:<18} {entry.n_linear_layers:>6d} "
            f"{entry.drift:>12.6f} {entry.max_abs_drift:>12.6f} "
            f"{entry.rel_drift:>10.2%}"
        )

    top_group = result.attribution[0].group
    lines.append("")
    lines.append(
        f"2. Full Quantization vs Selective fp32 Guard (keep_fp32_prefixes=[{repr(top_group)}])"
    )
    lines.append(
        f"{'Metric':<26} {'All Quantized':>16} {'Guarded':>16}"
    )
    lines.append("-" * 60)
    lines.append(
        f"{'Mean abs drift':<26} {result.full_quant_sweep.mean_abs_drift:>16.6f} "
        f"{result.guarded_sweep.mean_abs_drift:>16.6f}"
    )
    lines.append(
        f"{'Max abs drift':<26} {result.full_quant_sweep.max_abs_drift:>16.6f} "
        f"{result.guarded_sweep.max_abs_drift:>16.6f}"
    )
    lines.append(
        f"{'Zero-step plateaus':<26} {result.full_quant_sweep.zero_step_plateaus:>16d} "
        f"{result.guarded_sweep.zero_step_plateaus:>16d}"
    )
    lines.append(
        f"{'Monotonicity violations':<26} {result.full_quant_sweep.violations:>16d} "
        f"{result.guarded_sweep.violations:>16d}"
    )
    lines.append(
        f"{'Derivative rel MAE':<26} {result.full_quant_sweep.derivative_rel_mae:>16.4f} "
        f"{result.guarded_sweep.derivative_rel_mae:>16.4f}"
    )
    lines.append(
        f"{'Kendall tau-b (designs)':<26} {result.full_quant_ranking.kendall_tau_b:>16.4f} "
        f"{result.guarded_ranking.kendall_tau_b:>16.4f}"
    )
    lines.append(
        f"{'Pairwise inversions':<26} {result.full_quant_ranking.pairwise_inversions:>16d} "
        f"{result.guarded_ranking.pairwise_inversions:>16d}"
    )
    lines.append(
        f"{'Top-1 preserved':<26} {str(result.full_quant_ranking.top1_preserved):>16} "
        f"{str(result.guarded_ranking.top1_preserved):>16}"
    )
    lines.append("")
    full_drift = result.full_quant_sweep.mean_abs_drift
    guarded_drift = result.guarded_sweep.mean_abs_drift
    layer_noun = "linear layer" if result.quantized_linear_layers == 1 else "linear layers"
    if math.isclose(guarded_drift, full_drift, rel_tol=0.0, abs_tol=1e-12):
        drift_clause = f"left mean abs drift unchanged at {guarded_drift:.6f}"
    elif guarded_drift < full_drift:
        drift_clause = f"reduced mean abs drift by {result.drift_reduction_factor:.2f}x"
    elif full_drift == 0.0:
        drift_clause = f"increased mean abs drift from {full_drift:.6f} to {guarded_drift:.6f}"
    else:
        increase_factor = guarded_drift / full_drift
        drift_clause = (
            f"increased mean abs drift by {increase_factor:.2f}x "
            f"(from {full_drift:.6f} to {guarded_drift:.6f})"
        )
    lines.append(
        f"Summary: isolating {repr(top_group)} in fp32 kept "
        f"{result.quantized_linear_layers}/{result.total_linear_layers} {layer_noun} "
        f"quantized and {drift_clause}. "
        f"fp32 linear layers: {result.fp32_linear_layers}."
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="sciml-audit",
        description=(
            "Audit numerical invariants, attribute quantization drift by submodule group, "
            "and verify selective fp32 guards for PyTorch scientific surrogates."
        ),
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the built-in multi-scale [AoA, Mach] surrogate precision audit.",
    )
    parser.add_argument(
        "--preset",
        choices=AVAILABLE_PRESETS,
        default=None,
        help="Run a live Hugging Face foundation-model precision audit preset (requires [hf] extra).",
    )
    parser.add_argument(
        "--mode",
        choices=VALID_QUANTIZATION_MODES,
        default="dynamic",
        help="Linear quantization mode used during --demo or --preset (default: dynamic).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device used during --preset runs (default: cpu).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the sciml-audit console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.preset == "esm2-8m":
        try:
            preset_result = run_esm2_8m_preset(device=args.device, mode=args.mode)
        except ImportError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(format_esm2_preset_report(preset_result))
        return 0
    if args.demo:
        result = run_demo(mode=args.mode)
        print(format_demo_report(result))
        return 0
    parser.print_help()
    return 0


__all__ = [
    "DemoAuditResult",
    "MultiScaleAeroSurrogate",
    "build_demo_inputs",
    "build_parser",
    "format_demo_report",
    "main",
    "run_demo",
    "run_esm2_8m_preset",
]


if __name__ == "__main__":
    raise SystemExit(main())
