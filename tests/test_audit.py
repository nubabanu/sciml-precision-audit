"""Tests for sciml-precision-audit invariants, attribution, guard, and CLI."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from sciml_precision_audit import (
    QuantizedLinear,
    layer_group_quantization_audit,
    ranking_fidelity_audit,
    selective_fp32_guard,
    sweep_monotonicity_audit,
)
from sciml_precision_audit.cli import MultiScaleAeroSurrogate, build_demo_inputs, main


def test_sweep_monotonicity_catches_plateaus_drops_and_exact_derivative_rel_mae() -> None:
    x_grid = [0.0, 1.0, 2.0, 4.0, 5.0]
    y_ref = [0.0, 2.0, 4.0, 8.0, 10.0]
    # Intervals:
    # i=0: dx=1, dy_ref=2 (d_ref=2), dy_cand=2.0 (d_cand=2.0) -> ok
    # i=1: dx=1, dy_ref=2 (d_ref=2), dy_cand=0.0 (d_cand=0.0) -> zero-step plateau
    # i=2: dx=2, dy_ref=4 (d_ref=2), dy_cand=-1.0 (d_cand=-0.5) -> backward drop violation
    # i=3: dx=1, dy_ref=2 (d_ref=2), dy_cand=5.0 (d_cand=5.0) -> ok
    y_cand = [0.0, 2.0, 2.0, 1.0, 6.0]

    report = sweep_monotonicity_audit(
        x_grid=x_grid,
        y_ref=y_ref,
        y_cand=y_cand,
        expected_direction="increasing",
        flat_tol=1e-9,
    )

    # Derivative errors: |2-2| + |0-2| + |-0.5-2| + |5-2| = 0 + 2 + 2.5 + 3 = 7.5
    # Reference derivative magnitudes: 2 + 2 + 2 + 2 = 8.0
    expected_deriv_rel_mae = 7.5 / 8.0
    # Pointwise drifts: |0-0|, |2-2|, |2-4|, |1-8|, |6-10| = 0, 0, 2, 7, 4
    expected_max_drift = 7.0
    expected_mean_drift = (0.0 + 0.0 + 2.0 + 7.0 + 4.0) / 5.0

    assert report.n_steps == 4
    assert report.zero_step_plateaus == 1
    assert report.violations == 1
    assert report.violation_rate == pytest.approx(0.25)
    assert report.plateau_rate == pytest.approx(0.25)
    assert report.derivative_rel_mae == pytest.approx(expected_deriv_rel_mae, rel=1e-12)
    assert report.max_abs_drift == pytest.approx(expected_max_drift, rel=1e-12)
    assert report.mean_abs_drift == pytest.approx(expected_mean_drift, rel=1e-12)
    assert report["violations"] == 1
    assert report.to_dict()["zero_step_plateaus"] == 1


def test_sweep_monotonicity_decreasing_and_tensor_inputs() -> None:
    x_grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0])
    y_ref = torch.tensor([10.0, 8.0, 6.0, 4.0, 2.0])
    # Flat step at index 0->1, upward violation at index 2->3
    y_cand = torch.tensor([10.0, 10.0, 5.0, 6.0, 2.0])

    report = sweep_monotonicity_audit(
        x_grid=x_grid,
        y_ref=y_ref,
        y_cand=y_cand,
        expected_direction="decreasing",
    )

    assert report.n_steps == 4
    assert report.zero_step_plateaus == 1
    assert report.violations == 1
    assert report.violation_rate == pytest.approx(0.25)


def test_sweep_monotonicity_validation_errors() -> None:
    with pytest.raises(ValueError):
        sweep_monotonicity_audit([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], expected_direction="flat")
    with pytest.raises(ValueError):
        sweep_monotonicity_audit([0.0, 0.0], [0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        sweep_monotonicity_audit([0.0], [0.0], [0.0])
    with pytest.raises(ValueError):
        sweep_monotonicity_audit([0.0, 1.0], [0.0, 1.0], [0.0, 1.0, 2.0])


def test_ranking_fidelity_exact_kendall_inversions_and_top1_flip() -> None:
    # Reference best (lowest) is index 0; candidate swaps index 0 and index 1
    # and also swaps index 2 and index 3 -> 2 discordant pairs out of 6 total pairs.
    ref_scores = [0.10, 0.20, 0.30, 0.40]
    cand_scores = [0.22, 0.12, 0.45, 0.35]

    report = ranking_fidelity_audit(ref_scores, cand_scores, lower_is_better=True)

    # Concordant = 4, discordant = 2, total_pairs = 6 -> tau = (4 - 2) / 6 = 1/3
    assert report.total_pairs == 6
    assert report.pairwise_inversions == 2
    assert report.inversion_rate == pytest.approx(2.0 / 6.0, rel=1e-12)
    assert report.kendall_tau_a == pytest.approx(1.0 / 3.0, rel=1e-12)
    assert report.kendall_tau_b == pytest.approx(1.0 / 3.0, rel=1e-12)
    assert report.kendall_tau == pytest.approx(1.0 / 3.0, rel=1e-12)
    assert report.top1_preserved is False
    # Ranks: ref=[1,2,3,4], cand=[2,1,4,3], sum d^2 = 4, rho = 1 - 6*4/(4*15) = 0.6
    assert report.spearman_rho == pytest.approx(0.6, rel=1e-12)


def test_ranking_fidelity_ties_higher_is_better_and_scipy_parity() -> None:
    ref_scores = [1.0, 2.0, 3.0, 4.0, 5.0]
    cand_scores = [1.0, 2.0, 2.0, 5.0, 4.0]

    report = ranking_fidelity_audit(ref_scores, cand_scores, lower_is_better=False)
    # Highest ref is index 4 (5.0), highest cand is index 3 (5.0) -> top1 flipped.
    assert report.top1_preserved is False
    # Pairs: (1,2) tie in cand only; (3,4) discordant; all other 8 pairs concordant.
    assert report.total_pairs == 10
    assert report.pairwise_inversions == 1
    assert report.kendall_tau_a == pytest.approx((8 - 1) / 10.0, rel=1e-12)
    # tau_b = (8 - 1) / sqrt(10 * 9)
    assert report.kendall_tau_b == pytest.approx(7.0 / math.sqrt(90.0), rel=1e-12)

    scipy_stats = pytest.importorskip("scipy.stats")
    scipy_tau = scipy_stats.kendalltau(ref_scores, cand_scores, variant="b").statistic
    scipy_rho = scipy_stats.spearmanr(ref_scores, cand_scores).statistic
    assert report.kendall_tau_b == pytest.approx(float(scipy_tau), rel=1e-12)
    assert report.spearman_rho == pytest.approx(float(scipy_rho), rel=1e-12)


def test_ranking_fidelity_constant_collapse() -> None:
    report = ranking_fidelity_audit([0.1, 0.2, 0.3], [0.5, 0.5, 0.5], lower_is_better=True)
    assert report.kendall_tau_a == 0.0
    assert report.kendall_tau_b == 0.0
    assert report.spearman_rho == 0.0
    assert report.top1_preserved is False


@pytest.mark.parametrize("mode", ["dynamic", "weight_only"])
def test_multiscale_surrogate_attribution_and_selective_fp32_guard(mode: str) -> None:
    model = MultiScaleAeroSurrogate(hidden_dim=32, seed=42)
    model.eval()
    original_embedder_weight = model.c_embedder[0].weight.detach().clone()

    mach_grid, sweep_cond, sweep_geom, design_cond, design_geom = build_demo_inputs()

    def eval_sweep(candidate: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return candidate(sweep_cond, sweep_geom)

    def eval_designs(candidate: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return candidate(design_cond, design_geom)

    ref_sweep = eval_sweep(model)
    ref_designs = eval_designs(model)

    # Confirm the fp32 reference sweep is strictly monotonic with zero plateaus.
    ref_check = sweep_monotonicity_audit(mach_grid, ref_sweep, ref_sweep, "increasing")
    assert ref_check.violations == 0
    assert ref_check.zero_step_plateaus == 0

    # Attribution must rank c_embedder as #1 out of all 6 submodule groups.
    entries = layer_group_quantization_audit(model, eval_sweep, mode=mode)
    assert len(entries) == 6
    assert entries[0].group == "c_embedder"
    assert entries[0].drift > entries[1].drift * 10.0

    # Original model must remain untouched.
    assert isinstance(model.c_embedder[0], nn.Linear)
    assert torch.equal(model.c_embedder[0].weight, original_embedder_weight)

    # Compare full quantization against selective fp32 guard on c_embedder.
    full_quant = selective_fp32_guard(model, keep_fp32_prefixes=(), mode=mode)
    guarded = selective_fp32_guard(model, keep_fp32_prefixes=["c_embedder"], mode=mode)

    # Guard keeps c_embedder linear layers in fp32 and quantizes every other linear layer.
    for name, module in guarded.named_modules():
        if name.startswith("c_embedder.") and isinstance(module, (nn.Linear, QuantizedLinear)):
            assert isinstance(module, nn.Linear)
            assert module.weight.dtype == torch.float32
        elif isinstance(module, nn.Linear):
            pytest.fail(f"Expected non-guarded linear layer {repr(name)} to be quantized.")

    quantized_layers = [m for m in guarded.modules() if isinstance(m, QuantizedLinear)]
    assert len(quantized_layers) == 8

    full_sweep_report = sweep_monotonicity_audit(
        mach_grid, ref_sweep, eval_sweep(full_quant), "increasing"
    )
    guarded_sweep_report = sweep_monotonicity_audit(
        mach_grid, ref_sweep, eval_sweep(guarded), "increasing"
    )

    assert full_sweep_report.mean_abs_drift > 3.0 * guarded_sweep_report.mean_abs_drift
    assert guarded_sweep_report.zero_step_plateaus == 0
    assert guarded_sweep_report.violations == 0

    if mode == "dynamic":
        # Per-tensor W8A8 crushes the small-scale Mach sweep into flat plateaus
        # and breaks design ranking; guarding c_embedder eliminates both failures.
        assert full_sweep_report.zero_step_plateaus >= 10
        full_rank = ranking_fidelity_audit(ref_designs, eval_designs(full_quant))
        guarded_rank = ranking_fidelity_audit(ref_designs, eval_designs(guarded))
        assert full_rank.pairwise_inversions > 0
        assert guarded_rank.pairwise_inversions == 0
        assert guarded_rank.top1_preserved is True


def test_custom_group_fn_and_scalar_eval_fn() -> None:
    model = MultiScaleAeroSurrogate(hidden_dim=16, seed=7)
    model.eval()
    _, sweep_cond, sweep_geom, _, _ = build_demo_inputs()

    def scalar_eval(candidate: nn.Module) -> float:
        with torch.no_grad():
            return float(candidate(sweep_cond, sweep_geom).mean().item())

    def custom_group(name: str) -> str | None:
        if name.startswith("c_embedder"):
            return "conditioning"
        if name.startswith("trunk_"):
            return "trunk"
        return "io"

    entries = layer_group_quantization_audit(
        model,
        eval_fn=scalar_eval,
        group_fn=custom_group,
        mode="weight_only",
    )
    assert {e.group for e in entries} == {"conditioning", "trunk", "io"}
    assert entries[0].group == "conditioning"


def test_cli_demo_in_process_and_subprocess(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--demo"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "c_embedder" in captured.out
    assert "Zero-step plateaus" in captured.out
    assert "reduced mean abs drift by" in captured.out

    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(src_dir)
    proc = subprocess.run(
        [sys.executable, "-m", "sciml_precision_audit.cli", "--demo"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Layer-Group Quantization Attribution" in proc.stdout
    assert "Selective fp32 Guard" in proc.stdout
