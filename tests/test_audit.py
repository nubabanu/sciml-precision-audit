"""Tests for sciml-precision-audit invariants, attribution, guard, and CLI."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from sciml_precision_audit import (
    Esm2PresetResult,
    Esm2RegimeMetrics,
    QuantizedLinear,
    __version__,
    format_esm2_preset_report,
    layer_group_quantization_audit,
    ranking_fidelity_audit,
    run_esm2_8m_preset,
    selective_fp32_guard,
    sweep_monotonicity_audit,
)
from sciml_precision_audit.attribution import LayerGroupAuditEntry
from sciml_precision_audit.cli import (
    DemoAuditResult,
    MultiScaleAeroSurrogate,
    build_demo_inputs,
    build_parser,
    format_demo_report,
    main,
)
from sciml_precision_audit.invariants import SweepMonotonicityReport
from sciml_precision_audit.presets import (
    ESM2_8M_MODEL_ID,
    ESM2_CANONICAL_PANEL,
    ESM2_FP32_GUARD_PREFIXES,
    compute_contact_top_l_jaccard,
)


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


def test_non_1d_tensors_and_arrays_raise_value_error() -> None:
    class FakeTensor:
        def __init__(self, data: object, ndim: int | None = None, shape: tuple[int, ...] | None = None) -> None:
            self._data = data
            if ndim is not None:
                self.ndim = ndim
            if shape is not None:
                self.shape = shape

        def detach(self) -> FakeTensor:
            return self

        def cpu(self) -> FakeTensor:
            return self

        def tolist(self) -> object:
            return self._data

    class FakeArray:
        def __init__(self, data: object, ndim: int | None = None) -> None:
            self._data = data
            if ndim is not None:
                self.ndim = ndim

        def tolist(self) -> object:
            return self._data

    # Real PyTorch non-1D tensors (0D scalar, 2D matrix, 2D column, empty 2D, 3D tensor).
    non_1d_tensors = [
        torch.tensor(1.0),
        torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
        torch.tensor([[0.1], [0.2]]),
        torch.empty((0, 2)),
        torch.zeros((1, 2, 2)),
    ]
    for bad in non_1d_tensors:
        with pytest.raises(ValueError, match="ref_scores must be a 1D sequence."):
            ranking_fidelity_audit(bad, [0.1, 0.2, 0.3, 0.4])
        with pytest.raises(ValueError, match="y_cand must be a 1D sequence."):
            sweep_monotonicity_audit([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], bad)

    # Fake tensor-like objects with and without ndim/shape metadata.
    for bad_fake in (
        FakeTensor(1.0, ndim=0),
        FakeTensor(1.0),
        FakeTensor([[0.1, 0.2], [0.3, 0.4]], shape=(2, 2)),
        FakeTensor([[0.1, 0.2], [0.3, 0.4]]),
        FakeTensor([], ndim=2),
    ):
        with pytest.raises(ValueError, match="cand_scores must be a 1D sequence."):
            ranking_fidelity_audit([0.1, 0.2, 0.3, 0.4], bad_fake)

    # Fake array-like objects (NumPy-compatible interface) for 0D and 2D arrays.
    for bad_array in (
        FakeArray(1.0, ndim=0),
        FakeArray(1.0),
        FakeArray([[0.1, 0.2], [0.3, 0.4]], ndim=2),
        FakeArray([], ndim=2),
    ):
        with pytest.raises(ValueError, match="ref_scores must be a 1D sequence."):
            ranking_fidelity_audit(bad_array, [0.1, 0.2, 0.3, 0.4])

    # 1D fake tensor and 1D fake array remain valid.
    ok_tensor = FakeTensor([0.1, 0.2, 0.3], ndim=1)
    ok_array = FakeArray([0.1, 0.2, 0.3], ndim=1)
    report = ranking_fidelity_audit(ok_tensor, ok_array)
    assert report.kendall_tau_b == pytest.approx(1.0)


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


def test_version_and_canonical_esm2_panel_integrity() -> None:
    assert __version__ == "0.2.0"
    assert len(ESM2_CANONICAL_PANEL) == 2
    assert len(ESM2_CANONICAL_PANEL[0].sequence) == 76
    assert len(ESM2_CANONICAL_PANEL[1].sequence) == 30
    total_mutations = sum(len(spec.mutations) for spec in ESM2_CANONICAL_PANEL)
    assert total_mutations == 8
    for spec in ESM2_CANONICAL_PANEL:
        for pos, wt_aa, mut_aa, _role in spec.mutations:
            assert 1 <= pos <= len(spec.sequence)
            assert spec.sequence[pos - 1] == wt_aa
            assert not (wt_aa == mut_aa)


def test_cli_preset_argument_parsing() -> None:
    parser = build_parser()
    default_args = parser.parse_args([])
    assert default_args.preset is None
    assert default_args.demo is False
    assert default_args.mode == "dynamic"
    assert default_args.device == "cpu"

    preset_args = parser.parse_args(["--preset", "esm2-8m", "--mode", "weight_only", "--device", "cpu"])
    assert preset_args.preset == "esm2-8m"
    assert preset_args.mode == "weight_only"
    assert preset_args.device == "cpu"

    with pytest.raises(SystemExit):
        parser.parse_args(["--preset", "unknown-model"])


def test_esm2_preset_missing_transformers_raises_clean_import_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)

    with pytest.raises(ImportError) as exc_info:
        run_esm2_8m_preset(device="cpu")
    assert 'pip install "sciml-precision-audit[hf]"' in str(exc_info.value)

    exit_code = main(["--preset", "esm2-8m"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert 'pip install "sciml-precision-audit[hf]"' in captured.err


def test_contact_top_l_jaccard_and_esm2_report_formatting(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = torch.Generator().manual_seed(0)
    ref_mat = torch.rand((60, 60), generator=gen)
    ref_mat = 0.5 * (ref_mat + ref_mat.T)
    same_mean, same_per = compute_contact_top_l_jaccard(
        {"Human_Ubiquitin": ref_mat},
        {"Human_Ubiquitin": ref_mat},
        min_sep=24,
    )
    assert same_mean == pytest.approx(1.0)
    assert same_per["Human_Ubiquitin"] == pytest.approx(1.0)

    inv_mean, _ = compute_contact_top_l_jaccard(
        {"Human_Ubiquitin": 1.0 - ref_mat},
        {"Human_Ubiquitin": ref_mat},
        min_sep=24,
    )
    assert inv_mean < 0.05

    perfect_rank = ranking_fidelity_audit([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    drifted_rank = ranking_fidelity_audit([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 4.0])
    dummy = Esm2PresetResult(
        model_id=ESM2_8M_MODEL_ID,
        device="cpu",
        mode="dynamic",
        n_proteins=2,
        n_residues=106,
        n_mutations=8,
        elapsed_seconds=1.25,
        regimes=[
            Esm2RegimeMetrics("fp32", 0, 39, 14.5, 0.0, perfect_rank, 1.0, {"Human_Ubiquitin": 1.0}),
            Esm2RegimeMetrics("int8_dynamic", 39, 39, 14.4, 0.008, drifted_rank, 0.46, {"Human_Ubiquitin": 0.22}),
            Esm2RegimeMetrics("only contact_head", 1, 39, 14.5, 0.0, perfect_rank, 0.50, {"Human_Ubiquitin": 0.18}),
            Esm2RegimeMetrics(
                "selective_fp32_guard", 36, 39, 14.3, 0.017, drifted_rank, 0.89, {"Human_Ubiquitin": 0.85}
            ),
        ],
    )
    report_text = format_esm2_preset_report(dummy)
    assert ESM2_8M_MODEL_ID in report_text
    assert "only contact_head" in report_text
    assert "selective_fp32_guard" in report_text
    assert "Contact head isolation:" in report_text
    assert "1/39 linear layer)" in report_text
    assert "drops from 1.0000 to 0.1800" in report_text
    assert "raises Ubiquitin long-range Top-L contact Jaccard from 0.2200 to 0.8500" in report_text
    assert "(2-protein mean: 0.4600 -> 0.8900)" in report_text
    assert f"Guard prefixes: {list(ESM2_FP32_GUARD_PREFIXES)!r}" in report_text
    assert f"keeping {list(ESM2_FP32_GUARD_PREFIXES)!r} in fp32" in report_text
    monkeypatch.setattr(
        "sciml_precision_audit.presets.ESM2_FP32_GUARD_PREFIXES",
        ("custom_head",),
    )
    patched = format_esm2_preset_report(dummy)
    assert "Guard prefixes: ['custom_head']" in patched
    assert "keeping ['custom_head'] in fp32" in patched
    assert "['lm_head', 'esm.contact_head']" not in patched


def _make_demo_result(
    full_drift: float,
    guarded_drift: float,
    quantized_layers: int = 8,
    total_layers: int = 10,
) -> DemoAuditResult:
    def _sweep(drift: float) -> SweepMonotonicityReport:
        return SweepMonotonicityReport(
            n_steps=4,
            violations=0,
            violation_rate=0.0,
            zero_step_plateaus=0,
            derivative_rel_mae=0.0,
            max_abs_drift=drift,
            mean_abs_drift=drift,
        )

    ranking = ranking_fidelity_audit([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    factor = (
        float("inf")
        if guarded_drift == 0.0 and full_drift > 0.0
        else (1.0 if guarded_drift == 0.0 else full_drift / guarded_drift)
    )
    return DemoAuditResult(
        mode="dynamic",
        full_quant_sweep=_sweep(full_drift),
        guarded_sweep=_sweep(guarded_drift),
        full_quant_ranking=ranking,
        guarded_ranking=ranking,
        attribution=[
            LayerGroupAuditEntry(
                group="c_embedder",
                n_linear_layers=2,
                drift=full_drift,
                max_abs_drift=full_drift,
                rel_drift=0.0,
                layer_names=("c_embedder.0", "c_embedder.2"),
                mode="dynamic",
            )
        ],
        drift_reduction_factor=factor,
        total_linear_layers=total_layers,
        quantized_linear_layers=quantized_layers,
        fp32_linear_layers=total_layers - quantized_layers,
    )


def test_format_demo_report_compares_drift_direction_and_pluralizes_layers() -> None:
    reduced = format_demo_report(_make_demo_result(full_drift=0.10, guarded_drift=0.02))
    assert "kept 8/10 linear layers quantized and reduced mean abs drift by 5.00x." in reduced

    reduced_to_zero = format_demo_report(_make_demo_result(full_drift=0.10, guarded_drift=0.0))
    assert "reduced mean abs drift by infx." in reduced_to_zero

    unchanged = format_demo_report(
        _make_demo_result(full_drift=0.05, guarded_drift=0.05, quantized_layers=1)
    )
    assert "kept 1/10 linear layer quantized and left mean abs drift unchanged at 0.050000." in unchanged
    assert "reduced mean abs drift" not in unchanged

    both_zero = format_demo_report(_make_demo_result(full_drift=0.0, guarded_drift=0.0))
    assert "left mean abs drift unchanged at 0.000000." in both_zero
    assert "reduced mean abs drift" not in both_zero

    increased = format_demo_report(_make_demo_result(full_drift=0.02, guarded_drift=0.10))
    assert "increased mean abs drift by 5.00x (from 0.020000 to 0.100000)." in increased
    assert "reduced mean abs drift" not in increased

    increased_from_zero = format_demo_report(_make_demo_result(full_drift=0.0, guarded_drift=0.05))
    assert "increased mean abs drift from 0.000000 to 0.050000." in increased_from_zero
    assert "reduced mean abs drift" not in increased_from_zero


def test_format_esm2_preset_report_directions_regime_lookup_pluralization_and_n_proteins() -> None:
    perfect_rank = ranking_fidelity_audit([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    drifted_rank = ranking_fidelity_audit([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 4.0])

    # Unchanged contact_only vs fp32, lowered guard vs reordered int8_weight_only,
    # plural contact-head layers, singular guarded layer, and n_proteins=5.
    reordered = Esm2PresetResult(
        model_id=ESM2_8M_MODEL_ID,
        device="cpu",
        mode="weight_only",
        n_proteins=5,
        n_residues=300,
        n_mutations=20,
        elapsed_seconds=2.5,
        regimes=[
            Esm2RegimeMetrics("only contact_head", 2, 39, 14.5, 0.0, perfect_rank, 1.0, {"Human_Ubiquitin": 1.0}),
            Esm2RegimeMetrics("selective_fp32_guard", 1, 39, 14.4, 0.01, drifted_rank, 0.40, {"Human_Ubiquitin": 0.30}),
            Esm2RegimeMetrics("fp32", 0, 39, 14.5, 0.0, perfect_rank, 1.0, {"Human_Ubiquitin": 1.0}),
            Esm2RegimeMetrics("int8_weight_only", 39, 39, 14.4, 0.008, drifted_rank, 0.65, {"Human_Ubiquitin": 0.60}),
        ],
    )
    report_reordered = format_esm2_preset_report(reordered)
    assert "(2/39 linear layers)" in report_reordered
    assert "Top-L contact Jaccard stays at 1.0000." in report_reordered
    assert "drops" not in report_reordered
    assert "keeps 1/39 linear layer quantized" in report_reordered
    assert "lowers Ubiquitin long-range Top-L contact Jaccard from 0.6000 to 0.3000" in report_reordered
    assert "raises" not in report_reordered
    assert "(5-protein mean: 0.6500 -> 0.4000)" in report_reordered

    # Contact_only rises above fp32 baseline, guarded leaves Jaccard unchanged, n_proteins=1.
    rises_and_unchanged = Esm2PresetResult(
        model_id=ESM2_8M_MODEL_ID,
        device="cpu",
        mode="dynamic",
        n_proteins=1,
        n_residues=76,
        n_mutations=4,
        elapsed_seconds=0.8,
        regimes=[
            Esm2RegimeMetrics("fp32", 0, 39, 14.5, 0.0, perfect_rank, 0.80, {"Human_Ubiquitin": 0.80}),
            Esm2RegimeMetrics("int8_dynamic", 39, 39, 14.4, 0.01, drifted_rank, 0.50, {"Human_Ubiquitin": 0.50}),
            Esm2RegimeMetrics("only contact_head", 1, 39, 14.5, 0.0, perfect_rank, 0.90, {"Human_Ubiquitin": 0.90}),
            Esm2RegimeMetrics(
                "selective_fp32_guard", 36, 39, 14.3, 0.01, drifted_rank, 0.50, {"Human_Ubiquitin": 0.50}
            ),
        ],
    )
    report_rises = format_esm2_preset_report(rises_and_unchanged)
    assert "(1/39 linear layer)" in report_rises
    assert "Top-L contact Jaccard rises from 0.8000 to 0.9000." in report_rises
    assert "leaves Ubiquitin long-range Top-L contact Jaccard unchanged at 0.5000" in report_rises
    assert "(1-protein mean: 0.5000 -> 0.5000)" in report_rises

    # Missing fp32 and missing int8_* regime must not treat regimes[1] as the int8 baseline.
    missing_baselines = Esm2PresetResult(
        model_id=ESM2_8M_MODEL_ID,
        device="cpu",
        mode="dynamic",
        n_proteins=3,
        n_residues=150,
        n_mutations=10,
        elapsed_seconds=1.0,
        regimes=[
            Esm2RegimeMetrics("only contact_head", 1, 39, 14.5, 0.0, perfect_rank, 0.50, {"Human_Ubiquitin": 0.42}),
            Esm2RegimeMetrics(
                "selective_fp32_guard", 36, 39, 14.3, 0.01, drifted_rank, 0.80, {"Human_Ubiquitin": 0.75}
            ),
        ],
    )
    report_missing = format_esm2_preset_report(missing_baselines)
    assert "Top-L contact Jaccard is 0.4200." in report_missing
    assert "drops" not in report_missing
    assert "Selective fp32 guard:" not in report_missing
