# sciml-precision-audit

<p>
  <a href="https://pypi.org/project/sciml-precision-audit/"><img src="https://img.shields.io/pypi/v/sciml-precision-audit" alt="PyPI"></a>
  <a href="https://github.com/zuhalsicim/sciml-precision-audit/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/sciml-precision-audit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.5281/zenodo.24952426"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24952426.svg" alt="DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.24952062"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24952062.svg" alt="Preprint DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1B6B73.svg" alt="License: Apache-2.0"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-1B6B73.svg" alt="Python 3.10+"></a>
  <a href="https://zuhalsicimkaradavut.com"><img src="https://img.shields.io/badge/Author-zuhalsicimkaradavut.com-2C3E50.svg" alt="Author"></a>
</p>

Numerical invariant auditing, layer-group quantization attribution, and selective fp32 guarding for PyTorch scientific machine learning surrogates.

Pointwise metrics such as global MAE can look small while a quantized physics surrogate collapses fine coordinate sweeps into flat staircase plateaus or inverts design rankings. `sciml-precision-audit` measures those physical failures directly, isolates which submodule group causes the drift, and keeps only that sensitive prefix in fp32 while quantizing the rest of the network.

## Installation

```bash
pip install sciml-precision-audit
```

To run the live Hugging Face foundation-model presets (such as ESM-2), install the optional `[hf]` extra:

```bash
pip install "sciml-precision-audit[hf]"
```

For local development from source:

```bash
pip install -e ".[dev]"
```

## Quickstart

```python
import torch
from sciml_precision_audit import (
    layer_group_quantization_audit,
    ranking_fidelity_audit,
    selective_fp32_guard,
    sweep_monotonicity_audit,
)

entries = layer_group_quantization_audit(model, eval_sweep, mode="dynamic")
guarded = selective_fp32_guard(model, keep_fp32_prefixes=[entries[0].group], mode="dynamic")
sweep = sweep_monotonicity_audit(mach_grid, eval_sweep(model), eval_sweep(guarded))
ranking = ranking_fidelity_audit(eval_designs(model), eval_designs(guarded))
print(entries[0].group, sweep.zero_step_plateaus, ranking.kendall_tau_b)
```

Run the built-in multi-scale `[AoA, Mach]` surrogate audit from the command line:

```bash
sciml-audit --demo
```

Run a live Hugging Face checkpoint audit on `facebook/esm2_t6_8M_UR50D` (Human Ubiquitin 76 aa and Human Insulin B-chain 30 aa, 8 curated missense mutations), comparing masked PPPL drift against mutation Kendall tau and long-range Top-L contact Jaccard across `fp32`, `int8_dynamic`, `only contact_head`, and `selective_fp32_guard`:

```bash
sciml-audit --preset esm2-8m
```

## API Reference

### `sweep_monotonicity_audit(x_grid, y_ref, y_cand, expected_direction="increasing", flat_tol=1e-9)`

Checks a 1D parameter sweep for direction reversals, flat staircase plateaus (`|dy_cand| <= flat_tol`), finite-difference derivative relative MAE (`sum(|d_cand - d_ref|) / sum(|d_ref|)`), and pointwise drift. Returns a `SweepMonotonicityReport` with:

- `n_steps`: number of sweep intervals
- `violations`: count of intervals moving opposite to `expected_direction` beyond `flat_tol`
- `violation_rate`: `violations / n_steps`
- `zero_step_plateaus`: count of intervals where `|dy_cand| <= flat_tol`
- `derivative_rel_mae`: relative L1 error of interval slopes against `y_ref`
- `max_abs_drift`: maximum pointwise absolute error
- `mean_abs_drift`: mean pointwise absolute error

### `ranking_fidelity_audit(ref_scores, cand_scores, lower_is_better=True)`

Computes exact rank-order agreement in pure Python with zero SciPy or NumPy dependency. Returns a `RankingFidelityReport` with:

- `kendall_tau_a`: untied Kendall tau-a
- `kendall_tau_b`: tie-adjusted Kendall tau-b
- `pairwise_inversions`: count of discordant pairs
- `total_pairs`: `n * (n - 1) // 2`
- `inversion_rate`: `pairwise_inversions / total_pairs`
- `top1_preserved`: whether the candidate best set is a subset of the reference best set
- `spearman_rho`: tie-adjusted Spearman rank correlation

### `layer_group_quantization_audit(model, eval_fn, group_fn=None, mode="weight_only")`

Deep-copies `model`, evaluates `eval_fn(fp32_model)`, then quantizes one submodule group at a time using pure-PyTorch deterministic int8 linear layers (`mode="weight_only"` for symmetric per-channel W8A32, or `mode="dynamic"` for symmetric per-tensor activation + per-channel weight W8A8). Returns a list of `LayerGroupAuditEntry` objects sorted descending by mean absolute `drift`.

### `selective_fp32_guard(model, keep_fp32_prefixes, mode="weight_only")`

Returns a deep copy of `model` where every `nn.Linear` whose qualified name starts with any prefix in `keep_fp32_prefixes` stays in exact `fp32` while every other `nn.Linear` layer is replaced by `QuantizedLinear`.

### `run_esm2_8m_preset(device="cpu", mode="dynamic")`

Lazily imports `transformers`, loads `facebook/esm2_t6_8M_UR50D`, and evaluates Human Ubiquitin (76 aa) and Human Insulin B-chain (30 aa) across 8 curated missense mutations under `fp32`, full int8 quantization, isolated `esm.contact_head.regression` quantization, and `selective_fp32_guard(model, ["lm_head", "esm.contact_head"], mode=mode)`. Returns an `Esm2PresetResult` suitable for programmatic inspection or formatting with `format_esm2_preset_report`.

## Building and Publishing to PyPI

Build the source distribution and wheel:

```bash
python -m build
```

Verify package metadata and upload to PyPI:

```bash
twine check dist/*
twine upload dist/*
```

## Related Work

- [AeroTransformer precision audit write-up](https://zuhalsicimkaradavut.com/blog/aerotransformer-precision-audit/) (6 linear layers behind 40x drag-ranking loss under int8 quantization)
- [`esm2-precision-audit`](https://github.com/zuhalsicim/esm2-precision-audit): protein language model contact-head audit on ESM-2 (Zenodo DOI [10.5281/zenodo.24952003](https://doi.org/10.5281/zenodo.24952003))
- [`cooling-surrogate`](https://github.com/zuhalsicim/cooling-surrogate): verified finite-volume thermal solver and physics release gate
- [`sim-tools-mcp`](https://github.com/zuhalsicim/sim-tools-mcp): physics-gated MCP server wrapping the solver and surrogate

## Citation

Metadata is provided in [CITATION.cff](CITATION.cff) (ORCID: `0009-0008-0228-3282`).

- Software archive (`v0.2.0`): [10.5281/zenodo.24952426](https://doi.org/10.5281/zenodo.24952426)
- Companion 5-domain preprint: [10.5281/zenodo.24952062](https://doi.org/10.5281/zenodo.24952062)

## License

MIT License. Copyright (c) 2026 Zuhal Karadavut.
