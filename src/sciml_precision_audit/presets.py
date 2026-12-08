"""Live Hugging Face foundation-model presets for sciml-precision-audit."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch
import torch.nn as nn

from .guard import (
    QuantizedLinear,
    quantize_linear_module,
    replace_submodule,
    selective_fp32_guard,
    validate_quantization_mode,
)
from .invariants import RankingFidelityReport, ranking_fidelity_audit

ESM2_8M_MODEL_ID = "facebook/esm2_t6_8M_UR50D"
# Kept in fp32 by run_esm2_8m_preset and printed by format_esm2_preset_report.
ESM2_FP32_GUARD_PREFIXES: Tuple[str, ...] = ("lm_head", "esm.contact_head")
AVAILABLE_PRESETS = ("esm2-8m",)


@dataclass(frozen=True)
class ProteinSpec:
    """Canonical UniProt sequence and curated single-point missense mutations."""

    name: str
    uniprot_acc: str
    uniprot_range: str
    sequence: str
    mutations: Tuple[Tuple[int, str, str, str], ...]


ESM2_CANONICAL_PANEL: Tuple[ProteinSpec, ...] = (
    ProteinSpec(
        name="Human_Ubiquitin",
        uniprot_acc="P0CG48",
        uniprot_range="1-76",
        sequence=(
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
        ),
        mutations=(
            (44, "I", "A", "conserved_hydrophobic_patch"),
            (8, "L", "P", "conserved_core_strand"),
            (70, "V", "D", "conserved_hydrophobic_core"),
            (48, "K", "R", "conservative_surface"),
        ),
    ),
    ProteinSpec(
        name="Human_Insulin_B",
        uniprot_acc="P01308",
        uniprot_range="25-54",
        sequence="FVNQHLCGSHLVEALYLVCGERGFFYTPKT",
        mutations=(
            (7, "C", "S", "conserved_disulfide_B7"),
            (19, "C", "S", "conserved_disulfide_B19"),
            (23, "G", "V", "conserved_turn_B23"),
            (29, "K", "R", "conservative_c_terminal"),
        ),
    ),
)


@dataclass(frozen=True)
class Esm2RegimeMetrics:
    """Precision audit metrics for one quantization regime on the ESM-2 panel."""

    regime: str
    quantized_linear_layers: int
    total_linear_layers: int
    masked_pppl: float
    pppl_rel_drift: float
    mutation_ranking: RankingFidelityReport
    contact_top_l_jaccard_mean: float
    contact_top_l_jaccard_by_protein: Dict[str, float]


@dataclass(frozen=True)
class Esm2PresetResult:
    """Structured results returned by run_esm2_8m_preset."""

    model_id: str
    device: str
    mode: str
    n_proteins: int
    n_residues: int
    n_mutations: int
    elapsed_seconds: float
    regimes: List[Esm2RegimeMetrics]


def _import_transformers() -> Tuple[Any, Any]:
    """Lazily import Hugging Face transformers classes needed for the ESM-2 preset."""
    try:
        from transformers import AutoTokenizer, EsmForMaskedLM
    except ImportError as exc:
        raise ImportError(
            "The esm2-8m preset requires the optional Hugging Face dependency. "
            'Install it with: pip install "sciml-precision-audit[hf]"'
        ) from exc
    return AutoTokenizer, EsmForMaskedLM


def _symmetrize(tensor: torch.Tensor) -> torch.Tensor:
    """Symmetrize an attention tensor over its last two sequence axes."""
    return tensor + tensor.transpose(-1, -2)


def _average_product_correct(tensor: torch.Tensor) -> torch.Tensor:
    """Apply Average Product Correction (APC) over the last two sequence axes."""
    row_sum = tensor.sum(dim=-1, keepdim=True)
    col_sum = tensor.sum(dim=-2, keepdim=True)
    total_sum = tensor.sum(dim=(-1, -2), keepdim=True).clamp(min=1e-12)
    return tensor - (row_sum * col_sum) / total_sum


def compute_contacts_from_attentions(
    model: nn.Module,
    input_ids: torch.Tensor,
    attentions: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Compute ESM-2 residue contact probabilities from forward attention maps.

    Works identically whether ``esm.contact_head.regression`` is an ``nn.Linear``
    or a ``QuantizedLinear`` replacement.
    """
    contact_head = model.esm.contact_head
    stacked = torch.stack(list(attentions), dim=1)
    eos_mask = input_ids.ne(contact_head.eos_idx).to(dtype=stacked.dtype)
    eos_mask = eos_mask.unsqueeze(1) * eos_mask.unsqueeze(2)
    stacked = stacked * eos_mask[:, None, None, :, :]
    stacked = stacked[..., :-1, :-1]
    stacked = stacked[..., 1:, 1:]

    batch_size, n_layers, n_heads, seq_len, _ = stacked.size()
    feats = stacked.reshape(batch_size, n_layers * n_heads, seq_len, seq_len)
    feats = _average_product_correct(_symmetrize(feats))
    feats = feats.permute(0, 2, 3, 1).to(dtype=torch.float32)

    logits = contact_head.regression(feats).squeeze(3)
    probs = contact_head.activation(logits)
    return probs.detach().cpu().float()


def compute_contact_top_l_jaccard(
    cand_contacts: Mapping[str, torch.Tensor],
    ref_contacts: Mapping[str, torch.Tensor],
    min_sep: int = 24,
) -> Tuple[float, Dict[str, float]]:
    """Compute Top-L long-range contact Jaccard overlap against the fp32 reference.

    Uses ``sep = min(min_sep, L // 2)`` per protein so sequences with ``L >= 48``
    use the standard CASP long-range separation ``|i - j| >= 24`` while compact
    chains retain a non-degenerate set of upper-triangular pairs.
    """
    per_protein: Dict[str, float] = {}
    for name, ref_mat in ref_contacts.items():
        cand_mat = cand_contacts[name]
        seq_len = int(ref_mat.shape[0])
        sep = min(min_sep, max(1, seq_len // 2))
        iu, ju = torch.triu_indices(seq_len, seq_len, offset=sep)
        ref_vals = ref_mat[iu, ju]
        cand_vals = cand_mat[iu, ju]
        k = min(seq_len, int(ref_vals.numel()))
        top_ref = set(torch.argsort(ref_vals, descending=True)[:k].tolist())
        top_cand = set(torch.argsort(cand_vals, descending=True)[:k].tolist())
        union_size = len(top_ref | top_cand)
        per_protein[name] = 1.0 if union_size == 0 else len(top_ref & top_cand) / union_size

    mean_jaccard = sum(per_protein.values()) / max(len(per_protein), 1)
    return mean_jaccard, per_protein


def _evaluate_esm2_panel(
    model: nn.Module,
    tokenizer: Any,
    panel: Sequence[ProteinSpec],
    device: str,
) -> Tuple[float, List[float], Dict[str, torch.Tensor]]:
    """Evaluate masked PPPL, missense delta_log_p scores, and contact maps."""
    mask_id = int(tokenizer.mask_token_id)
    wt_logps: List[float] = []
    delta_logps: List[float] = []
    contacts_by_protein: Dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for spec in panel:
            enc = tokenizer(spec.sequence, return_tensors="pt")
            input_ids = enc["input_ids"].to(device=device)
            attn_mask = enc["attention_mask"].to(device=device)

            out_wt = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_attentions=True,
            )
            contacts_by_protein[spec.name] = compute_contacts_from_attentions(
                model,
                input_ids,
                out_wt.attentions,
            )[0]

            n_mut = len(spec.mutations)
            batch_ids = input_ids.repeat(n_mut, 1)
            batch_mask = attn_mask.repeat(n_mut, 1)
            for row_idx, (pos, wt_aa, _mut_aa, _role) in enumerate(spec.mutations):
                wt_id = int(tokenizer.convert_tokens_to_ids(wt_aa))
                if not (int(batch_ids[row_idx, pos].item()) == wt_id):
                    raise ValueError(
                        f"Tokenizer alignment mismatch in {spec.name} at position {pos}."
                    )
                batch_ids[row_idx, pos] = mask_id

            out_masked = model(
                input_ids=batch_ids,
                attention_mask=batch_mask,
                output_attentions=False,
            )
            logits_m = out_masked.logits.detach().cpu().float()

            for row_idx, (pos, wt_aa, mut_aa, _role) in enumerate(spec.mutations):
                log_probs = torch.log_softmax(logits_m[row_idx, pos], dim=-1)
                wt_id = int(tokenizer.convert_tokens_to_ids(wt_aa))
                mut_id = int(tokenizer.convert_tokens_to_ids(mut_aa))
                wt_lp = float(log_probs[wt_id].item())
                mut_lp = float(log_probs[mut_id].item())
                wt_logps.append(wt_lp)
                delta_logps.append(mut_lp - wt_lp)

    masked_pppl = math.exp(-sum(wt_logps) / len(wt_logps))
    return masked_pppl, delta_logps, contacts_by_protein


def _count_linear_layers(model: nn.Module) -> Tuple[int, int]:
    """Return (quantized_linear_count, total_linear_count)."""
    quant_count = sum(1 for m in model.modules() if isinstance(m, QuantizedLinear))
    fp32_count = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
    return quant_count, quant_count + fp32_count


def run_esm2_8m_preset(
    device: str = "cpu",
    mode: str = "dynamic",
) -> Esm2PresetResult:
    """Run the live ESM-2 8M Hugging Face precision audit on two canonical human proteins.

    Evaluates the sequences in ESM2_CANONICAL_PANEL across their curated missense
    mutations under four regimes:
    - ``fp32`` baseline
    - ``int8_dynamic`` (or ``int8_weight_only`` when ``mode="weight_only"``)
    - ``only contact_head`` (only ``esm.contact_head.regression`` quantized)
    - ``selective_fp32_guard`` keeping ``ESM2_FP32_GUARD_PREFIXES`` in fp32
    """
    validate_quantization_mode(mode)
    AutoTokenizer, EsmForMaskedLM = _import_transformers()

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(ESM2_8M_MODEL_ID)
    base_model = EsmForMaskedLM.from_pretrained(
        ESM2_8M_MODEL_ID,
        attn_implementation="eager",
    )
    base_model = base_model.to(device=device, dtype=torch.float32).eval()

    model_fp32 = copy.deepcopy(base_model).to(device=device).eval()
    model_all_int8 = (
        selective_fp32_guard(base_model, keep_fp32_prefixes=(), mode=mode)
        .to(device=device)
        .eval()
    )

    model_contact_only = copy.deepcopy(base_model)
    replace_submodule(
        model_contact_only,
        "esm.contact_head.regression",
        quantize_linear_module(model_contact_only.esm.contact_head.regression, mode=mode),
    )
    model_contact_only = model_contact_only.to(device=device).eval()

    model_guarded = (
        selective_fp32_guard(
            base_model,
            keep_fp32_prefixes=ESM2_FP32_GUARD_PREFIXES,
            mode=mode,
        )
        .to(device=device)
        .eval()
    )

    all_int8_label = f"int8_{mode}"
    candidates: List[Tuple[str, nn.Module]] = [
        ("fp32", model_fp32),
        (all_int8_label, model_all_int8),
        ("only contact_head", model_contact_only),
        ("selective_fp32_guard", model_guarded),
    ]

    ref_pppl, ref_delta_logps, ref_contacts = _evaluate_esm2_panel(
        model_fp32,
        tokenizer,
        ESM2_CANONICAL_PANEL,
        device=device,
    )

    regime_metrics: List[Esm2RegimeMetrics] = []
    for label, candidate in candidates:
        if label == "fp32":
            pppl, delta_logps, contacts = ref_pppl, ref_delta_logps, ref_contacts
        else:
            pppl, delta_logps, contacts = _evaluate_esm2_panel(
                candidate,
                tokenizer,
                ESM2_CANONICAL_PANEL,
                device=device,
            )

        pppl_rel_drift = abs(pppl - ref_pppl) / max(ref_pppl, 1e-12)
        ranking = ranking_fidelity_audit(
            ref_scores=ref_delta_logps,
            cand_scores=delta_logps,
            lower_is_better=True,
        )
        mean_jaccard, per_protein_jaccard = compute_contact_top_l_jaccard(
            cand_contacts=contacts,
            ref_contacts=ref_contacts,
            min_sep=24,
        )
        quant_layers, total_layers = _count_linear_layers(candidate)
        regime_metrics.append(
            Esm2RegimeMetrics(
                regime=label,
                quantized_linear_layers=quant_layers,
                total_linear_layers=total_layers,
                masked_pppl=pppl,
                pppl_rel_drift=pppl_rel_drift,
                mutation_ranking=ranking,
                contact_top_l_jaccard_mean=mean_jaccard,
                contact_top_l_jaccard_by_protein=per_protein_jaccard,
            )
        )

    elapsed = time.perf_counter() - t0
    return Esm2PresetResult(
        model_id=ESM2_8M_MODEL_ID,
        device=device,
        mode=mode,
        n_proteins=len(ESM2_CANONICAL_PANEL),
        n_residues=sum(len(spec.sequence) for spec in ESM2_CANONICAL_PANEL),
        n_mutations=sum(len(spec.mutations) for spec in ESM2_CANONICAL_PANEL),
        elapsed_seconds=elapsed,
        regimes=regime_metrics,
    )


def _linear_layer_noun(count: int) -> str:
    return "linear layer" if count == 1 else "linear layers"


def _find_full_int8_regime(result: Esm2PresetResult) -> Esm2RegimeMetrics | None:
    expected_label = f"int8_{result.mode}"
    exact = next((r for r in result.regimes if r.regime == expected_label), None)
    if exact is not None:
        return exact
    return next((r for r in result.regimes if r.regime.startswith("int8_")), None)


def format_esm2_preset_report(result: Esm2PresetResult) -> str:
    """Format an Esm2PresetResult into an aligned plain-text audit table."""
    lines: List[str] = []
    guard_prefixes = list(ESM2_FP32_GUARD_PREFIXES)
    lines.append(f"sciml-precision-audit preset: esm2-8m ({result.model_id})")
    ubiquitin, insulin = ESM2_CANONICAL_PANEL
    lines.append(
        "Panel: "
        f"Human Ubiquitin ({len(ubiquitin.sequence)} aa, {ubiquitin.uniprot_acc} {ubiquitin.uniprot_range}) + "
        f"Human Insulin B-chain ({len(insulin.sequence)} aa, "
        f"{insulin.uniprot_acc} {insulin.uniprot_range}), "
        f"{result.n_residues} residues, {result.n_mutations} curated missense mutations"
    )
    lines.append(
        f"Device: {result.device} | Quantization mode: {result.mode} | "
        f"Guard prefixes: {guard_prefixes!r}"
    )
    lines.append("")
    lines.append(
        f"{'Regime':<22} {'Quant':>7} {'PPPL':>8} {'PPPL Drift':>11} "
        f"{'Mut Tau-b':>10} {'Inv':>6} {'Ubi LR Jacc':>12} {'Mean Top-L Jacc':>16}"
    )
    lines.append("-" * 100)

    for item in result.regimes:
        quant_str = f"{item.quantized_linear_layers}/{item.total_linear_layers}"
        inv_str = f"{item.mutation_ranking.pairwise_inversions}/{item.mutation_ranking.total_pairs}"
        ubi_jacc = item.contact_top_l_jaccard_by_protein.get(
            "Human_Ubiquitin",
            item.contact_top_l_jaccard_mean,
        )
        lines.append(
            f"{item.regime:<22} {quant_str:>7} {item.masked_pppl:>8.4f} "
            f"{item.pppl_rel_drift:>11.2%} {item.mutation_ranking.kendall_tau_b:>10.4f} "
            f"{inv_str:>6} {ubi_jacc:>12.4f} {item.contact_top_l_jaccard_mean:>16.4f}"
        )

    fp32_ref = next((r for r in result.regimes if r.regime == "fp32"), None)
    contact_only = next(
        (r for r in result.regimes if r.regime == "only contact_head"),
        None,
    )
    all_int8 = _find_full_int8_regime(result)
    guarded = next(
        (r for r in result.regimes if r.regime == "selective_fp32_guard"),
        None,
    )
    lines.append("")
    if contact_only is not None:
        ubi_only = contact_only.contact_top_l_jaccard_by_protein.get(
            "Human_Ubiquitin",
            contact_only.contact_top_l_jaccard_mean,
        )
        contact_layer_noun = _linear_layer_noun(contact_only.quantized_linear_layers)
        if fp32_ref is None:
            contact_jacc_clause = f"is {ubi_only:.4f}"
        else:
            ubi_fp32 = fp32_ref.contact_top_l_jaccard_by_protein.get(
                "Human_Ubiquitin",
                fp32_ref.contact_top_l_jaccard_mean,
            )
            if math.isclose(ubi_only, ubi_fp32, rel_tol=0.0, abs_tol=1e-12):
                contact_jacc_clause = f"stays at {ubi_only:.4f}"
            elif ubi_only < ubi_fp32:
                contact_jacc_clause = f"drops from {ubi_fp32:.4f} to {ubi_only:.4f}"
            else:
                contact_jacc_clause = f"rises from {ubi_fp32:.4f} to {ubi_only:.4f}"
        lines.append(
            f"Contact head isolation: quantizing only esm.contact_head.regression "
            f"({contact_only.quantized_linear_layers}/{contact_only.total_linear_layers} "
            f"{contact_layer_noun}) "
            f"leaves PPPL drift at {contact_only.pppl_rel_drift:.2%} and mutation tau-b at "
            f"{contact_only.mutation_ranking.kendall_tau_b:.4f}, while Ubiquitin long-range "
            f"Top-L contact Jaccard {contact_jacc_clause}."
        )
    if all_int8 is not None and guarded is not None:
        ubi_all = all_int8.contact_top_l_jaccard_by_protein.get(
            "Human_Ubiquitin",
            all_int8.contact_top_l_jaccard_mean,
        )
        ubi_guard = guarded.contact_top_l_jaccard_by_protein.get(
            "Human_Ubiquitin",
            guarded.contact_top_l_jaccard_mean,
        )
        guarded_layer_noun = _linear_layer_noun(guarded.quantized_linear_layers)
        if math.isclose(ubi_guard, ubi_all, rel_tol=0.0, abs_tol=1e-12):
            guard_jacc_clause = (
                f"leaves Ubiquitin long-range Top-L contact Jaccard unchanged at {ubi_guard:.4f}"
            )
        elif ubi_guard > ubi_all:
            guard_jacc_clause = (
                f"raises Ubiquitin long-range Top-L contact Jaccard from "
                f"{ubi_all:.4f} to {ubi_guard:.4f}"
            )
        else:
            guard_jacc_clause = (
                f"lowers Ubiquitin long-range Top-L contact Jaccard from "
                f"{ubi_all:.4f} to {ubi_guard:.4f}"
            )
        lines.append(
            f"Selective fp32 guard: keeping {guard_prefixes!r} in fp32 keeps "
            f"{guarded.quantized_linear_layers}/{guarded.total_linear_layers} "
            f"{guarded_layer_noun} quantized and {guard_jacc_clause} "
            f"({result.n_proteins}-protein mean: "
            f"{all_int8.contact_top_l_jaccard_mean:.4f} -> "
            f"{guarded.contact_top_l_jaccard_mean:.4f})."
        )
    lines.append(f"Completed in {result.elapsed_seconds:.2f}s.")
    return "\n".join(lines)


__all__ = [
    "AVAILABLE_PRESETS",
    "ESM2_8M_MODEL_ID",
    "ESM2_CANONICAL_PANEL",
    "ESM2_FP32_GUARD_PREFIXES",
    "Esm2PresetResult",
    "Esm2RegimeMetrics",
    "ProteinSpec",
    "compute_contact_top_l_jaccard",
    "compute_contacts_from_attentions",
    "format_esm2_preset_report",
    "run_esm2_8m_preset",
]
