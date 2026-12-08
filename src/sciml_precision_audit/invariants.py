"""Numerical invariant audits for scientific machine learning surrogates.

All routines use only the Python standard library so invariant checks run
without SciPy or NumPy dependencies while accepting Python sequences,
NumPy arrays, and PyTorch tensors.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, List, Sequence


def _to_float_list(values: Any, name: str) -> List[float]:
    """Convert a 1D sequence, NumPy array, or PyTorch tensor to a list of floats."""
    if hasattr(values, "detach") or hasattr(values, "tolist"):
        array_like = values.detach() if hasattr(values, "detach") else values
        ndim = getattr(array_like, "ndim", None)
        if ndim is None and hasattr(array_like, "shape"):
            ndim = len(array_like.shape)
        if ndim is not None and ndim != 1:
            raise ValueError(f"{name} must be a 1D sequence.")
        if hasattr(array_like, "cpu"):
            array_like = array_like.cpu()
        converted = array_like.tolist()
        if not isinstance(converted, list) or any(isinstance(item, list) for item in converted):
            raise ValueError(f"{name} must be a 1D sequence.")
        values = converted
    elif isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a numeric sequence, not {type(values).__name__}.")

    if not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of numbers.")

    result = [float(v) for v in values]
    for idx, val in enumerate(result):
        if math.isnan(val) or math.isinf(val):
            raise ValueError(f"{name}[{idx}] must be finite, got {val}.")
    return result


def _average_ranks(values: Sequence[float]) -> List[float]:
    """Compute 1-based midranks with tie averaging."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


@dataclass(frozen=True)
class SweepMonotonicityReport:
    """Summary of monotonicity, plateau collapse, and derivative fidelity on a 1D sweep."""

    n_steps: int
    violations: int
    violation_rate: float
    zero_step_plateaus: int
    derivative_rel_mae: float
    max_abs_drift: float
    mean_abs_drift: float

    @property
    def plateau_rate(self) -> float:
        """Fraction of sweep intervals whose candidate increment is flat within flat_tol."""
        return self.zero_step_plateaus / self.n_steps

    def to_dict(self) -> dict[str, Any]:
        """Return report fields as a plain dictionary."""
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


@dataclass(frozen=True)
class RankingFidelityReport:
    """Summary of pairwise order preservation and top-1 agreement across candidate scores."""

    kendall_tau_a: float
    kendall_tau_b: float
    pairwise_inversions: int
    total_pairs: int
    inversion_rate: float
    top1_preserved: bool
    spearman_rho: float

    @property
    def kendall_tau(self) -> float:
        """Alias for tie-adjusted Kendall tau-b."""
        return self.kendall_tau_b

    def to_dict(self) -> dict[str, Any]:
        """Return report fields as a plain dictionary."""
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


def sweep_monotonicity_audit(
    x_grid: Any,
    y_ref: Any,
    y_cand: Any,
    expected_direction: str = "increasing",
    flat_tol: float = 1e-9,
) -> SweepMonotonicityReport:
    """Audit monotonicity, zero-step plateaus, and finite-difference slope error on a 1D sweep.

    Args:
        x_grid: Strictly increasing 1D coordinate grid of length >= 2.
        y_ref: Reference (for example fp32) predictions evaluated on ``x_grid``.
        y_cand: Candidate (for example quantized) predictions evaluated on ``x_grid``.
        expected_direction: Either ``"increasing"`` or ``"decreasing"``.
        flat_tol: Non-negative threshold classifying ``|dy_cand| <= flat_tol`` as a
            zero-step plateau and direction reversals beyond ``flat_tol`` as violations.

    Returns:
        ``SweepMonotonicityReport`` containing step counts, monotonicity violations,
        zero-step plateau count, finite-difference derivative relative MAE
        (``sum(|d_cand - d_ref|) / sum(|d_ref|)``), and pointwise absolute drift.
    """
    if expected_direction not in ("increasing", "decreasing"):
        raise ValueError(
            "expected_direction must be 'increasing' or 'decreasing', "
            f"got {repr(expected_direction)}."
        )
    if flat_tol < 0.0 or math.isnan(flat_tol) or math.isinf(flat_tol):
        raise ValueError(f"flat_tol must be a finite non-negative float, got {flat_tol}.")

    xs = _to_float_list(x_grid, "x_grid")
    yr = _to_float_list(y_ref, "y_ref")
    yc = _to_float_list(y_cand, "y_cand")

    n = len(xs)
    if n < 2:
        raise ValueError(f"Sweep requires at least 2 points, got {n}.")
    if not (len(yr) == n and len(yc) == n):
        raise ValueError(
            f"Length mismatch: len(x_grid)={n}, len(y_ref)={len(yr)}, len(y_cand)={len(yc)}."
        )

    n_steps = n - 1
    violations = 0
    zero_step_plateaus = 0
    deriv_err_sum = 0.0
    deriv_ref_sum = 0.0

    for i in range(n_steps):
        dx = xs[i + 1] - xs[i]
        if dx <= 0.0:
            raise ValueError(
                f"x_grid must be strictly increasing, but x_grid[{i + 1}] <= x_grid[{i}] "
                f"({xs[i + 1]} <= {xs[i]})."
            )
        dy_ref = yr[i + 1] - yr[i]
        dy_cand = yc[i + 1] - yc[i]

        if abs(dy_cand) <= flat_tol:
            zero_step_plateaus += 1
        elif expected_direction == "increasing" and dy_cand < -flat_tol:
            violations += 1
        elif expected_direction == "decreasing" and dy_cand > flat_tol:
            violations += 1

        d_ref = dy_ref / dx
        d_cand = dy_cand / dx
        deriv_err_sum += abs(d_cand - d_ref)
        deriv_ref_sum += abs(d_ref)

    if deriv_ref_sum == 0.0:
        derivative_rel_mae = 0.0 if deriv_err_sum == 0.0 else float("inf")
    else:
        derivative_rel_mae = deriv_err_sum / deriv_ref_sum

    abs_drifts = [abs(c - r) for r, c in zip(yr, yc)]
    max_abs_drift = max(abs_drifts)
    mean_abs_drift = sum(abs_drifts) / n

    return SweepMonotonicityReport(
        n_steps=n_steps,
        violations=violations,
        violation_rate=violations / n_steps,
        zero_step_plateaus=zero_step_plateaus,
        derivative_rel_mae=derivative_rel_mae,
        max_abs_drift=max_abs_drift,
        mean_abs_drift=mean_abs_drift,
    )


def ranking_fidelity_audit(
    ref_scores: Any,
    cand_scores: Any,
    lower_is_better: bool = True,
) -> RankingFidelityReport:
    """Audit pairwise ranking fidelity between reference and candidate scores.

    Computes exact Kendall tau-a, tie-adjusted Kendall tau-b, pairwise inversion
    counts, top-1 preservation, and tie-adjusted Spearman rank correlation without
    external scientific dependencies.

    Args:
        ref_scores: Reference scalar scores for a set of designs or states (length >= 2).
        cand_scores: Candidate scalar scores aligned with ``ref_scores``.
        lower_is_better: If True, smaller scores rank higher (for example drag
            coefficient). If False, larger scores rank higher (for example lift-to-drag).

    Returns:
        ``RankingFidelityReport`` with exact rank correlation and inversion statistics.
    """
    ref = _to_float_list(ref_scores, "ref_scores")
    cand = _to_float_list(cand_scores, "cand_scores")

    n = len(ref)
    if n < 2:
        raise ValueError(f"Ranking audit requires at least 2 items, got {n}.")
    if not (len(cand) == n):
        raise ValueError(
            f"Length mismatch: len(ref_scores)={n}, len(cand_scores)={len(cand)}."
        )

    total_pairs = n * (n - 1) // 2
    concordant = 0
    discordant = 0
    ties_ref_only = 0
    ties_cand_only = 0

    for i in range(n):
        ri = ref[i]
        ci = cand[i]
        for j in range(i + 1, n):
            dr = ri - ref[j]
            dc = ci - cand[j]
            if dr == 0.0 and dc == 0.0:
                continue  # tied in both rankings; Kendall tau-b leaves the pair out
            if dr == 0.0:
                ties_ref_only += 1
            elif dc == 0.0:
                ties_cand_only += 1
            elif (dr > 0.0 and dc > 0.0) or (dr < 0.0 and dc < 0.0):
                concordant += 1
            else:
                discordant += 1

    kendall_tau_a = (concordant - discordant) / total_pairs
    denom_ref = concordant + discordant + ties_cand_only
    denom_cand = concordant + discordant + ties_ref_only
    denom = math.sqrt(denom_ref * denom_cand)
    kendall_tau_b = 0.0 if denom == 0.0 else (concordant - discordant) / denom

    best_ref = min(ref) if lower_is_better else max(ref)
    best_cand = min(cand) if lower_is_better else max(cand)
    ref_top_indices = {idx for idx, val in enumerate(ref) if val == best_ref}
    cand_top_indices = {idx for idx, val in enumerate(cand) if val == best_cand}
    top1_preserved = cand_top_indices.issubset(ref_top_indices)

    ranks_ref = _average_ranks(ref)
    ranks_cand = _average_ranks(cand)
    mean_r = sum(ranks_ref) / n
    mean_c = sum(ranks_cand) / n
    cov = sum((r - mean_r) * (c - mean_c) for r, c in zip(ranks_ref, ranks_cand))
    var_r = sum((r - mean_r) ** 2 for r in ranks_ref)
    var_c = sum((c - mean_c) ** 2 for c in ranks_cand)
    spearman_denom = math.sqrt(var_r * var_c)
    spearman_rho = 0.0 if spearman_denom == 0.0 else cov / spearman_denom

    return RankingFidelityReport(
        kendall_tau_a=kendall_tau_a,
        kendall_tau_b=kendall_tau_b,
        pairwise_inversions=discordant,
        total_pairs=total_pairs,
        inversion_rate=discordant / total_pairs,
        top1_preserved=top1_preserved,
        spearman_rho=spearman_rho,
    )
