"""Differentiable biophysical axioms for CiPA-LTN (Phase 3).

Implemented with real LTNtorch fuzzy operators from ``ltn.fuzzy_ops``:
``NotStandard``, ``AndProd``, ``OrProbSum``, ``ImpliesReichenbach``,
``AggregPMeanError`` and ``SatAgg``.

Canonical channel order (shared with :mod:`src.models.architectures`):
  * ``BINARY_HEADS = ("herg_blocker_10um", "herg_blocker_1um",
    "nav15_blocker", "cav12_blocker")``
  * ``REGRESSION_HEADS = ("herg_pchembl", "nav15_pchembl", "cav12_pchembl")``
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
from ltn import fuzzy_ops

BINARY_HEADS: tuple[str, ...] = (
    "herg_blocker_10um",
    "herg_blocker_1um",
    "nav15_blocker",
    "cav12_blocker",
)
REGRESSION_HEADS: tuple[str, ...] = (
    "herg_pchembl",
    "nav15_pchembl",
    "cav12_pchembl",
)
HERG_BINARY_HEADS: tuple[str, ...] = BINARY_HEADS[:2]


def _clamp01(value: torch.Tensor) -> torch.Tensor:
    return torch.clamp(value, 0.0, 1.0)


def _require_tensor(value: Any, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _as_prob_matrix(value: Any, n_cols: int, name: str) -> torch.Tensor:
    tensor = _require_tensor(value, name)
    if tensor.ndim != 2 or tensor.shape[1] != n_cols:
        raise ValueError(
            f"{name} must have shape (B, {n_cols}), got {tuple(tensor.shape)}"
        )
    if tensor.shape[0] == 0:
        raise ValueError(f"{name} must have a non-empty batch dimension")
    return tensor


def _as_pic50_matrix(value: Any, n_cols: int, name: str) -> torch.Tensor:
    tensor = _require_tensor(value, name)
    if tensor.ndim == 1 and n_cols == 1:
        tensor = tensor.unsqueeze(-1)
    if tensor.ndim != 2 or tensor.shape[1] != n_cols:
        raise ValueError(
            f"{name} must have shape (B, {n_cols}), got {tuple(tensor.shape)}"
        )
    if tensor.shape[0] == 0:
        raise ValueError(f"{name} must have a non-empty batch dimension")
    return tensor


def _as_tdp_vector(value: Any, name: str) -> torch.Tensor:
    tensor = _require_tensor(value, name)
    if tensor.ndim == 2 and tensor.shape[1] == 1:
        tensor = tensor.squeeze(-1)
    if tensor.ndim != 1:
        raise ValueError(
            f"{name} must have shape (B,) or (B, 1), got {tuple(tensor.shape)}"
        )
    if tensor.shape[0] == 0:
        raise ValueError(f"{name} must have a non-empty batch dimension")
    return tensor


def _resolve_slope(slope: float, temperature: float | None) -> float:
    if temperature is not None:
        if float(temperature) <= 0.0:
            raise ValueError("temperature must be positive")
        slope = 1.0 / float(temperature)
    slope = float(slope)
    if slope <= 0.0:
        raise ValueError("slope must be positive")
    return slope


class _BaseAxiomLoss(nn.Module):
    """Shared LTNtorch operator plumbing for hERG and CiPA axiom losses."""

    def __init__(
        self,
        p: int = 2,
        slope: float = 1.0,
        pchembl_10um_center: float = 5.0,
        pchembl_1um_center: float = 6.0,
        temperature: float | None = None,
    ) -> None:
        super().__init__()
        if float(p) < 1.0:
            raise ValueError("p must be >= 1")
        self.p = p
        self.slope = _resolve_slope(slope, temperature)
        self.pchembl_10um_center = float(pchembl_10um_center)
        self.pchembl_1um_center = float(pchembl_1um_center)

        self.and_op = fuzzy_ops.AndProd()
        self.implies_op = fuzzy_ops.ImpliesReichenbach()
        self.quantifier = fuzzy_ops.AggregPMeanError(p=self.p)
        self.sat_agg = fuzzy_ops.SatAgg(
            agg_op=fuzzy_ops.AggregPMeanError(p=self.p)
        )

    def _block_from_pic50(
        self, pic50: torch.Tensor, center: float
    ) -> torch.Tensor:
        return torch.sigmoid(self.slope * (pic50 - float(center)))

    def _equivalence(
        self, antecedent: torch.Tensor, consequent: torch.Tensor
    ) -> torch.Tensor:
        forward = self.implies_op(antecedent, consequent)
        backward = self.implies_op(consequent, antecedent)
        return self.and_op(forward, backward)

    def _forall(self, per_sample: torch.Tensor) -> torch.Tensor:
        return _clamp01(self.quantifier(per_sample, dim=0))

    def _sat_agg_scalars(self, *axiom_scalars: torch.Tensor) -> torch.Tensor:
        return _clamp01(self.sat_agg(*axiom_scalars))


class HergAxiomLoss(_BaseAxiomLoss):
    """Single-channel hERG logic axioms (Baseline-2: hERG-LTN).

    Axioms (all universally quantified over the batch with
    ``AggregPMeanError`` and combined with ``SatAgg``):
      1. ``herg_threshold_monotonicity``:
         ``herg_blocker_1uM(x) -> herg_blocker_10uM(x)``
      2. ``herg_potency_consistency``:
         predicted ``herg_pchembl`` maps through a smooth sigmoid centered at
         pIC50 = 5.0 (10 µM) and pIC50 = 6.0 (1 µM), and must agree with the
         predicted blocker probabilities at those thresholds. Agreement is the
         fuzzy equivalence ``(a -> b) & (b -> a)`` using ``ImpliesReichenbach``
         and ``AndProd``.

    Args:
        p: Exponent for ``AggregPMeanError`` (default 2).
        slope: Logistic slope (inverse temperature) of the pIC50-to-block sigmoid.
        pchembl_10um_center: Center of the 10 µM block sigmoid (default 5.0).
        pchembl_1um_center: Center of the 1 µM block sigmoid (default 6.0).
        temperature: Optional temperature; when given, ``slope = 1 / temperature``.
    """

    def __init__(
        self,
        p: int = 2,
        slope: float = 1.0,
        pchembl_10um_center: float = 5.0,
        pchembl_1um_center: float = 6.0,
        temperature: float | None = None,
    ) -> None:
        super().__init__(
            p=p,
            slope=slope,
            pchembl_10um_center=pchembl_10um_center,
            pchembl_1um_center=pchembl_1um_center,
            temperature=temperature,
        )

    def forward(
        self,
        binary_probs: torch.Tensor,
        pic50_preds: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute hERG axiom satisfaction.

        Args:
            binary_probs: ``(B, 2)`` probabilities in order
                ``(herg_blocker_10um, herg_blocker_1um)``.
            pic50_preds: ``(B, 1)`` or ``(B,)`` predicted hERG pIC50.

        Returns:
            Dict with scalar tensors ``loss`` (``1 - sat_total``),
            ``sat_total``, ``sat_mono``, and ``sat_potency``.
        """
        probs = _as_prob_matrix(binary_probs, 2, "HergAxiomLoss.binary_probs")
        pic50_matrix = _as_pic50_matrix(
            pic50_preds, 1, "HergAxiomLoss.pic50_preds"
        )
        if probs.shape[0] != pic50_matrix.shape[0]:
            raise ValueError(
                "HergAxiomLoss batch size mismatch: "
                f"binary_probs has {probs.shape[0]}, pic50_preds has {pic50_matrix.shape[0]}"
            )

        herg_10 = _clamp01(probs[:, 0])
        herg_1 = _clamp01(probs[:, 1])
        pic50 = pic50_matrix[:, 0]

        # Axiom 1: 1 uM blocker implies 10 uM blocker.
        monotonicity = self.implies_op(herg_1, herg_10)
        sat_mono = self._forall(monotonicity)

        # Axiom 2: pIC50-derived threshold probabilities agree with head probs.
        expected_10 = self._block_from_pic50(pic50, self.pchembl_10um_center)
        expected_1 = self._block_from_pic50(pic50, self.pchembl_1um_center)
        consistency_10 = self._equivalence(expected_10, herg_10)
        consistency_1 = self._equivalence(expected_1, herg_1)
        potency = self.and_op(consistency_10, consistency_1)
        sat_potency = self._forall(potency)

        sat_total = self._sat_agg_scalars(sat_mono, sat_potency)
        return {
            "loss": 1.0 - sat_total,
            "sat_total": sat_total,
            "sat_mono": sat_mono,
            "sat_potency": sat_potency,
        }


class CiPAAxiomLoss(_BaseAxiomLoss):
    """Multi-channel CiPA biophysical axioms (CiPA-LTN).

    Axioms (universally quantified over the batch with ``AggregPMeanError``):
      1. ``sat_axiom1`` / ``sat_pure_herg``:
         ``(hERG_10uM & !Nav15 & !Cav12) -> TdP_Risk``
      2. ``sat_axiom2`` / ``sat_cancellation``:
         ``(hERG_10uM & (Cav12 | Nav15)) -> !TdP_Risk``
      3. ``sat_axiom3`` / ``sat_monotonicity``:
         ``hERG_1uM -> hERG_10uM`` plus per-channel consistency between
         sigmoid-mapped predicted pIC50 (centers 5.0 for 10 µM, plus 6.0 for
         hERG 1 µM) and predicted block probabilities for hERG, Nav1.5, Cav1.2.
      4. ``sat_axiom4`` (optional, ``use_negative_herg_axiom=True``):
         ``!hERG_10uM -> !TdP_Risk``. Closes the vacuous implication when
         Axioms 1 and 2 have ``hERG_10uM`` in their antecedent.

    The axiom satisfactions are aggregated with ``SatAgg``
    (``AggregPMeanError``). When ``axiom_weights`` is provided, the loss uses
    the equivalent weighted generalization of ``SatAgg``'s p-mean-error:
    ``1 - (sum_i w_i (1 - s_i)^p)^(1/p)`` with normalized weights ``sum_i w_i = 1``.

    Args:
        p: Exponent for ``AggregPMeanError`` (default 2).
        axiom_weights: Optional non-negative weights for axioms 1-3, or 1-4
            when ``use_negative_herg_axiom=True``. With the flag enabled and
            length-3 weights, a weight of 1.0 is appended for Axiom 4 (equal
            to Axioms 1 and 2) before normalizing.
        slope: Logistic slope (inverse temperature) of the pIC50 sigmoids.
        pchembl_10um_center: Center of the 10 µM block sigmoid (default 5.0).
        pchembl_1um_center: Center of the 1 µM block sigmoid (default 6.0).
        temperature: Optional temperature; when given, ``slope = 1 / temperature``.
        detach_channels_for_tdp: When True, detach the channel probabilities
            used by Axioms 1, 2, and 4 so logic gradients train
            ``tdp_risk_prob`` only and do not distort the channel heads.
            Axiom 3 is unchanged.
        use_negative_herg_axiom: When True, add Axiom 4
            ``!hERG_10uM -> !TdP_Risk`` so non-hERG blockers are not flagged
            as High TdP risk. Default False keeps v1/v2 behavior identical.
        mask_pic50_axiom: When True and ``pchembl_mask`` is passed to
            :meth:`forward`, restrict Axiom 3's pIC50-to-probability
            consistency terms to rows with ``mask_pchembl == 1`` while keeping
            binary ``1uM -> 10uM`` monotonicity active on all rows.
    """

    def __init__(
        self,
        p: int = 2,
        axiom_weights: Sequence[float] | None = None,
        slope: float = 1.0,
        pchembl_10um_center: float = 5.0,
        pchembl_1um_center: float = 6.0,
        temperature: float | None = None,
        detach_channels_for_tdp: bool = False,
        use_negative_herg_axiom: bool = False,
        mask_pic50_axiom: bool = False,
    ) -> None:
        super().__init__(
            p=p,
            slope=slope,
            pchembl_10um_center=pchembl_10um_center,
            pchembl_1um_center=pchembl_1um_center,
            temperature=temperature,
        )
        self.detach_channels_for_tdp = bool(detach_channels_for_tdp)
        self.use_negative_herg_axiom = bool(use_negative_herg_axiom)
        self.mask_pic50_axiom = bool(mask_pic50_axiom)
        self.not_op = fuzzy_ops.NotStandard()
        self.or_op = fuzzy_ops.OrProbSum()

        if axiom_weights is None:
            self.axiom_weights: tuple[float, ...] | None = None
        else:
            weights = [float(w) for w in axiom_weights]
            if self.use_negative_herg_axiom:
                if len(weights) == 3:
                    weights.append(1.0)
                if len(weights) != 4:
                    raise ValueError(
                        "axiom_weights must have length 3 or 4 "
                        "(axioms 1, 2, 3, 4)"
                    )
            elif len(weights) != 3:
                raise ValueError("axiom_weights must have length 3 (axioms 1, 2, 3)")
            if any((not torch.isfinite(torch.tensor(w)).item()) or w < 0 for w in weights):
                raise ValueError("axiom_weights must be finite and non-negative")
            total = float(sum(weights))
            if total <= 0.0:
                raise ValueError("axiom_weights must have a positive sum")
            self.axiom_weights = tuple(weight / total for weight in weights)

    def _aggregate_axioms(
        self,
        sat_axiom1: torch.Tensor,
        sat_axiom2: torch.Tensor,
        sat_axiom3: torch.Tensor,
        sat_axiom4: torch.Tensor | None = None,
    ) -> torch.Tensor:
        axioms = [sat_axiom1, sat_axiom2, sat_axiom3]
        if sat_axiom4 is not None:
            axioms.append(sat_axiom4)
        if self.axiom_weights is None:
            return self._sat_agg_scalars(*axioms)
        # Weighted generalization of SatAgg's AggregPMeanError(p) with
        # normalized weights summing to 1 (matches SatAgg when all weights equal).
        scores = torch.stack(axioms)
        weights = torch.as_tensor(
            self.axiom_weights, dtype=scores.dtype, device=scores.device
        )
        errors = (1.0 - scores).clamp(0.0, 1.0).pow(self.p)
        weighted_error = (weights * errors).sum()
        return _clamp01(
            1.0 - weighted_error.clamp(min=0.0).pow(1.0 / float(self.p))
        )

    def forward(
        self,
        binary_probs: torch.Tensor,
        pic50_preds: torch.Tensor,
        tdp_risk_prob: torch.Tensor,
        pchembl_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute CiPA axiom satisfactions and the combined loss.

        Args:
            binary_probs: ``(B, 4)`` probabilities in order
                ``(herg_blocker_10um, herg_blocker_1um, nav15_blocker, cav12_blocker)``.
            pic50_preds: ``(B, 3)`` predicted pIC50 in order
                ``(herg_pchembl, nav15_pchembl, cav12_pchembl)``.
            tdp_risk_prob: ``(B,)`` or ``(B, 1)`` predicted High-TdP probability.

        Returns:
            Dict with scalar tensors ``loss``, ``sat_total``, ``sat_axiom1``,
            ``sat_axiom2``, and ``sat_axiom3``, all in ``[0, 1]``. When
            ``use_negative_herg_axiom=True``, also ``sat_axiom4``.
        """
        probs = _as_prob_matrix(binary_probs, 4, "CiPAAxiomLoss.binary_probs")
        pic50_matrix = _as_pic50_matrix(
            pic50_preds, 3, "CiPAAxiomLoss.pic50_preds"
        )
        tdp = _as_tdp_vector(tdp_risk_prob, "CiPAAxiomLoss.tdp_risk_prob")
        batch = probs.shape[0]
        if pic50_matrix.shape[0] != batch or tdp.shape[0] != batch:
            raise ValueError(
                "CiPAAxiomLoss batch size mismatch: "
                f"binary_probs={probs.shape[0]}, pic50_preds={pic50_matrix.shape[0]}, "
                f"tdp_risk_prob={tdp.shape[0]}"
            )

        herg_10 = _clamp01(probs[:, 0])
        herg_1 = _clamp01(probs[:, 1])
        nav15 = _clamp01(probs[:, 2])
        cav12 = _clamp01(probs[:, 3])
        tdp = _clamp01(tdp)

        # Axioms 1, 2, and 4 use detached channel tensors when requested so
        # logic gradients train the TdP head without distorting channel heads.
        h10_tdp = herg_10.detach() if self.detach_channels_for_tdp else herg_10
        n15_tdp = nav15.detach() if self.detach_channels_for_tdp else nav15
        c12_tdp = cav12.detach() if self.detach_channels_for_tdp else cav12

        # Axiom 1: pure hERG block (no inward current compensation) implies TdP risk.
        pure_antecedent = self.and_op(
            self.and_op(h10_tdp, self.not_op(n15_tdp)), self.not_op(c12_tdp)
        )
        pure_implication = self.implies_op(pure_antecedent, tdp)
        sat_axiom1 = self._forall(pure_implication)

        # Axiom 2: hERG block with inward current block attenuates TdP risk.
        inward_current = self.or_op(c12_tdp, n15_tdp)
        cancellation_antecedent = self.and_op(h10_tdp, inward_current)
        cancellation_implication = self.implies_op(
            cancellation_antecedent, self.not_op(tdp)
        )
        sat_axiom2 = self._forall(cancellation_implication)

        # Axiom 3: potency / threshold consistency across all channels.
        mono_herg = self.implies_op(herg_1, herg_10)

        herg_10_expected = self._block_from_pic50(
            pic50_matrix[:, 0], self.pchembl_10um_center
        )
        nav15_10_expected = self._block_from_pic50(
            pic50_matrix[:, 1], self.pchembl_10um_center
        )
        cav12_10_expected = self._block_from_pic50(
            pic50_matrix[:, 2], self.pchembl_10um_center
        )
        herg_1_expected = self._block_from_pic50(
            pic50_matrix[:, 0], self.pchembl_1um_center
        )

        cons_herg_10 = self._equivalence(herg_10_expected, herg_10)
        cons_herg_1 = self._equivalence(herg_1_expected, herg_1)
        cons_nav15_10 = self._equivalence(nav15_10_expected, nav15)
        cons_cav12_10 = self._equivalence(cav12_10_expected, cav12)

        if self.mask_pic50_axiom and pchembl_mask is not None:
            if pchembl_mask.shape != pic50_matrix.shape:
                raise ValueError(
                    "pchembl_mask must have shape "
                    f"{tuple(pic50_matrix.shape)}, got {tuple(pchembl_mask.shape)}"
                )
            pm = (pchembl_mask > 0).to(device=probs.device)
            ones = torch.ones_like(cons_herg_10)
            # Masked-out rows map to 1.0 (AndProd identity): exact zero penalty & grad.
            cons_herg_10 = torch.where(pm[:, 0], cons_herg_10, ones)
            cons_herg_1 = torch.where(pm[:, 0], cons_herg_1, ones)
            cons_nav15_10 = torch.where(pm[:, 1], cons_nav15_10, ones)
            cons_cav12_10 = torch.where(pm[:, 2], cons_cav12_10, ones)

        per_sample_axiom3 = self.and_op(
            self.and_op(mono_herg, cons_herg_10),
            self.and_op(
                cons_herg_1,
                self.and_op(cons_nav15_10, cons_cav12_10),
            ),
        )
        sat_axiom3 = self._forall(per_sample_axiom3)

        sat_axiom4: torch.Tensor | None = None
        if self.use_negative_herg_axiom:
            # Axiom 4: non-hERG blockers should not be flagged as High TdP risk.
            neg_herg_implication = self.implies_op(
                self.not_op(h10_tdp), self.not_op(tdp)
            )
            sat_axiom4 = self._forall(neg_herg_implication)

        sat_total = self._aggregate_axioms(
            sat_axiom1, sat_axiom2, sat_axiom3, sat_axiom4
        )
        outputs = {
            "loss": 1.0 - sat_total,
            "sat_total": sat_total,
            "sat_axiom1": sat_axiom1,
            "sat_axiom2": sat_axiom2,
            "sat_axiom3": sat_axiom3,
        }
        if sat_axiom4 is not None:
            outputs["sat_axiom4"] = sat_axiom4
        return outputs


@torch.no_grad()
def compute_biophysical_tdp_risk(
    herg_10um: Any,
    nav15: Any,
    cav12: Any,
) -> float | torch.Tensor:
    """Inference-only attenuation-adjusted TdP risk score.

    Returns the residual (attenuation-adjusted) TdP risk score
    ``clip(hERG_10uM) * (1 - clip(Nav1.5)) * (1 - clip(Cav1.2))``. Higher means
    higher residual TdP risk after inward-current cancellation: pure hERG block
    with low Nav1.5/Cav1.2 stays near 1, while a balanced verapamil/ranolazine-
    like profile with strong Cav1.2/Nav1.5 block is attenuated toward 0. This is
    a net risk score, not the raw attenuation magnitude. Inputs may be scalars,
    Python floats, or tensors; scalar inputs return a Python float.
    """
    h = _clamp01(torch.as_tensor(herg_10um, dtype=torch.float32))
    n = _clamp01(torch.as_tensor(nav15, dtype=torch.float32))
    c = _clamp01(torch.as_tensor(cav12, dtype=torch.float32))
    score = h * (1.0 - n) * (1.0 - c)
    if score.ndim == 0:
        return float(score.item())
    return score
