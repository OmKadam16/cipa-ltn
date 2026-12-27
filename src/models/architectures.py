"""Unified model factory for CiPA-LTN baselines and CiPA-LTN (Phase 3).

All models consume a precomputed feature tensor ``x: (B, in_dim)`` and share a
configurable MLP trunk using ``LayerNorm`` + ``SiLU`` (not BatchNorm, so batch
size 1 and CiPA 28 evaluation behave consistently).

Canonical output schema:
  * ``BINARY_HEADS`` = (herg_blocker_10um, herg_blocker_1um,
    nav15_blocker, cav12_blocker)
  * ``REGRESSION_HEADS`` = (herg_pchembl, nav15_pchembl, cav12_pchembl)

Models:
  * ``baseline_herg_mlp``: ``HergOnlyMLP`` (2 binary logits + hERG pIC50)
  * ``baseline_herg_ltn``: ``HergLTN`` (``HergOnlyMLP`` + ``HergAxiomLoss``)
  * ``baseline_multitask``: ``MultiTaskNN`` (4 binary + 3 pIC50 + TdP risk)
  * ``cipa_ltn``: ``CiPALTN`` (``MultiTaskNN`` backbone + ``CiPAAxiomLoss``)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from src.logic.cipa_axioms import CiPAAxiomLoss, HergAxiomLoss

# Canonical head order (kept identical to src.logic.cipa_axioms; asserted in tests).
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

__all__ = [
    "BINARY_HEADS",
    "REGRESSION_HEADS",
    "HERG_BINARY_HEADS",
    "MLPTrunk",
    "HergOnlyMLP",
    "HergLTN",
    "MultiTaskNN",
    "CiPALTN",
    "build_model",
]


class MLPTrunk(nn.Module):
    """Configurable shared MLP trunk: Linear -> LayerNorm -> SiLU -> Dropout."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int] = (512, 256),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if int(in_dim) <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")
        hidden_dims = tuple(int(h) for h in hidden_dims)
        if any(h <= 0 for h in hidden_dims):
            raise ValueError(f"hidden_dims must be positive, got {hidden_dims}")

        layers: list[nn.Module] = []
        prev_dim = int(in_dim)
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.SiLU())
            layers.append(nn.Dropout(float(dropout)))
            prev_dim = hidden_dim
        self.net = nn.Sequential(*layers)
        self.out_dim = prev_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HergOnlyMLP(nn.Module):
    """Baseline-1: hERG-only MLP.

    Returns:
      * ``binary_logits``: ``(B, 2)`` for
        ``(herg_blocker_10um, herg_blocker_1um)``
      * ``binary_probs``: ``(B, 2)`` sigmoid probabilities
      * ``pic50_preds``: ``(B, 1)`` predicted ``herg_pchembl``
    """

    binary_heads: tuple[str, ...] = HERG_BINARY_HEADS
    regression_heads: tuple[str, ...] = ("herg_pchembl",)

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int] = (512, 256),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.trunk = MLPTrunk(in_dim, hidden_dims=hidden_dims, dropout=dropout)
        self.binary_head = nn.Linear(self.trunk.out_dim, len(HERG_BINARY_HEADS))
        self.pic50_head = nn.Linear(self.trunk.out_dim, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.trunk(x)
        binary_logits = self.binary_head(hidden)
        return {
            "binary_logits": binary_logits,
            "binary_probs": torch.sigmoid(binary_logits),
            "pic50_preds": self.pic50_head(hidden),
        }


class HergLTN(nn.Module):
    """Baseline-2: hERG-only MLP plus differentiable hERG LTN axioms."""

    binary_heads: tuple[str, ...] = HERG_BINARY_HEADS
    regression_heads: tuple[str, ...] = ("herg_pchembl",)

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int] = (512, 256),
        dropout: float = 0.2,
        *,
        p: int = 2,
        slope: float = 1.0,
        temperature: float | None = None,
        pchembl_10um_center: float = 5.0,
        pchembl_1um_center: float = 6.0,
        axiom_loss: HergAxiomLoss | None = None,
    ) -> None:
        super().__init__()
        self.backbone = HergOnlyMLP(
            in_dim, hidden_dims=hidden_dims, dropout=dropout
        )
        if axiom_loss is None:
            from src.logic.cipa_axioms import HergAxiomLoss

            axiom_loss = HergAxiomLoss(
                p=p,
                slope=slope,
                temperature=temperature,
                pchembl_10um_center=pchembl_10um_center,
                pchembl_1um_center=pchembl_1um_center,
            )
        self.axiom_loss = axiom_loss

    @property
    def trunk(self) -> MLPTrunk:
        return self.backbone.trunk

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.backbone(x)

    def compute_logic_loss(
        self, outputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return self.axiom_loss(outputs["binary_probs"], outputs["pic50_preds"])


class MultiTaskNN(nn.Module):
    """Baseline-3: shared-trunk multi-task network without logic axioms.

    Returns:
      * ``binary_logits``: ``(B, 4)`` in ``BINARY_HEADS`` order
      * ``binary_probs``: ``(B, 4)``
      * ``pic50_preds``: ``(B, 3)`` in ``REGRESSION_HEADS`` order
      * ``tdp_risk_logit``: ``(B, 1)``
      * ``tdp_risk_prob``: ``(B, 1)``
    """

    binary_heads: tuple[str, ...] = BINARY_HEADS
    regression_heads: tuple[str, ...] = REGRESSION_HEADS

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int] = (512, 256),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.trunk = MLPTrunk(in_dim, hidden_dims=hidden_dims, dropout=dropout)
        self.binary_head = nn.Linear(self.trunk.out_dim, len(BINARY_HEADS))
        self.regression_head = nn.Linear(
            self.trunk.out_dim, len(REGRESSION_HEADS)
        )
        self.tdp_head = nn.Linear(self.trunk.out_dim, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.trunk(x)
        binary_logits = self.binary_head(hidden)
        tdp_risk_logit = self.tdp_head(hidden)
        return {
            "binary_logits": binary_logits,
            "binary_probs": torch.sigmoid(binary_logits),
            "pic50_preds": self.regression_head(hidden),
            "tdp_risk_logit": tdp_risk_logit,
            "tdp_risk_prob": torch.sigmoid(tdp_risk_logit),
        }


class CiPALTN(nn.Module):
    """CiPA-LTN: MultiTaskNN backbone plus differentiable CiPA biophysical axioms.

    Has the exact same backbone and parameter count as ``MultiTaskNN`` for
    identical ``in_dim`` / ``hidden_dims`` / ``dropout`` (apples-to-apples).
    """

    binary_heads: tuple[str, ...] = BINARY_HEADS
    regression_heads: tuple[str, ...] = REGRESSION_HEADS

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int] = (512, 256),
        dropout: float = 0.2,
        *,
        p: int = 2,
        axiom_weights: Sequence[float] | None = None,
        slope: float = 1.0,
        temperature: float | None = None,
        pchembl_10um_center: float = 5.0,
        pchembl_1um_center: float = 6.0,
        detach_channels_for_tdp: bool = False,
        use_negative_herg_axiom: bool = False,
        mask_pic50_axiom: bool = False,
        axiom_loss: CiPAAxiomLoss | None = None,
    ) -> None:
        super().__init__()
        self.backbone = MultiTaskNN(
            in_dim, hidden_dims=hidden_dims, dropout=dropout
        )
        if axiom_loss is None:
            from src.logic.cipa_axioms import CiPAAxiomLoss

            axiom_loss = CiPAAxiomLoss(
                p=p,
                axiom_weights=axiom_weights,
                slope=slope,
                temperature=temperature,
                pchembl_10um_center=pchembl_10um_center,
                pchembl_1um_center=pchembl_1um_center,
                detach_channels_for_tdp=detach_channels_for_tdp,
                use_negative_herg_axiom=use_negative_herg_axiom,
                mask_pic50_axiom=mask_pic50_axiom,
            )
        self.axiom_loss = axiom_loss

    @property
    def trunk(self) -> MLPTrunk:
        return self.backbone.trunk

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.backbone(x)

    def compute_logic_loss(
        self,
        outputs: dict[str, torch.Tensor],
        pchembl_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.axiom_loss(
            outputs["binary_probs"],
            outputs["pic50_preds"],
            outputs["tdp_risk_prob"],
            pchembl_mask=pchembl_mask,
        )


_MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "baseline_herg_mlp": HergOnlyMLP,
    "baseline_herg_ltn": HergLTN,
    "baseline_multitask": MultiTaskNN,
    "cipa_ltn": CiPALTN,
}


def build_model(model_name: str, in_dim: int, **kwargs: Any) -> nn.Module:
    """Build a model by name.

    Accepted names: ``baseline_herg_mlp``, ``baseline_herg_ltn``,
    ``baseline_multitask``, ``cipa_ltn``. Remaining keyword arguments are passed
    to the model constructor (e.g. ``hidden_dims=(256, 128)``, ``dropout=0.1``,
    axiom parameters for the LTN variants).
    """
    key = str(model_name).strip().lower()
    if key not in _MODEL_REGISTRY:
        valid = ", ".join(sorted(_MODEL_REGISTRY))
        raise ValueError(f"Unknown model_name {model_name!r}; valid names: {valid}")
    return _MODEL_REGISTRY[key](in_dim, **kwargs)
