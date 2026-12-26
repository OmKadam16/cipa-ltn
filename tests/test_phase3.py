"""Phase 3 tests: LTNtorch biophysical axioms and unified model factory."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.logic.cipa_axioms import (  # noqa: E402
    BINARY_HEADS,
    HERG_BINARY_HEADS,
    REGRESSION_HEADS,
    CiPAAxiomLoss,
    HergAxiomLoss,
    compute_biophysical_tdp_risk,
)
from src.models.architectures import (  # noqa: E402
    BINARY_HEADS as ARCH_BINARY_HEADS,
    REGRESSION_HEADS as ARCH_REGRESSION_HEADS,
    CiPALTN,
    HergLTN,
    HergOnlyMLP,
    MLPTrunk,
    MultiTaskNN,
    build_model,
)

ALL_MODEL_NAMES = (
    "baseline_herg_mlp",
    "baseline_herg_ltn",
    "baseline_multitask",
    "cipa_ltn",
)
HERG_MODELS = ("baseline_herg_mlp", "baseline_herg_ltn")


def _cipa_profile(
    herg_10: float,
    herg_1: float,
    nav15: float,
    cav12: float,
    p_herg: float = 5.0,
    p_nav15: float = 5.0,
    p_cav12: float = 5.0,
    tdp: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    binary = torch.tensor(
        [[herg_10, herg_1, nav15, cav12]], dtype=torch.float32
    )
    pic50 = torch.tensor([[p_herg, p_nav15, p_cav12]], dtype=torch.float32)
    tdp_tensor = torch.tensor([tdp], dtype=torch.float32)
    return binary, pic50, tdp_tensor


def test_head_order_constants() -> None:
    assert BINARY_HEADS == (
        "herg_blocker_10um",
        "herg_blocker_1um",
        "nav15_blocker",
        "cav12_blocker",
    )
    assert REGRESSION_HEADS == (
        "herg_pchembl",
        "nav15_pchembl",
        "cav12_pchembl",
    )
    assert HERG_BINARY_HEADS == ("herg_blocker_10um", "herg_blocker_1um")
    assert ARCH_BINARY_HEADS == BINARY_HEADS
    assert ARCH_REGRESSION_HEADS == REGRESSION_HEADS


@pytest.mark.parametrize("model_name", ALL_MODEL_NAMES)
@pytest.mark.parametrize("batch_size", [1, 16])
def test_build_model_shapes_and_logic_outputs(
    model_name: str, batch_size: int
) -> None:
    torch.manual_seed(0)
    model = build_model(
        model_name, in_dim=12, hidden_dims=(64, 32), dropout=0.2
    )
    model.eval()
    x = torch.randn(batch_size, 12)
    outputs = model(x)

    if model_name in HERG_MODELS:
        expected_shapes = {
            "binary_logits": (batch_size, 2),
            "binary_probs": (batch_size, 2),
            "pic50_preds": (batch_size, 1),
        }
    else:
        expected_shapes = {
            "binary_logits": (batch_size, 4),
            "binary_probs": (batch_size, 4),
            "pic50_preds": (batch_size, 3),
            "tdp_risk_logit": (batch_size, 1),
            "tdp_risk_prob": (batch_size, 1),
        }
    assert expected_shapes.keys() == outputs.keys()
    for key, shape in expected_shapes.items():
        value = outputs[key]
        assert isinstance(value, torch.Tensor)
        assert value.shape == shape, f"{model_name} {key}: {value.shape} != {shape}"
        assert torch.isfinite(value).all(), f"{model_name} {key} is not finite"
    assert ((outputs["binary_probs"] >= 0) & (outputs["binary_probs"] <= 1)).all()
    if "tdp_risk_prob" in outputs:
        assert ((outputs["tdp_risk_prob"] >= 0) & (outputs["tdp_risk_prob"] <= 1)).all()

    if model_name == "baseline_herg_ltn":
        logic = model.compute_logic_loss(outputs)
        assert set(logic) == {"loss", "sat_total", "sat_mono", "sat_potency"}
    elif model_name == "cipa_ltn":
        logic = model.compute_logic_loss(outputs)
        assert set(logic) == {
            "loss",
            "sat_total",
            "sat_axiom1",
            "sat_axiom2",
            "sat_axiom3",
        }
    else:
        logic = None

    if logic is not None:
        assert isinstance(logic["loss"], torch.Tensor)
        assert logic["loss"].shape == torch.Size([])
        for key, value in logic.items():
            assert torch.isfinite(value).all(), f"{model_name} logic {key} not finite"
            assert 0.0 <= float(value.item()) <= 1.0, f"{model_name} {key} out of range"
        assert float(logic["loss"].item()) == pytest.approx(
            1.0 - float(logic["sat_total"].item()), abs=1e-6
        )


@pytest.mark.parametrize("model_name", ALL_MODEL_NAMES)
def test_all_parameters_receive_nonzero_finite_gradients(model_name: str) -> None:
    torch.manual_seed(42)
    model = build_model(
        model_name, in_dim=10, hidden_dims=(32, 16), dropout=0.0
    )
    model.eval()  # deterministic: no dropout zeros
    x = torch.randn(16, 10)
    outputs = model(x)

    loss = (
        outputs["binary_logits"].pow(2).mean()
        + outputs["pic50_preds"].pow(2).mean()
    )
    if "tdp_risk_logit" in outputs:
        loss = loss + outputs["tdp_risk_logit"].pow(2).mean()
    if hasattr(model, "compute_logic_loss"):
        logic = model.compute_logic_loss(outputs)
        loss = loss + logic["loss"]
    loss.backward()

    params = list(model.named_parameters())
    assert params, f"{model_name} has no parameters"
    for name, param in params:
        assert param.grad is not None, f"{model_name}: no gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"{model_name}: non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, (
            f"{model_name}: zero gradient for {name}"
        )


def test_trunk_uses_layernorm_and_silu_not_batchnorm() -> None:
    trunk = MLPTrunk(
        in_dim=8, hidden_dims=(512, 256), dropout=0.2
    )
    modules = list(trunk.modules())
    assert any(isinstance(m, nn.LayerNorm) for m in modules)
    assert any(isinstance(m, nn.SiLU) for m in modules)
    assert any(isinstance(m, nn.Dropout) for m in modules)
    assert not any(
        isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
        for m in modules
    )
    out = trunk(torch.randn(2, 8))
    assert out.shape == (2, 256)

    model = build_model("cipa_ltn", in_dim=8)
    assert isinstance(model, CiPALTN)
    assert model.binary_heads == BINARY_HEADS
    assert model.regression_heads == REGRESSION_HEADS


def test_build_model_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown model_name"):
        build_model("not_a_model", in_dim=8)


def test_axiom1_pure_herg_profile_rewards_high_tdp_risk() -> None:
    loss_fn = CiPAAxiomLoss()
    binary, pic50, tdp_high = _cipa_profile(
        herg_10=0.95,
        herg_1=0.80,
        nav15=0.05,
        cav12=0.05,
        p_herg=6.0,
        p_nav15=4.5,
        p_cav12=4.5,
        tdp=0.90,
    )
    _, _, tdp_low = _cipa_profile(
        herg_10=0.95,
        herg_1=0.80,
        nav15=0.05,
        cav12=0.05,
        p_herg=6.0,
        p_nav15=4.5,
        p_cav12=4.5,
        tdp=0.10,
    )
    high = loss_fn(binary, pic50, tdp_high)
    low = loss_fn(binary, pic50, tdp_low)
    assert high["sat_axiom1"].item() > low["sat_axiom1"].item()


def test_axiom2_cancellation_profile_rewards_low_tdp_risk() -> None:
    loss_fn = CiPAAxiomLoss()
    binary, pic50, tdp_low = _cipa_profile(
        herg_10=0.95,
        herg_1=0.80,
        nav15=0.10,
        cav12=0.90,
        p_herg=6.0,
        p_nav15=4.0,
        p_cav12=6.8,
        tdp=0.10,
    )
    _, _, tdp_high = _cipa_profile(
        herg_10=0.95,
        herg_1=0.80,
        nav15=0.10,
        cav12=0.90,
        p_herg=6.0,
        p_nav15=4.0,
        p_cav12=6.8,
        tdp=0.90,
    )
    low = loss_fn(binary, pic50, tdp_low)
    high = loss_fn(binary, pic50, tdp_high)
    assert low["sat_axiom2"].item() > high["sat_axiom2"].item()


def test_axiom3_monotonicity_violation_lowers_satisfaction() -> None:
    loss_fn = CiPAAxiomLoss()
    binary_consistent, pic50, tdp = _cipa_profile(
        herg_10=0.95,
        herg_1=0.10,
        nav15=0.20,
        cav12=0.20,
        p_herg=5.5,
        p_nav15=4.8,
        p_cav12=4.8,
        tdp=0.3,
    )
    binary_violating, _, _ = _cipa_profile(
        herg_10=0.10,
        herg_1=0.95,
        nav15=0.20,
        cav12=0.20,
        p_herg=5.5,
        p_nav15=4.8,
        p_cav12=4.8,
        tdp=0.3,
    )
    consistent = loss_fn(binary_consistent, pic50, tdp)
    violating = loss_fn(binary_violating, pic50, tdp)
    assert violating["sat_axiom3"].item() < consistent["sat_axiom3"].item()


def test_axiom3_pic50_consistency_violation_lowers_satisfaction() -> None:
    loss_fn = CiPAAxiomLoss()
    binary, pic50_consistent, tdp = _cipa_profile(
        herg_10=0.95,
        herg_1=0.50,
        nav15=0.50,
        cav12=0.50,
        p_herg=6.5,
        p_nav15=5.0,
        p_cav12=5.0,
        tdp=0.3,
    )
    _, pic50_violating, _ = _cipa_profile(
        herg_10=0.95,
        herg_1=0.50,
        nav15=0.50,
        cav12=0.50,
        p_herg=3.5,
        p_nav15=5.0,
        p_cav12=5.0,
        tdp=0.3,
    )
    consistent = loss_fn(binary, pic50_consistent, tdp)
    violating = loss_fn(binary, pic50_violating, tdp)
    assert violating["sat_axiom3"].item() < consistent["sat_axiom3"].item()


def test_herg_axiom_loss_values_and_gradients() -> None:
    loss_fn = HergAxiomLoss()
    binary = torch.tensor([[0.70, 0.45], [0.85, 0.65]], requires_grad=True)
    pic50 = torch.tensor([[5.2], [5.8]], requires_grad=True)
    out = loss_fn(binary, pic50)
    assert set(out) == {"loss", "sat_total", "sat_mono", "sat_potency"}
    for value in out.values():
        assert value.shape == torch.Size([])
        assert torch.isfinite(value)
        assert 0.0 <= float(value.item()) <= 1.0
    assert float(out["loss"].item()) == pytest.approx(
        1.0 - float(out["sat_total"].item()), abs=1e-6
    )
    out["loss"].backward()
    assert binary.grad is not None and pic50.grad is not None
    assert torch.isfinite(binary.grad).all() and torch.isfinite(pic50.grad).all()
    assert binary.grad.abs().sum().item() > 0.0
    assert pic50.grad.abs().sum().item() > 0.0


def test_herg_axiom_loss_potency_and_monotonicity_direction() -> None:
    loss_fn = HergAxiomLoss()
    # High 10 uM block (0.95) with low pIC50 (3.5) is inconsistent; with
    # high pIC50 (6.5) it is consistent -> strictly higher potency satisfaction.
    binary = torch.tensor([[0.95, 0.80]], dtype=torch.float32)
    low_potency = loss_fn(binary, torch.tensor([[3.5]]))
    high_potency = loss_fn(binary, torch.tensor([[6.5]]))
    assert high_potency["sat_potency"].item() > low_potency["sat_potency"].item()

    violating = loss_fn(torch.tensor([[0.10, 0.95]]), torch.tensor([[6.5]]))
    consistent = loss_fn(torch.tensor([[0.95, 0.10]]), torch.tensor([[6.5]]))
    assert consistent["sat_mono"].item() > violating["sat_mono"].item()


def test_axiom_aggregation_uses_all_samples_pmean_error() -> None:
    loss_fn = CiPAAxiomLoss(p=2, slope=1.0)
    binary = torch.tensor(
        [[0.95, 0.80, 0.05, 0.05], [0.95, 0.80, 0.05, 0.05]],
        dtype=torch.float32,
    )
    pic50 = torch.tensor([[6.0, 4.5, 4.5], [6.0, 4.5, 4.5]], dtype=torch.float32)
    tdp = torch.tensor([0.90, 0.10], dtype=torch.float32)
    batch_out = loss_fn(binary, pic50, tdp)
    single_high = loss_fn(binary[:1], pic50[:1], tdp[:1])["sat_axiom1"].item()
    single_low = loss_fn(binary[1:], pic50[1:], tdp[1:])["sat_axiom1"].item()
    assert min(single_high, single_low) < batch_out["sat_axiom1"].item() < max(
        single_high, single_low
    )
    expected_pmean = 1.0 - (
        ((1.0 - single_high) ** 2 + (1.0 - single_low) ** 2) / 2.0
    ) ** 0.5
    assert batch_out["sat_axiom1"].item() == pytest.approx(
        expected_pmean, abs=1e-4
    )


def test_cipa_axiom_loss_gradients() -> None:
    loss_fn = CiPAAxiomLoss()
    binary = torch.tensor(
        [
            [0.90, 0.70, 0.10, 0.10],
            [0.85, 0.65, 0.20, 0.35],
            [0.30, 0.20, 0.75, 0.85],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    pic50 = torch.tensor(
        [[6.0, 4.0, 4.0], [5.5, 4.5, 4.8], [4.2, 5.8, 6.2]],
        dtype=torch.float32,
        requires_grad=True,
    )
    tdp = torch.tensor([0.65, 0.45, 0.25], dtype=torch.float32, requires_grad=True)

    out = loss_fn(binary, pic50, tdp)
    assert set(out) == {
        "loss",
        "sat_total",
        "sat_axiom1",
        "sat_axiom2",
        "sat_axiom3",
    }
    for value in out.values():
        assert value.shape == torch.Size([])
        assert torch.isfinite(value)
        assert 0.0 <= float(value.item()) <= 1.0
    out["loss"].backward()

    for name, tensor in (
        ("binary_probs", binary),
        ("pic50_preds", pic50),
        ("tdp_risk_prob", tdp),
    ):
        assert tensor.grad is not None, f"No gradient for {name}"
        assert torch.isfinite(tensor.grad).all(), f"Non-finite gradient for {name}"
        assert tensor.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


def test_cipa_axiom_loss_accepts_tdp_prob_column_vector_and_weights() -> None:
    binary, pic50, tdp = _cipa_profile(
        0.9, 0.7, 0.1, 0.1, 6.0, 4.5, 4.5, 0.8
    )
    weighted_fn = CiPAAxiomLoss(p=2, axiom_weights=(1.0, 2.0, 1.0))
    unweighted_fn = CiPAAxiomLoss(p=2)
    out_1d = weighted_fn(binary, pic50, tdp)
    out_2d = weighted_fn(binary, pic50, tdp.unsqueeze(-1))
    assert out_1d["sat_total"].item() == pytest.approx(
        out_2d["sat_total"].item(), abs=1e-6
    )
    assert set(out_1d) == {
        "loss",
        "sat_total",
        "sat_axiom1",
        "sat_axiom2",
        "sat_axiom3",
    }

    unweighted = unweighted_fn(binary, pic50, tdp)
    assert not torch.isclose(
        out_1d["sat_total"], unweighted["sat_total"], atol=1e-6, rtol=1e-6
    )
    scores = [
        out_1d["sat_axiom1"].item(),
        out_1d["sat_axiom2"].item(),
        out_1d["sat_axiom3"].item(),
    ]
    weights = [0.25, 0.5, 0.25]
    expected = 1.0 - (
        sum(w * (1.0 - s) ** 2 for w, s in zip(weights, scores))
    ) ** 0.5
    assert out_1d["sat_total"].item() == pytest.approx(expected, abs=1e-5)


def test_cipa_axiom_loss_configurable_temperature_and_slope() -> None:
    binary, pic50, tdp = _cipa_profile(
        0.9, 0.7, 0.1, 0.1, 5.8, 4.5, 4.5, 0.8
    )
    default = CiPAAxiomLoss()(binary, pic50, tdp)
    by_slope = CiPAAxiomLoss(slope=2.0)(binary, pic50, tdp)
    by_temp = CiPAAxiomLoss(temperature=0.5)(binary, pic50, tdp)
    assert by_slope["sat_axiom3"].item() == pytest.approx(
        by_temp["sat_axiom3"].item(), abs=1e-6
    )
    assert by_slope["sat_axiom3"].item() != pytest.approx(
        default["sat_axiom3"].item(), abs=1e-6
    )


def test_biophysical_inference_helper_attenuates_balanced_profile() -> None:
    pure_herg = compute_biophysical_tdp_risk(0.95, 0.05, 0.05)
    balanced = compute_biophysical_tdp_risk(0.95, 0.10, 0.90)
    assert isinstance(pure_herg, float)
    assert 0.0 <= balanced < pure_herg <= 1.0
    tensor_scores = compute_biophysical_tdp_risk(
        torch.tensor([0.95, 0.95]),
        torch.tensor([0.05, 0.10]),
        torch.tensor([0.05, 0.90]),
    )
    assert isinstance(tensor_scores, torch.Tensor)
    assert tensor_scores.shape == (2,)
    assert not tensor_scores.requires_grad


def test_cipa_ltn_parameter_count_matches_multitask() -> None:
    mt = build_model(
        "baseline_multitask", in_dim=32, hidden_dims=(128, 64), dropout=0.2
    )
    ci = build_model(
        "cipa_ltn", in_dim=32, hidden_dims=(128, 64), dropout=0.2
    )
    assert isinstance(mt, MultiTaskNN)
    assert isinstance(ci, CiPALTN)

    def count(model: nn.Module) -> int:
        return sum(p.numel() for p in model.parameters())

    assert count(ci) == count(mt)
    shapes_mt = [tuple(p.shape) for p in mt.parameters()]
    shapes_ci = [tuple(p.shape) for p in ci.parameters()]
    assert shapes_ci == shapes_mt

    herg = build_model(
        "baseline_herg_mlp", in_dim=32, hidden_dims=(128, 64), dropout=0.2
    )
    herg_ltn = build_model(
        "baseline_herg_ltn", in_dim=32, hidden_dims=(128, 64), dropout=0.2
    )
    assert isinstance(herg, HergOnlyMLP)
    assert isinstance(herg_ltn, HergLTN)
    assert count(herg_ltn) == count(herg)
