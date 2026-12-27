"""Phase 6 tests: optional Axiom 4 (!hERG_10uM -> !TdP_Risk)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import load_trained_model  # noqa: E402
from src.logic.cipa_axioms import CiPAAxiomLoss  # noqa: E402
from src.models.architectures import build_model  # noqa: E402
from src.train import build_arg_parser  # noqa: E402


def test_axiom4_prefers_low_tdp_for_non_herg_blocker() -> None:
    loss_fn = CiPAAxiomLoss(slope=4.0, use_negative_herg_axiom=True)
    assert loss_fn.use_negative_herg_axiom is True
    assert CiPAAxiomLoss().use_negative_herg_axiom is False

    binary = torch.tensor(
        [[0.01, 0.0, 0.0, 0.0]], dtype=torch.float32
    )
    pic50 = torch.tensor([[4.0, 4.0, 4.0]], dtype=torch.float32)

    low_risk = loss_fn(
        binary, pic50, torch.tensor([0.05], dtype=torch.float32)
    )
    high_risk = loss_fn(
        binary, pic50, torch.tensor([0.95], dtype=torch.float32)
    )
    assert "sat_axiom4" in low_risk
    assert "sat_axiom4" in high_risk
    assert float(low_risk["sat_axiom4"].item()) > float(
        high_risk["sat_axiom4"].item()
    )
    assert 0.0 <= float(low_risk["sat_axiom4"].item()) <= 1.0
    assert 0.0 <= float(high_risk["sat_axiom4"].item()) <= 1.0

    # Disabled default keeps the v1/v2 output dict identical (no Axiom 4 key).
    disabled = CiPAAxiomLoss()
    baseline = disabled(binary, pic50, torch.tensor([0.05], dtype=torch.float32))
    assert "sat_axiom4" not in baseline
    assert set(baseline) == {
        "loss",
        "sat_total",
        "sat_axiom1",
        "sat_axiom2",
        "sat_axiom3",
    }


def test_axiom4_detached_channels_zero_binary_grad_nonzero_tdp_grad() -> None:
    binary = torch.tensor(
        [[0.01, 0.005, 0.02, 0.03], [0.02, 0.01, 0.04, 0.01]],
        dtype=torch.float32,
        requires_grad=True,
    )
    pic50 = torch.tensor(
        [[4.1, 4.0, 4.2], [4.3, 4.4, 4.5]],
        dtype=torch.float32,
        requires_grad=True,
    )
    tdp = torch.tensor([0.05, 0.10], dtype=torch.float32, requires_grad=True)

    # Length-4 weights accepted; isolate Axiom 4 with detach enabled.
    loss_fn = CiPAAxiomLoss(
        detach_channels_for_tdp=True,
        use_negative_herg_axiom=True,
        axiom_weights=(0.0, 0.0, 0.0, 1.0),
    )
    assert loss_fn.axiom_weights == pytest.approx((0.0, 0.0, 0.0, 1.0))
    outputs = loss_fn(binary, pic50, tdp)
    assert "sat_axiom4" in outputs
    outputs["loss"].backward()

    assert binary.grad is not None
    assert pic50.grad is not None
    assert torch.count_nonzero(binary.grad).item() == 0
    assert torch.count_nonzero(pic50.grad).item() == 0
    assert torch.equal(binary.grad, torch.zeros_like(binary))
    assert torch.equal(pic50.grad, torch.zeros_like(pic50))
    assert tdp.grad is not None
    assert torch.isfinite(tdp.grad).all()
    assert torch.count_nonzero(tdp.grad).item() > 0

    # Length-3 weights append 1.0 for Axiom 4 before normalizing.
    appended = CiPAAxiomLoss(
        use_negative_herg_axiom=True, axiom_weights=(1.0, 1.0, 0.2)
    )
    assert appended.axiom_weights == pytest.approx(
        (1.0 / 3.2, 1.0 / 3.2, 0.2 / 3.2, 1.0 / 3.2)
    )

    # Disabled flag still rejects length-4 weights.
    with pytest.raises(ValueError):
        CiPAAxiomLoss(axiom_weights=(1.0, 1.0, 0.2, 1.0))


def test_model_and_cli_plumbing_defaults_backward_compatible() -> None:
    default_model = build_model(
        "cipa_ltn", in_dim=16, hidden_dims=(32,), dropout=0.0
    )
    assert default_model.axiom_loss.use_negative_herg_axiom is False

    enabled_model = build_model(
        "cipa_ltn",
        in_dim=16,
        hidden_dims=(32,),
        dropout=0.0,
        slope=4.0,
        axiom_weights=(1.0, 1.0, 0.2),
        detach_channels_for_tdp=True,
        use_negative_herg_axiom=True,
    )
    assert enabled_model.axiom_loss.use_negative_herg_axiom is True
    assert enabled_model.axiom_loss.axiom_weights == pytest.approx(
        (1.0 / 3.2, 1.0 / 3.2, 0.2 / 3.2, 1.0 / 3.2)
    )

    parser = build_arg_parser()
    assert parser.parse_args(["--model", "cipa_ltn"]).use_negative_herg_axiom is False
    assert (
        parser.parse_args(
            ["--model", "cipa_ltn", "--use-negative-herg-axiom"]
        ).use_negative_herg_axiom
        is True
    )


def test_load_trained_model_old_checkpoint_defaults_negative_axiom_off() -> None:
    model = build_model("cipa_ltn", in_dim=12, hidden_dims=(16,), dropout=0.0)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_name": "cipa_ltn",
        "in_dim": 12,
        "hidden_dims": (16,),
        "dropout": 0.0,
    }
    loaded = load_trained_model(checkpoint, device="cpu")
    assert loaded.axiom_loss.use_negative_herg_axiom is False


def test_train_smoke_v3_negative_herg_axiom_artifacts(tmp_path: Path) -> None:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "src" / "train.py"),
        "--model",
        "cipa_ltn",
        "--split",
        "tan70",
        "--seed",
        "42",
        "--device",
        "cpu",
        "--output-dir",
        str(tmp_path),
        "--run-tag",
        "v3",
        "--detach-channels-for-tdp",
        "--use-negative-herg-axiom",
        "--smoke-test",
    ]
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, (
        f"v3 smoke train failed (exit {completed.returncode})\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )

    run_dir = tmp_path / "cipa_ltn_v3_tan70_seed42"
    assert run_dir.is_dir()
    for filename in (
        "checkpoint.pt",
        "history.json",
        "metrics.json",
        "cipa28_predictions.csv",
        "case_study.csv",
        "case_study.md",
    ):
        assert (run_dir / filename).is_file()

    checkpoint = torch.load(
        run_dir / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    assert checkpoint["use_negative_herg_axiom"] is True
    assert checkpoint["args"]["use_negative_herg_axiom"] is True
    assert checkpoint["detach_channels_for_tdp"] is True
    assert checkpoint["run_tag"] == "v3"

    reconstructed = load_trained_model(checkpoint, device="cpu")
    assert reconstructed.axiom_loss.use_negative_herg_axiom is True
    assert reconstructed.axiom_loss.detach_channels_for_tdp is True

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["use_negative_herg_axiom"] is True
    assert metrics["detach_channels_for_tdp"] is True
    assert metrics["run_tag"] == "v3"

    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    assert history
    first = history[0]
    assert "train_sat_axiom4" in first
    assert "val_sat_axiom4" in first
    assert "sat_axiom4" in first["train_logic_sat"]
    assert "sat_axiom4" in first["val_logic_sat"]
    for record in history:
        for key in ("train_sat_axiom4", "val_sat_axiom4"):
            value = float(record[key])
            assert 0.0 <= value <= 1.0
