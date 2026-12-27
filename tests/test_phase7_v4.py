"""Unit & smoke tests for v4 masked Axiom 3 pIC50 consistency."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

from src.logic.cipa_axioms import CiPAAxiomLoss
from src.models.architectures import build_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_mask_pic50_axiom_blocks_unmasked_pic50_gradients() -> None:
    loss_fn = CiPAAxiomLoss(
        slope=4.0,
        axiom_weights=(1.0, 1.0, 1.0),
        detach_channels_for_tdp=True,
        use_negative_herg_axiom=True,
        mask_pic50_axiom=True,
    )
    binary_probs = torch.tensor(
        [
            [0.95, 0.20, 0.10, 0.10],
            [0.10, 0.90, 0.80, 0.85],  # violates hERG 1uM -> 10uM!
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    # Deliberately inconsistent pIC50s (3.5 vs 0.95 block, 7.0 vs 0.10 block)
    pic50_preds = torch.tensor(
        [
            [3.5, 6.5, 6.5],
            [7.0, 3.0, 3.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    tdp_prob = torch.tensor([0.5, 0.5], dtype=torch.float32, requires_grad=True)

    # Row 0: only hERG masked-in; Row 1: no pIC50 labels masked-in.
    pchembl_mask = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    out = loss_fn(binary_probs, pic50_preds, tdp_prob, pchembl_mask=pchembl_mask)
    out["loss"].backward()

    assert pic50_preds.grad is not None
    # Active slot (row 0, col 0) receives non-zero finite gradient
    assert torch.isfinite(pic50_preds.grad[0, 0]) and abs(float(pic50_preds.grad[0, 0])) > 1e-6
    # All unmasked pIC50 slots receive EXACT zero gradient
    assert float(pic50_preds.grad[0, 1]) == 0.0
    assert float(pic50_preds.grad[0, 2]) == 0.0
    assert torch.all(pic50_preds.grad[1, :] == 0.0)

    # Binary 1uM -> 10uM monotonicity stays active on unmasked row 1!
    assert binary_probs.grad is not None
    assert torch.any(binary_probs.grad[1, :2] != 0.0)


def test_cipa_ltn_v4_smoke_cli(tmp_path: Path) -> None:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "src" / "train.py"),
        "--model",
        "cipa_ltn",
        "--split",
        "tan70",
        "--seed",
        "42",
        "--axiom-slope",
        "4.0",
        "--axiom-weights",
        "1.0",
        "1.0",
        "0.2",
        "--detach-channels-for-tdp",
        "--use-negative-herg-axiom",
        "--mask-pic50-axiom",
        "--run-tag",
        "v4",
        "--device",
        "cpu",
        "--output-dir",
        str(tmp_path),
        "--smoke-test",
    ]
    res = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"

    run_dir = tmp_path / "cipa_ltn_v4_tan70_seed42"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["mask_pic50_axiom"] is True
    assert metrics["use_negative_herg_axiom"] is True

    ckpt = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt["mask_pic50_axiom"] is True
    model = build_model("cipa_ltn", in_dim=16, mask_pic50_axiom=True)
    assert model.axiom_loss.mask_pic50_axiom is True
