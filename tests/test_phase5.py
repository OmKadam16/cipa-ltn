"""Phase 5 tests: axiom v2 slope, detached channels, and biophysical baseline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import (  # noqa: E402
    BIOPHYSICAL_METRIC_KEYS,
    aggregate_results,
    load_trained_model,
)
from src.logic.cipa_axioms import CiPAAxiomLoss  # noqa: E402
from src.models.architectures import build_model  # noqa: E402
from src.train import build_arg_parser  # noqa: E402


def test_detach_channels_for_tdp_zero_channel_gradients_nonzero_tdp() -> None:
    binary = torch.tensor(
        [[0.9, 0.7, 0.1, 0.1], [0.85, 0.65, 0.15, 0.2]],
        dtype=torch.float32,
        requires_grad=True,
    )
    pic50 = torch.tensor(
        [[5.8, 4.5, 4.5], [5.6, 4.1, 4.2]],
        dtype=torch.float32,
        requires_grad=True,
    )
    tdp = torch.tensor([0.8, 0.75], dtype=torch.float32, requires_grad=True)

    loss_fn = CiPAAxiomLoss(
        detach_channels_for_tdp=True, axiom_weights=(1.0, 1.0, 0.0)
    )
    assert loss_fn.detach_channels_for_tdp is True
    outputs = loss_fn(binary, pic50, tdp)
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

    # Default class behavior stays unchanged (backward compatible).
    assert CiPAAxiomLoss().detach_channels_for_tdp is False


def test_axiom_slope_sharpens_expected_block_probability_at_pic50_4() -> None:
    pic50 = torch.tensor([4.0], dtype=torch.float32)
    sharp = CiPAAxiomLoss(slope=4.0)
    soft = CiPAAxiomLoss(slope=1.0)
    sharp_prob = float(
        sharp._block_from_pic50(pic50, sharp.pchembl_10um_center).item()
    )
    soft_prob = float(
        soft._block_from_pic50(pic50, soft.pchembl_10um_center).item()
    )
    assert sharp_prob < 0.05
    assert soft_prob > 0.20
    assert sharp_prob < soft_prob
    assert CiPAAxiomLoss().slope == pytest.approx(1.0)


def test_cipa_ltn_accepts_detach_flag_and_defaults_unchanged() -> None:
    default_model = build_model(
        "cipa_ltn", in_dim=16, hidden_dims=(32,), dropout=0.0
    )
    assert default_model.axiom_loss.detach_channels_for_tdp is False
    assert default_model.axiom_loss.slope == pytest.approx(1.0)
    assert default_model.axiom_loss.axiom_weights is None

    detached_model = build_model(
        "cipa_ltn",
        in_dim=16,
        hidden_dims=(32,),
        dropout=0.0,
        slope=4.0,
        axiom_weights=(1.0, 1.0, 0.2),
        detach_channels_for_tdp=True,
    )
    assert detached_model.axiom_loss.detach_channels_for_tdp is True
    assert detached_model.axiom_loss.slope == pytest.approx(4.0)
    assert detached_model.axiom_loss.axiom_weights == pytest.approx(
        (1.0 / 2.2, 1.0 / 2.2, 0.2 / 2.2)
    )


def test_cli_defaults_and_herg_ltn_slope_plumbing() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(["--model", "cipa_ltn"])
    assert float(args.axiom_slope) == pytest.approx(4.0)
    assert [float(weight) for weight in args.axiom_weights] == (
        pytest.approx([1.0, 1.0, 0.2])
    )
    assert args.detach_channels_for_tdp is False
    assert args.run_tag == ""

    herg_ltn = build_model(
        "baseline_herg_ltn",
        in_dim=16,
        hidden_dims=(32,),
        dropout=0.0,
        slope=4.0,
    )
    assert herg_ltn.axiom_loss.slope == pytest.approx(4.0)
    assert build_model(
        "baseline_herg_ltn", in_dim=16, hidden_dims=(32,), dropout=0.0
    ).axiom_loss.slope == pytest.approx(1.0)


def test_train_smoke_v2_run_tag_checkpoint_metrics_and_biophysical(
    tmp_path: Path,
) -> None:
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
        "v2",
        "--axiom-slope",
        "4.0",
        "--axiom-weights",
        "1.0",
        "1.0",
        "0.2",
        "--detach-channels-for-tdp",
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
        f"v2 smoke train failed (exit {completed.returncode})\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )

    run_dir = tmp_path / "cipa_ltn_v2_tan70_seed42"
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
    assert checkpoint["run_tag"] == "v2"
    assert float(checkpoint["axiom_slope"]) == pytest.approx(4.0)
    assert [float(weight) for weight in checkpoint["axiom_weights"]] == (
        pytest.approx([1.0, 1.0, 0.2])
    )
    assert checkpoint["detach_channels_for_tdp"] is True
    args = checkpoint["args"]
    assert args["run_tag"] == "v2"
    assert float(args["axiom_slope"]) == pytest.approx(4.0)
    assert [float(weight) for weight in args["axiom_weights"]] == (
        pytest.approx([1.0, 1.0, 0.2])
    )
    assert args["detach_channels_for_tdp"] is True

    # Reconstruction from checkpoint metadata must preserve the exact model.
    reconstructed = load_trained_model(checkpoint, device="cpu")
    assert reconstructed.axiom_loss.detach_channels_for_tdp is True
    assert reconstructed.axiom_loss.slope == pytest.approx(4.0)
    assert reconstructed.axiom_loss.axiom_weights == pytest.approx(
        (1.0 / 2.2, 1.0 / 2.2, 0.2 / 2.2)
    )

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["run_tag"] == "v2"
    assert float(metrics["axiom_slope"]) == pytest.approx(4.0)
    assert [float(weight) for weight in metrics["axiom_weights"]] == (
        pytest.approx([1.0, 1.0, 0.2])
    )
    assert metrics["detach_channels_for_tdp"] is True
    assert "biophysical_cipa28" in metrics
    bio_metrics = metrics["biophysical_cipa28"]
    assert set(bio_metrics) == set(BIOPHYSICAL_METRIC_KEYS)
    for key in BIOPHYSICAL_METRIC_KEYS:
        assert bio_metrics[key] is not None
        assert 0.0 <= float(bio_metrics[key]) <= 1.0


def test_load_trained_model_old_checkpoint_uses_v1_defaults() -> None:
    model = build_model(
        "cipa_ltn", in_dim=12, hidden_dims=(16,), dropout=0.0
    )
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_name": "cipa_ltn",
        "in_dim": 12,
        "hidden_dims": (16,),
        "dropout": 0.0,
    }
    loaded = load_trained_model(checkpoint, device="cpu")
    assert loaded.axiom_loss.detach_channels_for_tdp is False
    assert loaded.axiom_loss.slope == pytest.approx(1.0)
    assert loaded.axiom_loss.axiom_weights is None


def test_aggregate_results_separates_run_tags_and_adds_bio_columns(
    tmp_path: Path,
) -> None:
    def _write_run(
        dir_name: str,
        seed: int,
        *,
        run_tag: str | None,
        auroc: float,
        bio_values: dict[str, float] | None,
    ) -> None:
        run_dir = tmp_path / dir_name
        run_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "model": "cipa_ltn",
            "split": "tan70",
            "seed": seed,
            "test_binary": {
                "herg_blocker_10um": {
                    "auroc": auroc,
                    "auprc": 0.5,
                    "brier": 0.1,
                }
            },
            "test_regression": {
                "herg_pchembl": {"rmse": 1.0, "pearson_r": 0.5}
            },
            "cipa28": {
                "tdp_fpr_low_risk": 0.0,
                "binary_macro_f1_high_vs_low": 0.5,
                "binary_macro_f1_elevated_vs_low": 0.6,
                "auroc_high_vs_low": 0.8,
                "auroc_elevated_vs_low": 0.75,
            },
        }
        if run_tag is not None:
            payload["run_tag"] = run_tag
        if bio_values is not None:
            payload["biophysical_cipa28"] = bio_values
        (run_dir / "metrics.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    _write_run(
        "cipa_ltn_tan70_seed42",
        42,
        run_tag=None,
        auroc=0.50,
        bio_values=None,
    )
    v2_bio_42 = {
        "bio_tdp_fpr_low_risk": 0.0,
        "bio_binary_macro_f1_high_vs_low": 0.6,
        "bio_binary_macro_f1_elevated_vs_low": 0.7,
        "bio_auroc_high_vs_low": 0.9,
        "bio_auroc_elevated_vs_low": 0.8,
    }
    v2_bio_1337 = {
        "bio_tdp_fpr_low_risk": 0.2,
        "bio_binary_macro_f1_high_vs_low": 0.8,
        "bio_binary_macro_f1_elevated_vs_low": 0.9,
        "bio_auroc_high_vs_low": 1.0,
        "bio_auroc_elevated_vs_low": 0.9,
    }
    _write_run(
        "cipa_ltn_v2_tan70_seed42",
        42,
        run_tag="v2",
        auroc=0.70,
        bio_values=v2_bio_42,
    )
    _write_run(
        "cipa_ltn_v2_tan70_seed1337",
        1337,
        run_tag="v2",
        auroc=0.90,
        bio_values=v2_bio_1337,
    )

    summary = aggregate_results(tmp_path)
    assert len(summary) == 2
    assert "run_tag" in summary.columns
    assert list(summary["run_tag"].astype(str)) == ["", "v2"]
    assert set(summary["model"].astype(str)) == {"cipa_ltn"}
    for key in BIOPHYSICAL_METRIC_KEYS:
        assert key in summary.columns

    untagged = summary.loc[summary["run_tag"].astype(str) == ""].iloc[0]
    assert int(untagged["n_seeds"]) == 1
    assert untagged["seeds"] == "42"
    assert untagged["herg_blocker_10um_auroc"] == "0.5000 ± 0.0000"
    for key in BIOPHYSICAL_METRIC_KEYS:
        assert untagged[key] == "NaN"

    tagged = summary.loc[summary["run_tag"].astype(str) == "v2"].iloc[0]
    assert int(tagged["n_seeds"]) == 2
    assert tagged["seeds"] == "42,1337"
    assert tagged["herg_blocker_10um_auroc"] == "0.8000 ± 0.1000"
    assert tagged["bio_tdp_fpr_low_risk"] == "0.1000 ± 0.1000"
    assert tagged["bio_binary_macro_f1_high_vs_low"] == "0.7000 ± 0.1000"
    assert tagged["bio_binary_macro_f1_elevated_vs_low"] == "0.8000 ± 0.1000"
    assert tagged["bio_auroc_high_vs_low"] == "0.9500 ± 0.0500"
    assert tagged["bio_auroc_elevated_vs_low"] == "0.8500 ± 0.0500"

    saved = pd.read_csv(tmp_path / "summary_table.csv")
    assert len(saved) == 2
    for key in BIOPHYSICAL_METRIC_KEYS:
        assert key in saved.columns
    markdown = (tmp_path / "summary_table.md").read_text(encoding="utf-8")
    assert "run_tag" in markdown
    assert "| cipa_ltn |  | tan70 | 1 | 42 |" in markdown
    assert "| cipa_ltn | v2 | tan70 | 2 | 42,1337 |" in markdown
    for key in BIOPHYSICAL_METRIC_KEYS:
        assert key in markdown
