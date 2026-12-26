"""Phase 4 tests: training CLI, clinical evaluation, and multi-seed aggregation."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import featurize  # noqa: E402
from src.evaluate import (  # noqa: E402
    CASE_STUDY_COLUMNS,
    CASE_STUDY_DRUGS,
    CIPA28_PREDICTION_COLUMNS,
    aggregate_results,
    compute_binary_metrics,
    compute_cipa28_clinical_metrics,
    compute_macro_f1_binary,
    compute_regression_metrics,
    evaluate_checkpoint,
    fit_descriptor_scaler,
    get_model_heads,
    load_feature_cache,
)
from src.logic.cipa_axioms import BINARY_HEADS, REGRESSION_HEADS  # noqa: E402
from src.train import select_smoke_positions  # noqa: E402

ALL_MODELS = (
    "baseline_herg_mlp",
    "baseline_herg_ltn",
    "baseline_multitask",
    "cipa_ltn",
)
LTN_MODELS = ("baseline_herg_ltn", "cipa_ltn")
HERG_MODELS = ("baseline_herg_mlp", "baseline_herg_ltn")
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_DIR = PROCESSED_DIR / "features"
TAN70_PATH = PROCESSED_DIR / "cardiosafe_tan70.parquet"
TAN60_PATH = PROCESSED_DIR / "cardiosafe_tan60.parquet"
CIPA28_PATH = PROCESSED_DIR / "cipa28.parquet"


def _assert_finite_numbers(value: object, path: str = "root") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_numbers(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite_numbers(item, f"{path}[{index}]")
    elif isinstance(value, float):
        assert math.isfinite(value), f"Non-finite float at {path}: {value}"
    elif isinstance(value, (int, bool)) or value is None or isinstance(value, str):
        return
    else:
        raise AssertionError(f"Unexpected JSON value at {path}: {type(value).__name__}")


@pytest.fixture(scope="module")
def smoke_results(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, float]]:
    """Run all four models end-to-end with --smoke-test on CPU."""
    results_dir = tmp_path_factory.mktemp("phase4_smoke")
    timings: dict[str, float] = {}
    for model in ALL_MODELS:
        command = [
            sys.executable,
            str(PROJECT_ROOT / "src" / "train.py"),
            "--model",
            model,
            "--split",
            "tan70",
            "--seed",
            "42",
            "--device",
            "cpu",
            "--output-dir",
            str(results_dir),
            "--smoke-test",
        ]
        started = time.perf_counter()
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
        elapsed = time.perf_counter() - started
        assert completed.returncode == 0, (
            f"Smoke train failed for {model} (exit {completed.returncode})\n"
            f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
        timings[model] = elapsed
    print(
        "[phase4] CPU smoke timings: "
        + ", ".join(f"{model}={timings[model]:.2f}s" for model in ALL_MODELS)
        + f", total={sum(timings.values()):.2f}s"
    )
    return results_dir, timings


def test_cli_smoke_all_models_artifacts_and_valid_metrics(
    smoke_results: tuple[Path, dict[str, float]],
) -> None:
    results_dir, _ = smoke_results
    expected_files = (
        "checkpoint.pt",
        "history.json",
        "metrics.json",
        "cipa28_predictions.csv",
        "case_study.csv",
        "case_study.md",
    )
    required_checkpoint_keys = {
        "model_state_dict",
        "model_name",
        "split",
        "seed",
        "in_dim",
        "hidden_dims",
        "dropout",
        "use_chemberta",
        "scaler_mean",
        "scaler_std",
        "best_epoch",
        "best_val_score",
        "args",
    }

    for model in ALL_MODELS:
        run_dir = results_dir / f"{model}_tan70_seed42"
        assert run_dir.is_dir(), f"Missing run directory: {run_dir}"
        for filename in expected_files:
            path = run_dir / filename
            assert path.is_file(), f"Missing artifact: {path}"
            assert path.stat().st_size > 0, f"Empty artifact: {path}"

        checkpoint = torch.load(
            run_dir / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        assert required_checkpoint_keys <= set(checkpoint)
        assert checkpoint["model_name"] == model
        assert checkpoint["split"] == "tan70"
        assert int(checkpoint["seed"]) == 42
        assert int(checkpoint["in_dim"]) == 2068
        assert tuple(checkpoint["hidden_dims"]) == (512, 256)
        assert float(checkpoint["dropout"]) == pytest.approx(0.2)
        assert checkpoint["use_chemberta"] is False
        assert 1 <= int(checkpoint["best_epoch"]) <= 2
        assert math.isfinite(float(checkpoint["best_val_score"]))
        assert isinstance(checkpoint["model_state_dict"], dict)
        assert checkpoint["model_state_dict"]
        args = checkpoint["args"]
        assert isinstance(args, dict)
        assert args["model"] == model
        assert args["smoke_test"] is True
        assert int(args["epochs"]) == 2

        # Anti-leakage scaler checks (shape, finiteness, positive std).
        for key in ("scaler_mean", "scaler_std"):
            value = checkpoint[key]
            assert isinstance(value, torch.Tensor)
            assert tuple(value.shape) == (20,)
            assert torch.isfinite(value).all()
        assert bool((checkpoint["scaler_std"] > 0).all())

        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        assert isinstance(history, list)
        assert len(history) == 2
        assert [record["epoch"] for record in history] == [1, 2]
        binary_heads, regression_heads, _ = get_model_heads(model)
        for record in history:
            assert math.isfinite(float(record["train_loss"]))
            assert math.isfinite(float(record["val_loss"]))
            assert set(record["val_auroc"]) == set(binary_heads)
            for value in record["val_auroc"].values():
                assert value is not None
                assert math.isfinite(float(value))
                assert 0.0 <= float(value) <= 1.0
            if model in LTN_MODELS:
                assert record["train_logic_loss"] is not None
                assert record["val_logic_loss"] is not None
                assert math.isfinite(float(record["train_logic_loss"]))
                assert math.isfinite(float(record["val_logic_loss"]))
                for prefix in ("train", "val"):
                    sat = record[f"{prefix}_logic_sat"]
                    assert isinstance(sat, dict) and sat
                    assert "sat_total" in sat
                    for value in sat.values():
                        assert 0.0 <= float(value) <= 1.0
                if model == "baseline_herg_ltn":
                    assert set(record["val_logic_sat"]) == {
                        "sat_total",
                        "sat_mono",
                        "sat_potency",
                    }
                    assert "val_sat_mono" in record
                    assert "val_sat_potency" in record
                else:
                    assert set(record["val_logic_sat"]) == {
                        "sat_total",
                        "sat_axiom1",
                        "sat_axiom2",
                        "sat_axiom3",
                    }
                    assert "val_sat_axiom1" in record
            else:
                assert record["train_logic_loss"] is None
                assert record["val_logic_loss"] is None
                assert record["train_logic_sat"] is None
                assert record["val_logic_sat"] is None

        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        _assert_finite_numbers(metrics)
        assert metrics["model"] == model
        assert metrics["split"] == "tan70"
        assert int(metrics["seed"]) == 42
        assert set(metrics["test_binary"]) == set(binary_heads)
        for head in binary_heads:
            head_metrics = metrics["test_binary"][head]
            assert head_metrics["auroc"] is not None
            assert head_metrics["auprc"] is not None
            assert head_metrics["brier"] is not None
            assert 0.0 <= head_metrics["auroc"] <= 1.0
            assert 0.0 <= head_metrics["auprc"] <= 1.0
            assert head_metrics["brier"] >= 0.0
        assert set(metrics["test_regression"]) == set(regression_heads)
        for head in regression_heads:
            head_metrics = metrics["test_regression"][head]
            assert head_metrics["rmse"] is not None
            assert head_metrics["pearson_r"] is not None
            assert head_metrics["rmse"] >= 0.0
            assert -1.0 <= head_metrics["pearson_r"] <= 1.0

        clinical = metrics["cipa28"]
        for key in (
            "tdp_fpr_low_risk",
            "binary_macro_f1_high_vs_low",
            "binary_macro_f1_elevated_vs_low",
            "auroc_high_vs_low",
            "auroc_elevated_vs_low",
        ):
            assert clinical[key] is not None, f"{model}: {key} is None"
            assert 0.0 <= float(clinical[key]) <= 1.0
            assert metrics[key] == clinical[key]

        predictions = pd.read_csv(run_dir / "cipa28_predictions.csv")
        assert len(predictions) == 28
        assert set(CIPA28_PREDICTION_COLUMNS) <= set(predictions.columns)
        assert set(predictions["tdp_risk"].astype(str)) == {
            "high",
            "intermediate",
            "low",
        }
        assert predictions["drug_name"].nunique() == 28
        for head in binary_heads:
            assert predictions[head].notna().all()
            assert ((predictions[head] >= 0) & (predictions[head] <= 1)).all()
        for head in regression_heads:
            assert predictions[head].notna().all()
        assert predictions["tdp_risk_prob"].notna().all()
        expected_positive = (
            predictions["tdp_risk_prob"].to_numpy(dtype=float) >= 0.5
        ).astype(int)
        assert np.array_equal(
            predictions["predicted_tdp_positive"].to_numpy(dtype=int),
            expected_positive,
        )
        if model in HERG_MODELS:
            # Proxy TdP flag is the hERG 10 uM probability; multi-channel
            # predictions are NaN for hERG-only models.
            assert np.allclose(
                predictions["tdp_risk_prob"].to_numpy(dtype=float),
                predictions["herg_blocker_10um"].to_numpy(dtype=float),
            )
            assert predictions["nav15_blocker"].isna().all()
            assert predictions["cav12_blocker"].isna().all()
            assert predictions["nav15_pchembl"].isna().all()
            assert predictions["cav12_pchembl"].isna().all()
            assert predictions["biophysical_risk"].isna().all()
        else:
            assert predictions["biophysical_risk"].notna().all()
            assert (
                (predictions["biophysical_risk"] >= 0)
                & (predictions["biophysical_risk"] <= 1)
            ).all()

        case = pd.read_csv(run_dir / "case_study.csv")
        assert len(case) == 6
        assert list(case.columns) == list(CASE_STUDY_COLUMNS)
        assert tuple(case["drug_name"].tolist()) == CASE_STUDY_DRUGS
        for drug in CASE_STUDY_DRUGS:
            pred_row = predictions.loc[predictions["drug_name"] == drug].iloc[0]
            case_row = case.loc[case["drug_name"] == drug].iloc[0]
            assert case_row["tdp_risk"] == pred_row["tdp_risk"]
            for column in CASE_STUDY_COLUMNS[2:]:
                if pd.isna(pred_row[column]):
                    assert pd.isna(case_row[column])
                else:
                    assert float(case_row[column]) == pytest.approx(
                        float(pred_row[column]), abs=1e-6
                    )
        case_md = (run_dir / "case_study.md").read_text(encoding="utf-8")
        for drug in CASE_STUDY_DRUGS:
            assert drug in case_md
        for column in CASE_STUDY_COLUMNS:
            assert column in case_md
        table_lines = [line for line in case_md.splitlines() if line.startswith("|")]
        assert len(table_lines) == 8  # header + separator + 6 drugs


def test_stored_scaler_is_fitted_on_train_fold_only(
    smoke_results: tuple[Path, dict[str, float]],
) -> None:
    results_dir, _ = smoke_results
    train_df = pd.read_parquet(TAN70_PATH)
    train_df = train_df.loc[train_df["fold"] == "train"].reset_index(drop=True)
    cache = load_feature_cache(FEATURES_DIR)
    expected_mean, expected_std = fit_descriptor_scaler(train_df, cache)

    # A val-only scaler serves as a check that val descriptors did not leak in.
    val_df = pd.read_parquet(TAN70_PATH)
    val_df = val_df.loc[val_df["fold"] == "val"].reset_index(drop=True)
    val_mean, _ = fit_descriptor_scaler(val_df, cache)

    for model in ALL_MODELS:
        checkpoint = torch.load(
            results_dir / f"{model}_tan70_seed42" / "checkpoint.pt",
            map_location="cpu",
            weights_only=False,
        )
        mean = checkpoint["scaler_mean"]
        std = checkpoint["scaler_std"]
        assert tuple(mean.shape) == (20,)
        assert tuple(std.shape) == (20,)
        assert torch.isfinite(mean).all() and torch.isfinite(std).all()
        assert bool((std > 0).all())
        assert torch.allclose(mean, expected_mean, atol=1e-4, rtol=1e-5)
        assert torch.allclose(std, expected_std, atol=1e-4, rtol=1e-5)
        assert not torch.allclose(mean, val_mean, atol=1e-3, rtol=1e-4)


def test_evaluate_checkpoint_cli_and_threshold(
    tmp_path: Path,
    smoke_results: tuple[Path, dict[str, float]],
) -> None:
    results_dir, _ = smoke_results
    checkpoint_path = results_dir / "cipa_ltn_tan70_seed42" / "checkpoint.pt"
    output_dir = tmp_path / "eval_out"
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "src" / "evaluate.py"),
            "--checkpoint",
            str(checkpoint_path),
            "--tdp-threshold",
            "0.4",
            "--device",
            "cpu",
            "--batch-size",
            "128",
            "--output-dir",
            str(output_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, (
        f"evaluate CLI failed (exit {completed.returncode})\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
    for filename in (
        "metrics.json",
        "cipa28_predictions.csv",
        "case_study.csv",
        "case_study.md",
    ):
        assert (output_dir / filename).is_file()
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["model"] == "cipa_ltn"
    assert float(metrics["threshold"]) == pytest.approx(0.4)
    predictions = pd.read_csv(output_dir / "cipa28_predictions.csv")
    assert len(predictions) == 28
    expected_positive = (
        predictions["tdp_risk_prob"].to_numpy(dtype=float) >= 0.4
    ).astype(int)
    assert np.array_equal(
        predictions["predicted_tdp_positive"].to_numpy(dtype=int),
        expected_positive,
    )
    low = predictions["tdp_risk"].astype(str).str.lower() == "low"
    assert metrics["cipa28"]["tdp_fpr_low_risk"] == pytest.approx(
        float(expected_positive[low.to_numpy()].mean()), abs=1e-9
    )
    # Direct reusable function call must agree with the CLI output.
    direct = evaluate_checkpoint(
        checkpoint_path,
        tdp_threshold=0.4,
        output_dir=tmp_path / "eval_direct",
        device="cpu",
        batch_size=128,
    )
    assert direct["cipa28"] == metrics["cipa28"]


def test_aggregation_cli_writes_tables_with_all_models(
    smoke_results: tuple[Path, dict[str, float]],
) -> None:
    results_dir, _ = smoke_results
    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "src" / "evaluate.py"),
            "--results-dir",
            str(results_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, (
        f"aggregation CLI failed (exit {completed.returncode})\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
    summary_csv = results_dir / "summary_table.csv"
    summary_md = results_dir / "summary_table.md"
    assert summary_csv.is_file() and summary_md.is_file()
    table = pd.read_csv(summary_csv)
    assert set(ALL_MODELS) <= set(table["model"].astype(str))
    assert len(table) == 4
    assert set(table["split"].astype(str)) == {"tan70"}
    md_text = summary_md.read_text(encoding="utf-8")
    assert "| model |" in md_text
    for model in ALL_MODELS:
        assert model in md_text
        assert model in completed.stdout
    for column in (
        "herg_blocker_10um_auroc",
        "herg_blocker_1um_auprc",
        "nav15_blocker_brier",
        "tdp_fpr_low_risk",
        "binary_macro_f1_high_vs_low",
        "binary_macro_f1_elevated_vs_low",
    ):
        assert column in table.columns
        assert column in md_text
    assert table["herg_blocker_10um_auroc"].astype(str).str.contains("±").all()
    assert table["tdp_fpr_low_risk"].astype(str).str.contains("±").all()

    # Direct function call returns the same aggregation DataFrame.
    direct = aggregate_results(results_dir)
    assert set(direct["model"].astype(str)) == set(ALL_MODELS)


def test_aggregation_two_seeds_computes_mean_and_std(tmp_path: Path) -> None:
    def _write_run(seed: int, auroc: float, fpr: float, f1: float) -> None:
        run_dir = tmp_path / f"cipa_ltn_tan70_seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": "cipa_ltn",
            "split": "tan70",
            "seed": seed,
            "test_binary": {
                "herg_blocker_10um": {
                    "auroc": auroc,
                    "auprc": 0.5,
                    "brier": 0.1,
                },
                "herg_blocker_1um": {
                    "auroc": 0.7,
                    "auprc": 0.4,
                    "brier": 0.2,
                },
            },
            "test_regression": {
                "herg_pchembl": {"rmse": 1.0, "pearson_r": 0.5}
            },
            "cipa28": {
                "tdp_fpr_low_risk": fpr,
                "binary_macro_f1_high_vs_low": f1,
                "binary_macro_f1_elevated_vs_low": 0.6,
                "auroc_high_vs_low": 0.8,
                "auroc_elevated_vs_low": 0.75,
            },
        }
        (run_dir / "metrics.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    _write_run(seed=42, auroc=0.70, fpr=0.0, f1=0.5)
    _write_run(seed=1337, auroc=0.90, fpr=0.2, f1=0.7)
    summary = aggregate_results(tmp_path)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["model"] == "cipa_ltn"
    assert row["split"] == "tan70"
    assert int(row["n_seeds"]) == 2
    assert row["seeds"] == "42,1337"
    assert row["herg_blocker_10um_auroc"] == "0.8000 ± 0.1000"
    assert row["tdp_fpr_low_risk"] == "0.1000 ± 0.1000"
    assert row["binary_macro_f1_high_vs_low"] == "0.6000 ± 0.1000"
    assert row["nav15_blocker_auroc"] == "NaN"

    saved = pd.read_csv(tmp_path / "summary_table.csv")
    assert saved.loc[0, "herg_blocker_10um_auroc"] == "0.8000 ± 0.1000"
    markdown = (tmp_path / "summary_table.md").read_text(encoding="utf-8")
    assert "| cipa_ltn | tan70 | 2 | 42,1337 |" in markdown
    assert "0.8000 ± 0.1000" in markdown


@pytest.mark.parametrize(
    "split_path,split", [(TAN70_PATH, "tan70"), (TAN60_PATH, "tan60")]
)
def test_smoke_selection_counts_sparse_rows_and_label_coverage(
    split_path: Path, split: str
) -> None:
    del split
    df = pd.read_parquet(split_path)
    for fold, target_rows in (
        ("train", 2048),
        ("val", 512),
        ("test", 512),
    ):
        fold_df = df.loc[df["fold"] == fold].reset_index(drop=True)
        positions_first = select_smoke_positions(
            fold_df, fold, target_rows, seed=42
        )
        positions_second = select_smoke_positions(
            fold_df, fold, target_rows, seed=42
        )
        assert len(positions_first) == target_rows
        assert len(np.unique(positions_first)) == target_rows
        assert np.array_equal(positions_first, positions_second)
        selected = fold_df.iloc[positions_first]
        assert selected["row_idx"].is_unique

        sparse_original = fold_df.loc[
            fold_df["mask_nav15_blocker"] | fold_df["mask_cav12_blocker"]
        ]
        sparse_selected = selected.loc[
            selected["mask_nav15_blocker"] | selected["mask_cav12_blocker"]
        ]
        assert len(sparse_selected) > 0
        if len(sparse_original) <= target_rows:
            assert set(sparse_original["row_idx"]) <= set(selected["row_idx"])
        else:
            assert len(sparse_selected) >= target_rows // 2

        for column in BINARY_HEADS:
            valid_selected = selected.loc[
                selected[f"mask_{column}"], column
            ]
            valid_full = fold_df.loc[fold_df[f"mask_{column}"], column]
            assert len(valid_selected) > 0
            if {0.0, 1.0} <= set(valid_full.unique().tolist()):
                assert {0.0, 1.0} <= set(valid_selected.unique().tolist())
        for column in REGRESSION_HEADS:
            valid_selected = selected.loc[
                selected[f"mask_{column}"], column
            ]
            if int(fold_df[f"mask_{column}"].sum()) >= 2:
                assert len(valid_selected) >= 2
                assert int(valid_selected.nunique()) >= 2


def test_binary_and_regression_metric_guards() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    binary = compute_binary_metrics(y, scores)
    assert binary["auroc"] == pytest.approx(0.75)
    assert binary["brier"] == pytest.approx(
        float(np.mean((scores - y) ** 2))
    )
    assert 0.0 <= binary["auprc"] <= 1.0

    perfect = compute_binary_metrics([0, 1], [0.2, 0.8])
    assert perfect["auroc"] == pytest.approx(1.0)
    assert perfect["auprc"] == pytest.approx(1.0)
    assert perfect["brier"] == pytest.approx(0.04)

    tied = compute_binary_metrics([0, 1], [0.5, 0.5])
    assert tied["auroc"] == pytest.approx(0.5)

    # Single-class subsets must return None cleanly for AUROC/AUPRC.
    single_class = compute_binary_metrics([0, 0, 0], [0.1, 0.2, 0.3])
    assert single_class["auroc"] is None
    assert single_class["auprc"] is None
    assert single_class["brier"] == pytest.approx(
        float(np.mean(np.array([0.1, 0.2, 0.3]) ** 2))
    )
    all_positive = compute_binary_metrics([1, 1], [0.8, 0.9])
    assert all_positive["auroc"] is None
    assert all_positive["auprc"] is None

    reg = compute_regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert reg["rmse"] == pytest.approx(0.0)
    assert reg["pearson_r"] == pytest.approx(1.0)
    one_row = compute_regression_metrics([2.0], [3.0])
    assert one_row["rmse"] == pytest.approx(1.0)
    assert one_row["pearson_r"] is None
    constant_target = compute_regression_metrics(
        [2.0, 2.0, 2.0], [1.0, 2.0, 3.0]
    )
    assert constant_target["rmse"] is not None
    assert constant_target["pearson_r"] is None
    empty = compute_regression_metrics([np.nan], [1.0])
    assert empty == {"rmse": None, "pearson_r": None}

    assert compute_macro_f1_binary([0, 0, 1, 1], [0, 1, 1, 1]) == pytest.approx(
        0.7333333333333333
    )


def test_clinical_metrics_on_cipa28_predictions() -> None:
    cipa = pd.read_parquet(CIPA28_PATH)
    frame = cipa.loc[:, ["drug_name", "tdp_risk"]].copy()
    risk = frame["tdp_risk"].astype(str).str.lower().to_numpy()
    # Low-risk drugs flagged only once -> FPR = 1/9; high/elevated scores rank
    # above low-risk drugs, except one low false positive.
    low_indices = np.where(risk == "low")[0]
    frame["tdp_risk_prob"] = np.where(
        risk == "low",
        0.1,
        np.where(risk == "high", 0.9, 0.6),
    )
    frame.loc[low_indices[0], "tdp_risk_prob"] = 0.7
    metrics = compute_cipa28_clinical_metrics(frame, threshold=0.5)
    assert metrics["tdp_fpr_low_risk"] == pytest.approx(1.0 / 9.0)
    assert 0.0 <= metrics["binary_macro_f1_high_vs_low"] <= 1.0
    assert 0.0 <= metrics["binary_macro_f1_elevated_vs_low"] <= 1.0
    assert metrics["auroc_high_vs_low"] == pytest.approx(1.0)
    assert 0.0 < metrics["auroc_elevated_vs_low"] < 1.0
    assert metrics["auroc_high_vs_low"] > metrics["auroc_elevated_vs_low"]

    # A high threshold flags no low-risk drugs -> FPR drops to 0.
    strict = compute_cipa28_clinical_metrics(frame, threshold=0.95)
    assert strict["tdp_fpr_low_risk"] == pytest.approx(0.0)
